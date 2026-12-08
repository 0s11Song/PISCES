"""Integrate a packed, one-bit SIGPROC filterbank for a coarser single-pulse search."""
import math
from pathlib import Path
import struct

import numpy as np

from archive_fold import read_zap_channels
from pisces_pipeline import read_filterbank_metadata


def write_header(stream, header):
    def string(value):
        value = value.encode()
        return struct.pack('<i', len(value)) + value

    stream.write(string('HEADER_START'))
    for key, value in header.items():
        if key == 'header_bytes':
            continue
        stream.write(string(key))
        if isinstance(value, str):
            stream.write(string(value))
        elif isinstance(value, int):
            stream.write(struct.pack('b' if key == 'signed' else '<i', value))
        else:
            stream.write(struct.pack('<d', value))
    stream.write(string('HEADER_END'))


def integrate_filterbank(source, target, time_factor, channel_factor, zap_path, device, time_window='0:1'):
    """Sum bit counts on GPU, replacing static zaps with their nominal half-count.

    Delay correction in the subsequent native search uses the centre of each
    frequency bin. Frequency and time integration are optional, lossy operations.
    """
    import cupy as cp

    source = Path(source)
    header = read_filterbank_metadata(source)
    channels = header['nchans']
    if (header['nbits'] != 1 or header['nifs'] != 1 or channel_factor < 1 or channels % channel_factor
            or channel_factor % 8 or time_factor < 1):
        raise ValueError('Packed integration requires 1-bit Stokes I, a positive time factor '
                         'and a channel factor divisible by 8 that divides nchans')
    if header.get('rawdatafile') == 'PISCES_STOKES_CACHE_V1':
        raise ValueError('Packed integration expects a SIGPROC observation')
    width = channels // 8
    offset = header['header_bytes']
    payload = source.stat().st_size - offset
    if payload % width:
        raise ValueError('Incomplete SIGPROC spectrum')
    raw_samples = header.get('nsamples', payload // width)
    if not 0 < raw_samples <= payload // width:
        raise ValueError('Invalid SIGPROC sample count')
    total_bins = raw_samples // time_factor
    start, end = map(float, time_window.split(':'))
    if not 0 <= start < end <= 1:
        raise ValueError('Invalid integration time window')
    first_bin = math.floor(total_bins * start)
    output_n = math.ceil(total_bins * end) - first_bin
    if output_n == 0:
        raise ValueError('No complete output time bin')
    keep = np.ones(channels, dtype=np.uint8)
    zaps = sorted(read_zap_channels(zap_path)) if zap_path else []
    if zaps and zaps[-1] >= channels:
        raise ValueError('Input zap index outside frequency band')
    keep[zaps] = 0
    if not keep.any():
        raise ValueError('Input zap covers the entire band')
    nband = channels // channel_factor
    with cp.cuda.Device(device):
        masks = cp.asarray(np.packbits(keep, bitorder='little'))
        fill = cp.asarray(.5*time_factor*(channel_factor-keep.reshape(nband, -1).sum(axis=1)), dtype=cp.float32)
        integrate = cp.RawKernel(r"""
        extern "C" __global__ void integrate(const unsigned char *packed, const unsigned char *mask,
              const float *fill, float *out, int bands, int bytes, int factor, int count) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= count) return;
            int band = idx % bands, time = idx / bands, total = 0;
            for (int t=0; t<factor; ++t) {
                long long start = ((long long)(time*factor+t)*bands + band)*bytes;
                for (int j=0; j<bytes; ++j)
                    total += __popc((unsigned) (packed[start+j] & mask[band*bytes+j]));
            }
            out[idx] = (float)total + fill[band];
        }""", 'integrate')
        output_header = dict(header, nbits=32, nchans=nband,
                             fch1=header['fch1']+.5*(channel_factor-1)*header['foff'],
                             foff=header['foff']*channel_factor, tsamp=header['tsamp']*time_factor,
                             tstart=header['tstart']+first_bin*time_factor*header['tsamp']/86400.)
        if 'nsamples' in output_header:
            output_header['nsamples'] = output_n
        if 'signed' in output_header:
            output_header['signed'] = 0
        step = max(1, (32 << 20)//(width*time_factor))
        with source.open('rb') as inp, Path(target).open('xb') as out:
            inp.seek(offset + first_bin*time_factor*width)
            write_header(out, output_header)
            for first in range(0, output_n, step):
                count = min(output_n-first, step)
                size = count*time_factor*width
                data = np.fromfile(inp, dtype='u1', count=size)
                if len(data) != size:
                    raise EOFError('Truncated SIGPROC payload')
                packed = cp.asarray(data)
                result = cp.empty(count*nband, dtype=cp.float32)
                integrate(((result.size+255)//256,), (256,), (packed, masks, fill, result,
                          np.int32(nband), np.int32(channel_factor//8), np.int32(time_factor),
                          np.int32(result.size)))
                result.get().tofile(out)
    return dict(raw_samples=raw_samples, output_samples=output_n, output_channels=nband,
                raw_sample_offset=first_bin*time_factor,
                time_factor=time_factor, channel_factor=channel_factor, discarded_raw_samples=raw_samples%time_factor,
                input_zap_count=len(zaps), output_dt=output_header['tsamp'], output_df=output_header['foff'])


def expand_search_mask(outdir, base, raw_zap, details):
    """Translate native detector indices back to the raw frequency grid for diagnostics."""
    import json

    frame_path = Path(outdir) / 'dedispersion_frame.json'
    frame = json.loads(frame_path.read_text())
    mask = Path(outdir) / (base+'_zap.chans')
    coarse = sorted(read_zap_channels(mask))
    channels = read_zap_channels(raw_zap) if raw_zap else set()
    factor = details['channel_factor']
    for band in coarse:
        channels.update(range(band*factor, (band+1)*factor))
    mask.write_text(','.join(map(str, sorted(channels)))+'\n')
    frame['raw_sample_offset'] = details['raw_sample_offset']
    frame['sp_scrunch'] = dict(details, detected_coarse_channels=coarse)
    frame_path.write_text(json.dumps(frame))
