"""Bounded raw-data reads for single-pulse frequency-time diagnostics."""

import math
from pathlib import Path
import warnings

import numpy as np

from psrfits import psrfits_subint

K_DM = 1 / 0.000241  # s MHz^2 / (pc cm^-3), as in pulsar_dedisp


def unpack_samples(values, nbits, lsb_first):
    if nbits >= 8:
        return values
    shifts = np.arange(0, 8, nbits, dtype=np.uint8)
    if not lsb_first:
        shifts = shifts[::-1]
    return ((values.reshape(-1, 1) >> shifts) & ((1 << nbits) - 1)).ravel()


class RawObservation:
    """Read calibrated Stokes I over a sample interval, without loading the observation."""

    def __init__(self, path):
        self.path = Path(path)
        self.hdus = None
        if self.path.suffix.lower() in ('.fits', '.fit', '.sf'):
            from astropy.io import fits
            self.hdus = fits.open(path, memmap=True)
            primary = self.hdus[0].header
            self.sub = psrfits_subint(self.hdus)
            header = self.sub.header
            self.nchan = int(header['NCHAN'])
            self.npol = int(header['NPOL'])
            self.nbits = int(header['NBITS'])
            self.block = int(header['NSBLK'])
            data_format = self.sub.columns['DATA'].format
            self.bit_column = data_format.format == 'X'
            if self.bit_column and (self.nbits != 1 or data_format.repeat != self.block * self.npol * self.nchan):
                self.hdus.close()
                raise ValueError('PSRFITS DATA bit columns require NBITS=1 and NSBLK*NPOL*NCHAN bits per row')
            self.n = int(header['NAXIS2']) * self.block
            self.dt = float(header['TBIN'])
            self.freq = np.asarray(self.sub.data['DAT_FREQ'][0], dtype=float).ravel()
            self.pol_type = ''.join(header.get('POL_TYPE', 'INTEN').upper().split())
            self.planes = 2 if self.pol_type in ('AABB', 'AABBCRCI') else 1
            self.zero_offset = float(header.get('ZERO_OFF', 0))
            self.epoch = primary['STT_IMJD'] + (primary['STT_SMJD'] + primary['STT_OFFS']) / 86400
            if 'OFFS_SUB' in self.sub.columns.names:
                self.epoch += (float(self.sub.data['OFFS_SUB'][0]) - self.block * self.dt / 2) / 86400
            self.beam = primary.get('IBEAM', primary.get('BEAM_ID', header.get('IBEAM', header.get('BEAM_ID'))))
            self.refdm = 0.0  # native PSRFITS reader uses zero reference DM
        else:
            from pisces_pipeline import read_filterbank_metadata
            header = read_filterbank_metadata(path)
            self.nchan, self.nbits = int(header['nchans']), int(header['nbits'])
            if header['nifs'] != 1:
                raise ValueError('Filterbank must contain Stokes I (nifs=1)')
            self.dt, self.epoch = float(header['tsamp']), float(header['tstart'])
            self.freq = header['fch1'] + header['foff'] * np.arange(self.nchan)
            if self.nchan * self.nbits % 8:
                raise ValueError('Filterbank spectra must be byte-aligned')
            self.bytes_per_sample = self.nchan * self.nbits // 8
            self.offset = header['header_bytes']
            self.n = int(header.get('pisces_nsamples', header.get('nsamples',
                         (self.path.stat().st_size - self.offset) // self.bytes_per_sample)))
            self.beam, self.refdm = header.get('ibeam'), float(header.get('refdm', 0))
            self.dtype = {1: 'u1', 2: 'u1', 4: 'u1', 8: 'i1' if header.get('signed') else 'u1',
                          16: '<i2' if header.get('signed') else '<u2', 32: '<f4'}[self.nbits]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if self.hdus is not None:
            # Release the HDU's cached Column references before FITS_rec cleanup;
            # otherwise Astropy preserves them by copying every mapped column.
            del self.sub.columns
            self.hdus.close()

    def read(self, start, stop):
        """Return [time, channel] float32; NaN encodes invalid or unavailable data."""
        result = np.full((stop - start, self.nchan), np.nan, dtype=np.float32)
        lo, hi = max(0, start), min(self.n, stop)
        if hi <= lo:
            return result
        if self.hdus is None:
            with self.path.open('rb') as stream:
                stream.seek(self.offset + lo * self.bytes_per_sample)
                values = np.fromfile(stream, dtype=self.dtype,
                                     count=(hi - lo) * self.bytes_per_sample // np.dtype(self.dtype).itemsize)
            result[lo-start:hi-start] = unpack_samples(values, self.nbits, True).reshape(-1, self.nchan)
            return result
        data = self.sub.data
        for row in range(lo // self.block, (hi - 1) // self.block + 1):
            origin = row * self.block
            first, last = max(lo, origin), min(hi, origin + self.block)
            elements = self.npol * self.nchan
            if self.bit_column:
                # Slice the table first so Astropy unpacks only this row.
                values = data[row:row+1]['DATA'][0, (first-origin)*elements:(last-origin)*elements]
            else:
                if self.nbits < 8:
                    elements = elements * self.nbits // 8
                packed = np.asarray(data['DATA'][row]).ravel()[(first-origin)*elements:(last-origin)*elements]
                values = unpack_samples(packed, self.nbits, False)
            values = values.reshape(last-first, self.npol, self.nchan)[:, :self.planes]
            shape = (self.npol, self.nchan)
            scales = np.asarray(data['DAT_SCL'][row], dtype=np.float32).reshape(shape) if 'DAT_SCL' in data.names else np.ones(shape)
            offsets = np.asarray(data['DAT_OFFS'][row], dtype=np.float32).reshape(shape) if 'DAT_OFFS' in data.names else np.zeros(shape)
            weights = np.asarray(data['DAT_WTS'][row], dtype=np.float32).ravel() if 'DAT_WTS' in data.names else np.ones(self.nchan)
            intensity = ((values.astype(np.float32) - self.zero_offset) * scales[:self.planes] + offsets[:self.planes]).sum(axis=1) * weights
            intensity[:, weights <= 0] = np.nan
            result[first-start:last-start] = intensity
        return result


def matched_scores(profiles, on, off):
    """Measure the pulse against equal-width windows outside the pulse."""
    profiles = np.asarray(profiles, dtype=float)
    width = np.count_nonzero(on)
    valid_off = np.convolve(off.astype(int), np.ones(width, dtype=int), mode='valid') == width
    finite = np.isfinite(profiles)
    sums = np.vstack([np.zeros(profiles.shape[1]), np.cumsum(np.where(finite, profiles, 0), axis=0)])
    counts = np.vstack([np.zeros(profiles.shape[1]), np.cumsum(finite, axis=0)])
    smooth = (sums[width:] - sums[:-width]) / width
    smooth[(counts[width:] - counts[:-width]) != width] = np.nan
    baseline = smooth[valid_off]
    scatter = np.nanstd(baseline, axis=0)
    scores = (np.mean(profiles[on], axis=0) - np.nanmean(baseline, axis=0)) / np.where(scatter > 0, scatter, np.nan)
    scores[np.isfinite(baseline).sum(axis=0) < 4] = np.nan
    return scores


def band_profiles(waterfall, bands):
    """Average contiguous frequency bins, keeping masked channels out of the mean."""
    edges = np.linspace(0, waterfall.shape[1], min(bands, waterfall.shape[1])+1, dtype=int)
    finite = np.isfinite(waterfall)
    sums = np.add.reduceat(np.where(finite, waterfall, 0), edges[:-1], axis=1)
    counts = np.add.reduceat(finite.astype(np.int32), edges[:-1], axis=1)
    profiles = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
    return profiles, edges


def spectral_support(waterfall, frequencies, on, off):
    """Test whether the aligned signal survives exclusion of a localized band."""
    scores = matched_scores(band_profiles(waterfall, 8)[0], on, off)
    full = matched_scores(band_profiles(waterfall, 1)[0], on, off)[0]
    best = None
    nchan = waterfall.shape[1]
    valid = np.isfinite(waterfall).any(axis=0)
    # Look at physical bands from 1/8 down to 1/512 of the observed bandwidth.
    # A 6-sigma local excess alone is not enough: the remaining band must
    # independently lack support after removing the localized excess.
    for size in sorted(set(min(k, nchan) for k in (8, 32, 128, 512))):
        if size < 8:
            continue
        profiles, edges = band_profiles(waterfall, size)
        local = matched_scores(profiles, on, off)
        if not np.isfinite(local).any():
            continue
        peak = int(np.nanargmax(local))
        if best is None or local[peak] > best[0]:
            best = (local[peak], edges[peak], edges[peak+1])
    residual, fraction, interval, peak_snr = None, None, None, None
    if best is not None:
        peak_snr, lo, hi = best
        # Pad the measured interval to handle signals straddling bin edges.
        pad = max(1, (hi-lo)//2)
        lo, hi = max(0, lo-pad), min(nchan, hi+pad)
        keep = valid.copy()
        keep[lo:hi] = False
        fraction = float(1-keep.sum()/valid.sum())
        interval = [float(frequencies[lo]), float(frequencies[hi-1])]
        if keep.any():
            residual = matched_scores(band_profiles(waterfall[:, keep], 1)[0], on, off)[0]
    def number(value):
        return float(value) if value is not None and np.isfinite(value) else None
    return dict(subband_snr=[number(s) for s in scores], aligned_snr=number(full),
                narrowband_peak_snr=number(peak_snr), narrowband_residual_snr=number(residual),
                narrowband_excised_fraction=fraction, narrowband_frequency_mhz=interval,
                valid_channel_fraction=float(valid.mean()))


def zero_dm_support(waterfall, times, delays, width):
    """Compare raw DM=0 with the candidate DM over the same local pulse window.

    The input waterfall is already shifted at the candidate DM. Undo these
    shifts locally, placing the band-centre raw arrival near the time origin.
    Only use this test when zero and candidate DM are physically unresolved.
    """
    valid = np.isfinite(waterfall).any(axis=0)
    if not valid.any() or len(times) < 2:
        return {}
    step = times[1]-times[0]
    lo, hi = delays[valid].min(), delays[valid].max()
    centre = (lo+hi)/2
    radius = (hi-lo)/2+max(width/2, step)
    if radius+2*width >= max(abs(times[0]), abs(times[-1])):
        return {}
    shifts = np.rint((centre-delays)/step).astype(int)
    indices = np.arange(len(times))[:, None]+shifts[None, :]
    aligned = np.take_along_axis(waterfall, np.clip(indices, 0, len(times)-1), axis=0)
    aligned[(indices < 0) | (indices >= len(times))] = np.nan
    profile = band_profiles(aligned, 1)[0][:, 0]
    profile[np.isfinite(aligned).sum(axis=1) < .8*valid.sum()] = np.nan
    nbox = max(1, round(width/step))
    kernel = np.ones(nbox)/nbox
    rolling = np.convolve(profile, kernel, mode='valid')
    centres = np.convolve(times, kernel, mode='valid')
    nearby = np.flatnonzero((np.abs(centres) <= radius) & np.isfinite(rolling))
    if not len(nearby):
        return {}
    peak = nearby[np.argmax(rolling[nearby])]
    on = np.zeros(len(times), dtype=bool)
    on[peak:peak+nbox] = True
    off = np.abs(times) >= max(2*width, radius+width)
    score = matched_scores(profile[:, None], on, off)[0]
    bands = matched_scores(band_profiles(aligned, 8)[0], on, off)
    return {'zero_dm_snr': float(score) if np.isfinite(score) else None,
            'zero_dm_subband_hits': int(np.count_nonzero(bands >= 3)),
            'zero_dm_raw_offset_ms': float((centres[peak]+centre)*1000)}


def packed_fil_waterfall(raw, center, delay, offsets, step):
    """Gather only the requested SIGPROC channel bits at their delayed times."""
    result = np.full((len(offsets), raw.nchan), np.nan, dtype=np.float32)
    first = max(0, int(center + offsets.min() + delay.min()))
    stop = min(raw.n, int(center + offsets.max() + delay.max() + step))
    if first >= stop:
        return result
    packed = np.memmap(raw.path, dtype=np.uint8, mode='r',
                       offset=raw.offset + first * raw.bytes_per_sample,
                       shape=(stop-first, raw.bytes_per_sample))
    bit_index = np.arange(raw.nchan) * raw.nbits
    byte_index = bit_index // 8
    shifts = (bit_index % 8).astype(np.uint8)
    bit_mask = (1 << raw.nbits) - 1
    # A slab contains at most ~1M gathered values, including time averaging.
    time_slab = max(1, 1048576 // raw.nchan)
    bins = max(1, time_slab // step)
    for start in range(0, len(offsets), bins):
        times = center - first + offsets[start:start+bins, None] + delay
        total = np.zeros(times.shape, dtype=np.int64)
        count = np.zeros_like(total)
        for substart in range(0, step, time_slab):
            suboffsets = np.arange(substart, min(substart+time_slab, step))
            indices = times[:, None, :] + suboffsets[:, None]
            valid = (indices >= 0) & (indices < len(packed))
            np.clip(indices, 0, len(packed)-1, out=indices)
            values = (packed[indices, byte_index] >> shifts) & bit_mask
            total += np.sum(values, axis=1, where=valid, dtype=np.int64)
            count += valid.sum(axis=1)
        np.divide(total, count, out=result[start:start+bins], where=count > 0)
    return result


def aligned_waterfall(raw, center, delay, offsets, step):
    if raw.hdus is None and raw.nbits < 8:
        return packed_fil_waterfall(raw, center, delay, offsets, step)
    waterfall = np.full((len(offsets), raw.nchan), np.nan, dtype=np.float32)
    order = np.argsort(delay)
    max_span = max(32, min(4096, 4000000 // raw.nchan))
    # Bound both raw-read memory and the channel-to-channel delay range per read.
    sorted_delay = delay[order]
    start = 0
    while start < len(order):
        stop = np.searchsorted(sorted_delay, delay[order[start]] + max_span // 2, side='right')
        channels = order[start:stop]
        shifts = delay[channels]
        bins_per_read = max(1, max_span // (2 * step))
        for index in range(0, len(offsets), bins_per_read):
            times = offsets[index:index + bins_per_read]
            # An extremely coarse DAT may span many raw samples. Bound the
            # averaging work in chunks as well as the dispersion lookahead.
            sums = np.zeros((len(times), len(channels)), dtype=np.float64)
            counts = np.zeros_like(sums)
            for block_start in range(0, step, max_span // 2):
                block_stop = min(step, block_start + max_span // 2)
                positions = center + times[:, None] + np.arange(block_start, block_stop)
                lo = int(positions.min() + shifts.min())
                hi = int(positions.max() + shifts.max() + 1)
                data = raw.read(lo, hi)
                gather = data[positions[..., None] + shifts - lo, channels]
                sums += np.nansum(gather, axis=1)
                counts += np.isfinite(gather).sum(axis=1)
            waterfall[index:index+len(times), channels] = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
        start = stop
    return waterfall


def inspect_raw(path, candidate, context):
    """Align each channel at the searched DM; compute off-pulse normalized subband S/N."""
    with RawObservation(path) as raw:
        width = candidate['width_ms'] / 1000
        center = candidate['raw_sample']
        if center is None:
            raise ValueError('Raw sample mapping unavailable')
        delay = np.rint(K_DM * candidate['signed_trial_dm'] *
                        (raw.freq**-2 - candidate['reference_frequency_mhz']**-2) / raw.dt).astype(np.int64)
        # Keep ~12 widths of data and at least 50 ms, preserving the pulse even
        # when the raw data have much finer sampling than the search DAT.
        half = max(16, math.ceil(max(6 * width, .025) / raw.dt))
        step = max(1, math.ceil(2 * half / 512))
        half = math.ceil(half / step) * step
        offsets = np.arange(-half, half, step)
        waterfall = aligned_waterfall(raw, center, delay, offsets, step)
        saved_mask = context.get('zap_channels', [])
        if saved_mask:
            waterfall[:, np.asarray(saved_mask, dtype=int)] = np.nan
        times = (offsets + (step - 1) / 2) * raw.dt
        off = np.abs(times) >= 2 * max(width, step * raw.dt)
        on = np.abs(times) <= max(width / 2, step * raw.dt / 2)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mean = np.nanmedian(waterfall[off], axis=0)
            noise = np.nanstd(waterfall[off], axis=0)
            waterfall = (waterfall - mean) / np.where(noise > 0, noise, np.nan)
            # Use frequency order even for descending-frequency instruments.
            frequency_order = np.argsort(raw.freq)
            waterfall = waterfall[:, frequency_order]
            frequencies = raw.freq[frequency_order]
            support = spectral_support(waterfall, frequencies, on, off)
            if (not candidate.get('zero_dm_resolved', True) and raw.refdm == 0
                    and not context.get('invDM', False)):
                support.update(zero_dm_support(waterfall, times, delay[frequency_order]*raw.dt, width))
        return dict(support, times_ms=times*1000, frequencies=frequencies, waterfall=waterfall)
