#!/usr/bin/env python3
"""Group and inspect PRESTO single-pulse triggers, including offline replotting."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from decimal import Decimal
import gzip
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import warnings

import numpy as np
from scipy.special import erf

from archive_fold import read_zap_channels
from memory_cache import raw_cache_source
from sifter import read_inf_metadata
from singlepulse_cutout import K_DM, RawObservation, band_profiles, inspect_raw
from presto_singlepulse_list import DEFAULT_LIMITS
from singlepulse_astroflow import save_model_image
CLASSES = ('priority', 'review', 'rfi')


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def load_events(dat_files, source=None, run_dir=None, raw_source=None):
    """Keep exact trial coordinates, original file/line provenance and empty trials."""
    dat_files = [Path(path).resolve() for path in dat_files]
    if not dat_files or len(set(dat_files)) != len(dat_files):
        raise ValueError('Expected a nonempty, unique current-run DAT manifest')
    run_dir = Path(run_dir or dat_files[0].parent)
    config = read_json(run_dir / 'run_config.json')
    frame = read_json(run_dir / 'dedispersion_frame.json')
    mode = read_json(run_dir / 'dedispersion_mode.json')
    source = source or config.get('filename')
    source = str(Path(source).resolve()) if source else None
    # A memory input contains the complete original bytes, including all headers.
    raw_source = str(Path(raw_source).resolve()) if raw_source else None
    raw_path = raw_source if raw_source and Path(raw_source).is_file() else source
    trials, events = [], []
    for path in dat_files:
        inf = path.with_suffix('.inf')
        meta = read_inf_metadata(inf)
        fields = dict(tuple(x.strip() for x in line.rsplit('=', 1)) for line in inf.read_text().splitlines() if '=' in line)
        low = float(fields.get('Central freq of low channel (Mhz)', 0))
        nchan = int(fields.get('Number of channels', 0))
        df = float(fields.get('Channel bandwidth (Mhz)', 0))
        trials.append(dict(meta, dat=str(path), fmin=low, fmax=low + max(0, nchan-1)*abs(df), nchan=nchan, df=abs(df),
                           epoch_text=fields.get('Epoch of observation (MJD)')))
    trials.sort(key=lambda row: (row['dm'], row['dat']))
    reference_trial = trials[0]
    for trial in trials[1:]:
        if trial.get('barycentric', False) != reference_trial.get('barycentric', False):
            raise ValueError('DAT manifest mixes barycentric and topocentric trials')
        if not reference_trial.get('barycentric', False) and 'epoch_mjd' in trial and 'epoch_mjd' in reference_trial:
            if abs(trial['epoch_mjd']-reference_trial['epoch_mjd'])*86400 > max(2e-6, .5*min(trial['dt'], reference_trial['dt'])):
                raise ValueError('DAT trials do not share an observation start epoch')
    for index, trial in enumerate(trials):
        table = Path(trial['dat']).with_suffix('.singlepulse')
        for line_number, line in enumerate(table.read_text().splitlines(), 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            dm, snr, timestamp, sample, downfact = line.split()
            sample, downfact, snr = int(sample), int(downfact), float(snr)
            if not (0 <= sample < trial['N'] and downfact > 0 and math.isfinite(snr)):
                raise ValueError(f'Invalid trigger at {table}:{line_number}')
            # PRESTO serializes DM and time at limited precision. The INF and
            # integer sample recover their actual trial values.
            events.append({'trial': index, 'row': line_number, 'sample': sample, 'downfact': downfact,
                           'snr': snr, 'reported_dm': dm, 'reported_time': timestamp})
    first = trials[0]
    inverse = mode.get('invDM', config.get('invDM', False))
    raw_meta = {}
    raw_error = None
    if raw_path:
        try:
            with RawObservation(raw_path) as raw:
                raw_meta = {'raw_dt': raw.dt, 'raw_n': raw.n, 'raw_epoch': raw.epoch, 'beam': raw.beam,
                            'refdm': raw.refdm, 'fmin': float(np.min(raw.freq)), 'fmax': float(np.max(raw.freq)),
                            'nchan': raw.nchan}
        except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
            raw_error = str(exc)
    zap_path = config.get('zap') or frame.get('generated_zap_path')
    zap = sorted(read_zap_channels(zap_path)) if zap_path and Path(zap_path).is_file() else []
    fmin = raw_meta.get('fmin', first['fmin'])
    fmax = raw_meta.get('fmax', first['fmax'])
    nchan = raw_meta.get('nchan', first['nchan'])
    zap = [ch for ch in zap if ch < nchan]
    beam = raw_meta.get('beam')
    if beam is None and source:
        match = re.search(r'(?:^|[_-])M(\d{2})(?:[_\-.]|$)', Path(source).name, re.I)
        if match:
            beam = int(match.group(1))
    zerodm = mode.get('zerodm_mode')
    if zerodm is None and 'zerodm' in config:
        zerodm = 'legacy' if config['zerodm'] else 'off'
    context = dict(raw_meta, source=source, raw_error=raw_error, fmin=fmin, fmax=fmax, nchan=nchan,
                   beam=beam, zap_channels=zap, persistent_mask_fraction=len(zap)/nchan if nchan else None,
                   zerodm_mode=zerodm or 'unknown', invDM=bool(inverse), frame=frame,
                   time_window=config.get('time_window', '0:1'),
                   topo_epoch=frame.get('topo_epoch_mjd', first.get('epoch_mjd') if not first.get('barycentric') else None),
                   search_frame=frame.get('frame', 'bary' if first.get('barycentric') else 'topo'),
                   dat_rednoise=bool(config.get('rednoise', False)))
    if raw_source:
        context['raw_source'] = raw_source
    # Recover the reference sample from the exact selection used by pulsar_dedisp.
    if raw_meta and zap:
        channels = np.ones(nchan, dtype=bool)
        channels[zap] = False
        # Raw header frequency order is required to interpret channel zap indices.
        with RawObservation(raw_path) as raw:
            valid_freq = raw.freq[channels]
        if len(valid_freq) >= 2:
            context.update(band_fmin=float(valid_freq.min()), band_fmax=float(valid_freq.max()))
    if raw_meta:
        raw_start = math.floor(raw_meta['raw_n'] * float(context['time_window'].split(':')[0]))
        context['raw_offset'] = frame.get('raw_sample_offset', raw_start)
        if context['topo_epoch'] is not None:
            expected = raw_meta['raw_epoch'] + context['raw_offset'] * raw_meta['raw_dt']/86400
            if abs(expected-context['topo_epoch'])*86400 > max(2e-6, raw_meta['raw_dt']/2):
                context['raw_error'] = 'Raw observation epoch disagrees with DAT selection'
                context.pop('raw_offset')
    return {'version': 1, 'trials': trials, 'events': events, 'context': context}


def response(delta_dm, width, sweep_per_dm):
    """Gaussian pulse DM-loss envelope (Cordes & McLaughlin 2003)."""
    z = np.abs(np.asarray(delta_dm, dtype=float)) * sweep_per_dm / max(width, 1e-15) * math.sqrt(math.log(2))
    # Convert a full-width-at-half-maximum pulse to the Gaussian integration variable.
    result = np.ones_like(z)
    np.divide(math.sqrt(math.pi)*erf(z), 2*z, out=result, where=z > 1e-10)
    return result


def dm_half_width(width, sweep_per_dm):
    # erf(z) sqrt(pi)/(2z) = 0.5 at z=1.7487.
    return 1.7487 / math.sqrt(math.log(2)) * width / sweep_per_dm if sweep_per_dm > 0 else 0.


def boxcar_response(delta_dm, width, sweep_per_dm):
    # Searching a wider boxcar at an offset DM recovers part of the mismatched pulse.
    return (1 + (np.asarray(delta_dm)*sweep_per_dm/max(width, 1e-15))**2)**(-.25)


def topo_sample(sample, frame):
    """Invert the recorded barycentric insert/delete map in integer sample space."""
    shift = 0
    for position, direction in frame.get('events', []):
        output_position = position + shift
        if sample < output_position:
            break
        if direction > 0 and sample == output_position:
            return position, 'inserted'
        shift += direction
    original = sample - shift
    if frame.get('input_samples') is not None and original >= frame['input_samples']:
        return None, 'padding'
    return original, 'mapped'


def arrival_fields(peak, trial, context):
    sample = peak['sample']
    dt = trial['dt']
    t = sample * dt
    search_frame = context['search_frame']
    topo, bary = None, None
    status = 'native'
    if search_frame == 'bary':
        if trial.get('epoch_mjd') is not None:
            bary = str(Decimal(trial.get('epoch_text') or str(trial['epoch_mjd'])) + Decimal(sample)*Decimal(str(dt))/Decimal(86400))
        if context['frame'].get('applied'):
            sample, status = topo_sample(sample, context['frame'])
        else:
            sample, status = None, 'missing_barycentric_map'
    raw_sample = None
    if sample is not None:
        if context['topo_epoch'] is not None:
            topo = str(Decimal(str(context['topo_epoch'])) + Decimal(sample)*Decimal(str(dt))/Decimal(86400))
        if 'raw_offset' in context:
            raw_sample = context['raw_offset'] + round(sample * dt/context['raw_dt'])
    return {'time_s': t, 'sample': peak['sample'], 'topo_time_s': sample*dt if sample is not None else None,
            'topo_mjd_ref': topo, 'bary_mjd_inf': bary,
            'raw_sample': raw_sample, 'time_mapping': status, 'search_frame': search_frame}


def max_df(dt):
    # PRESTO list mode uses -m 100 seconds, with this discrete boxcar bank.
    return max([2] + [w for w in (2, 3, 4, 6, 9, 14, 20, 30, 45, 70, 100, 150, 220, 300) if w*dt <= 100])


def analyze_events(archive):
    trials, events, context = archive['trials'], archive['events'], archive['context']
    if not events:
        return []
    dm = np.asarray([t['dm'] for t in trials])
    dt = np.asarray([t['dt'] for t in trials])
    trial_index = np.asarray([e['trial'] for e in events], dtype=int)
    snr = np.asarray([e['snr'] for e in events])
    times = np.asarray([e['sample'] for e in events]) * dt[trial_index]
    widths = np.asarray([e['downfact'] for e in events]) * dt[trial_index]
    fmin, fmax = context.get('band_fmin', context['fmin']), context.get('band_fmax', context['fmax'])
    sweep = K_DM*(fmin**-2-fmax**-2) if 0 < fmin < fmax else 0.
    sign = -1 if context['invDM'] else 1
    reference = context.get('frame', {}).get('reference_frequency_mhz', context['fmin'] if sign == -1 else context['fmax'])
    # Group around the predicted residual-dispersion time at the band centre.
    slope = sign * K_DM * ((fmin**-2 + fmax**-2)/2 - reference**-2) if sweep else 0.
    aligned = times + slope * dm[trial_index]
    dm_trials = [[] for _ in trials]
    for index in np.argsort(aligned, kind='stable'):
        dm_trials[trial_index[index]].append(int(index))
    dm_trials = [np.asarray(ids, dtype=int) for ids in dm_trials]
    aligned_trials = [aligned[ids] for ids in dm_trials]
    # Flag sustained occupancy of many physical DM intervals and time bins.
    # Individual broad or bright pulses remain candidates even in flagged windows.
    seconds = np.floor(times).astype(int)
    storm = set()
    order = np.argsort(seconds, kind='stable')
    boundaries = np.r_[0, np.flatnonzero(np.diff(seconds[order]))+1, len(events)]
    for first, last in zip(boundaries[:-1], boundaries[1:]):
        if last-first < 256:
            continue
        ids = order[first:last]
        unique = np.unique(trial_index[ids])
        if len(unique) >= 32 and np.ptp(dm[unique]) >= .4*np.ptp(dm) and len(np.unique(np.floor(times[ids]*20))) >= 16:
            storm.add(int(seconds[ids[0]]))
    used = np.zeros(len(events), dtype=bool)
    groups = []
    for index in np.argsort(-snr, kind='stable'):
        if used[index]:
            continue
        peak = events[index]
        trial = trials[peak['trial']]
        peak_dm, width = trial['dm'], widths[index]
        half_dm = dm_half_width(width, sweep)
        # Wide boxcars at offset DMs can retain S/N far beyond the fixed-width
        # Gaussian half-power radius. Bound the group by the expected threshold
        # crossing of the widened boxcar, always relative to the same peak.
        radius = max(half_dm, width/sweep * math.sqrt(max(0, (snr[index]/6.)**4-1))) if sweep else 0.
        lo = np.searchsorted(dm, peak_dm-radius, side='left')
        hi = np.searchsorted(dm, peak_dm+radius, side='right')
        members = [int(index)]
        used[index] = True
        for neighbor in range(lo, hi):
            delta_dm = dm[neighbor]-peak_dm
            # The wider off-DM tails can occur anywhere within the residual
            # sweep. Same-DM hits have the stricter peak-width restriction.
            max_width = float(dt[neighbor] * 300)
            tolerance = .5*(width+max_width) + .5*abs(delta_dm)*sweep + max(dt[neighbor], trial['dt'])
            left = np.searchsorted(aligned_trials[neighbor], aligned[index]-tolerance)
            right = np.searchsorted(aligned_trials[neighbor], aligned[index]+tolerance, side='right')
            hits = dm_trials[neighbor][left:right]
            hits = hits[~used[hits]]
            difference = np.abs(aligned[hits]-aligned[index])
            if neighbor == peak['trial']:
                limit = .5*(width+widths[hits]) + max(dt[neighbor], trial['dt'])
            else:
                limit = .5*(width+widths[hits]) + .5*abs(delta_dm)*sweep + max(dt[neighbor], trial['dt'])
            eligible = hits[difference <= limit]
            members.extend(eligible.tolist())
            used[eligible] = True
        members.sort(key=lambda j: (trial_index[j], -snr[j], times[j]))
        # Use the strongest detection per exact trial to evaluate its DM curve.
        representatives = np.asarray([j for k, j in enumerate(members)
                                      if k == 0 or trial_index[j] != trial_index[members[k-1]]])
        member_dm, member_snr = dm[trial_index[representatives]], snr[representatives]
        shape_error = None
        if len(np.unique(member_dm)) >= 3 and sweep:
            fixed = response(member_dm-peak_dm, width, sweep)
            widened = boxcar_response(member_dm-peak_dm, width, sweep)
            measured = member_snr/snr[index]
            shape_error = float(min(np.sqrt(np.mean((measured-fixed)**2)), np.sqrt(np.mean((measured-widened)**2))))
        sides = bool(np.any(member_dm < peak_dm) and np.any(member_dm > peak_dm))
        refdm = context.get('refdm', 0.)
        physical_dm = refdm + sign*peak_dm
        zero_resolved = bool(sweep and abs(physical_dm) > half_dm and (not context['invDM'] or 'refdm' in context))
        polluted = int(seconds[index]) in storm
        classification, reason = 'review', 'insufficient DM response'
        if sweep and len(np.unique(member_dm)) >= 3 and sides and zero_resolved and physical_dm > 0 and shape_error is not None and shape_error <= .22:
            classification, reason = 'priority', 'dispersed DM peak with two-sided support'
        elif (sweep and not zero_resolved and context['zerodm_mode'] == 'off' and len(np.unique(member_dm)) >= 3
              and abs(physical_dm) <= .5*half_dm and (shape_error is None or shape_error > .22 or peak_dm == dm[0])):
            classification, reason = 'rfi', 'near zero DM with ambiguous or boundary response'
        if sweep and not zero_resolved and context['zerodm_mode'] != 'off':
            reason = 'near zero DM; Zero-DM contrast unavailable'
        if not sweep:
            reason = 'frequency coverage unavailable'
        elif physical_dm < 0 and zero_resolved:
            reason = 'negative nominal physical DM'
        if context['invDM'] and 'refdm' not in context:
            classification, reason = 'review', 'inverse trial; physical DM reference unavailable'
        if peak_dm == 0 and context['zerodm_mode'] == 'legacy':
            # The instantaneous channel mean has already been subtracted.
            # A zero-shift sum can retain numerical residuals which PRESTO
            # normalizes into spurious high-S/N triggers. Keep the evidence,
            # but do not accept the zero trial as a celestial candidate.
            classification, reason = 'rfi', 'DM=0 trial after Zero-DM subtraction has no dispersed signal contrast'
        if peak['downfact'] == max_df(trial['dt']):
            reason += '; widest searched boxcar'
        if polluted:
            reason += '; dense DM-time occupancy'
        arrival = arrival_fields(peak, trial, context)
        groups.append(dict(arrival, peak_event=int(index), members=members, trial_dm=float(peak_dm),
                           signed_trial_dm=float(sign*peak_dm), physical_dm=float(physical_dm) if not context['invDM'] or 'refdm' in context else None,
                           reference_frequency_mhz=float(reference), snr=float(snr[index]), width_ms=float(width*1000),
                           source_file=context.get('source'), zerodm_mode=context['zerodm_mode'],
                           persistent_mask_fraction=context['persistent_mask_fraction'], max_search_width_ms=max_df(trial['dt'])*trial['dt']*1000,
                           width_at_limit=peak['downfact'] == max_df(trial['dt']),
                           downfact=peak['downfact'], source_dat=trial['dat'], source_line=peak['row'],
                           dm_hits=len(np.unique(member_dm)), dm_fwhm=2*half_dm, dm_shape_error=shape_error,
                           zero_dm_resolved=zero_resolved, storm=bool(polluted), classification=classification, reason=reason,
                           beam=context.get('beam'), raw_status='not_checked', subband_hits=None, valid_subbands=None,
                           raw_valid_fraction=None, raw_aligned_snr=None, subband_snr=None, same_dm_count=0, local_periodic=False, plot=''))
    groups.sort(key=lambda row: (row['time_s'], row['trial_dm'], -row['snr']))
    # Same-DM recurrence is supporting context. Known instrument periods are
    # a review flag only, since real pulsars can also be periodic.
    ranked_dm = sorted(range(len(groups)), key=lambda i: groups[i]['trial_dm'])
    ranked_dm = np.asarray(ranked_dm, dtype=int)
    sorted_dm = np.asarray([groups[i]['trial_dm'] for i in ranked_dm])
    group_times = np.asarray([group['time_s'] for group in groups])
    group_dms = np.asarray([group['trial_dm'] for group in groups])
    topo_times = np.asarray([group['topo_time_s'] if group['topo_time_s'] is not None else np.nan for group in groups])
    for ordinal, group in enumerate(groups, 1):
        group['id'] = f'SP{ordinal:06d}'
        tolerance = .5*group['dm_fwhm']
        left = np.searchsorted(sorted_dm, group['trial_dm']-tolerance)
        right = np.searchsorted(sorted_dm, group['trial_dm']+tolerance, side='right')
        close_left = np.searchsorted(group_times, group['time_s']-group['width_ms']/1000)
        close_right = np.searchsorted(group_times, group['time_s']+group['width_ms']/1000, side='right')
        close_count = np.count_nonzero(np.abs(group_dms[close_left:close_right]-group['trial_dm']) <= tolerance)
        group['same_dm_count'] = int(right-left-close_count)
        if group['same_dm_count'] >= 3:
            # Sample dense recurrence neighborhoods at bounded cost.
            selected = np.linspace(left, right-1, min(64, right-left), dtype=int)
            intervals = topo_times[ranked_dm[selected]]-topo_times[ordinal-1]
            intervals = intervals[np.isfinite(intervals) & (np.abs(intervals) > group['width_ms']/1000)]
            if len(intervals) < 3:
                continue
            for period in (1., .02):
                phase_error = np.abs(intervals-period*np.rint(intervals/period))
                if np.mean(phase_error <= min(period*.05, max(trials[events[group['peak_event']]['trial']]['dt']*2, .0002))) >= .9:
                    group['local_periodic'] = True
                    break
    return groups


def select_plots(groups, limits):
    selected = []
    for classification, limit in zip(CLASSES, limits):
        ranked = [row for row in groups if row['classification'] == classification]
        if classification == 'priority':
            # A bright dispersed pulse can itself populate enough trials to trigger the storm flag.
            ranked.sort(key=lambda row: (-row['snr'], row['storm'], row['local_periodic'], row['id']))
        else:
            ranked.sort(key=lambda row: (row['storm'], row['local_periodic'], -row['snr'], row['id']))
        selected.extend(ranked[:limit] if limit else ranked)
    return selected


def verify_raw(group, context):
    source = context.get('source')
    cached = context.get('raw_source')
    raw = None
    if not (source or cached) or context.get('raw_error') or group['raw_sample'] is None or not group['reference_frequency_mhz']:
        group['raw_status'] = context.get('raw_error') or 'unavailable'
        return group, raw
    try:
        with raw_cache_source(source, cached) as raw_path:
            if not raw_path:
                group['raw_status'] = 'unavailable'
                return group, None
            raw = inspect_raw(raw_path, group, context)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        group['raw_status'] = f'unavailable: {exc}'
        return group, None
    scores = raw['subband_snr']
    group.update(raw_status='checked', subband_hits=sum(s is not None and s >= 3 for s in scores),
                 valid_subbands=sum(s is not None for s in scores), raw_valid_fraction=raw['valid_channel_fraction'],
                 raw_aligned_snr=raw['aligned_snr'], subband_snr=scores)
    keys = ('narrowband_peak_snr', 'narrowband_residual_snr', 'narrowband_excised_fraction', 'narrowband_frequency_mhz')
    group.update({key: raw[key] for key in keys})
    group.update({key: raw.get(key) for key in ('zero_dm_snr', 'zero_dm_subband_hits', 'zero_dm_raw_offset_ms')})
    peak, residual, fraction, _ = (raw[key] for key in keys)
    full = raw['aligned_snr']
    zero = raw.get('zero_dm_snr')
    if group['raw_valid_fraction'] >= .5 and group['valid_subbands'] >= 4:
        if (zero is not None and zero >= 6 and raw['zero_dm_subband_hits'] >= 3
                and (group.get('physical_dm') == 0 or (full is not None and zero >= 1.2*full))):
            group['classification'] = 'rfi'
            reason = 'undispersed broadband pulse dominates raw spectrum'
        elif (peak is not None and peak >= 6 and residual is not None and fraction <= .30
                and residual < 4 and (full is None or full < 4 or residual < .5*full)):
            group['classification'] = 'rfi'
            reason = 'localized spectral excess; no significant signal outside the excised band'
        elif full is not None and full < 4 and group['classification'] != 'rfi':
            group['classification'] = 'review'
            reason = 'weak aligned raw profile'
        else:
            reason = None
        if reason and reason not in group['reason']:
            group['reason'] += '; '+reason
    return group, raw


def local_dm_trials(trials, group, peak_index):
    """Choose actual nearby DM trials, retaining the peak and segment boundaries."""
    dm = np.asarray([trial['dm'] for trial in trials])
    span = 1.5 * group['dm_fwhm']
    lo = min(np.searchsorted(dm, group['trial_dm']-span), max(0, peak_index-5))
    hi = max(np.searchsorted(dm, group['trial_dm']+span, side='right'), min(len(dm), peak_index+6))
    ids = np.unique(np.r_[np.linspace(lo, hi-1, min(129, hi-lo), dtype=int), peak_index])
    unique = {dm[i]: i for i in ids}
    unique[dm[peak_index]] = peak_index
    return [trials[unique[d]] for d in sorted(unique)]


def normalize_rows(data, off):
    """Normalize each row using only its off-pulse time bins."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        baseline = np.nanmedian(data[:, off], axis=1)
        sigma = 1.4826*np.nanmedian(np.abs(data[:, off]-baseline[:, None]), axis=1)
        sigma = np.where(sigma > 0, sigma, np.nanstd(data[:, off], axis=1))
    return (data-baseline[:, None])/np.where(sigma > 0, sigma, np.nan)[:, None]


def dat_dm_time(trials, center, half_ms, width_ms, bins=None, normalize=True):
    """Read bounded DAT slices, then bin onto a shared physical time grid."""
    # About 12 display bins across the pulse, without exceeding 512 bins.
    if bins is None:
        bins = min(512, max(64, math.ceil(48*half_ms/width_ms)))
    edges = np.linspace(-2*half_ms, 2*half_ms, bins+1)
    times = (edges[1:]+edges[:-1])/2
    matrix = np.full((len(trials), len(times)), np.nan)
    for i, trial in enumerate(trials):
        path = Path(trial['dat'])
        if not path.is_file():
            continue
        # A bin narrower than a native sample can still show that sample;
        # use nearest-sample interpolation rather than inventing sub-sample detail.
        dt = trial['dt']
        bounds = np.ceil((center+edges/1000)/dt-1e-9).astype(np.int64)
        lo, hi = max(0, bounds[0]-1), min(trial['N'], bounds[-1]+1)
        if hi <= lo:
            continue
        with path.open('rb') as stream:
            stream.seek(lo*4)
            values = np.fromfile(stream, dtype='<f4', count=hi-lo)
        hi = lo+len(values)
        left, right = np.clip(bounds[:-1], lo, hi)-lo, np.clip(bounds[1:], lo, hi)-lo
        counts = right-left
        sums = np.r_[0., np.cumsum(values, dtype=float)]
        row = np.divide(sums[right]-sums[left], counts, out=np.full(len(times), np.nan), where=counts > 0)
        nearest = np.rint((center+times/1000)/dt).astype(np.int64)-lo
        use = (counts == 0) & (nearest >= 0) & (nearest < len(values))
        row[use] = values[nearest[use]]
        matrix[i] = row
    if normalize:
        matrix = normalize_rows(matrix, np.abs(times) >= 2*width_ms)
    return times, matrix


def astroflow_trials(trials, group, peak_index):
    """Use AstroFlow's nominal 600-DM window; extend it for wide pulses."""
    dms = np.asarray([trial['dm'] for trial in trials])
    span = max(600., 3*group['dm_fwhm'])
    start = max(dms[0], min(group['trial_dm']-span/2, dms[-1]-span))
    lo = np.searchsorted(dms, start)
    hi = np.searchsorted(dms, start+span, side='right')
    ids = np.unique(np.r_[np.linspace(lo, hi-1, min(601, hi-lo), dtype=int), peak_index])
    unique = {dms[i]: i for i in ids}
    unique[dms[peak_index]] = peak_index
    return [trials[unique[dm]] for dm in sorted(unique)]


def export_astroflow(group, trials, directory, renderer=None):
    """Save native-format DM-time pixels, separate from the human-readable plot."""
    filename = 'ai/'+group['id']+'.png'
    path = Path(directory)/filename
    if len(trials) < 2 or not all(Path(t['dat']).is_file() for t in trials):
        # The native image survives intermediate-file cleanup.
        if group.get('ai_image') != filename or not path.is_file():
            group['ai_image'] = ''
        return
    # The 0.5-s / 600-DM geometry follows AstroFlow's example. Short DM
    # grids need shorter time windows to keep the sweep slope comparable.
    dm_span = trials[-1]['dm']-trials[0]['dm']
    span = max(.1, .5*dm_span/600, 16*group['width_ms']/1000)
    end = min(t['N']*t['dt'] for t in trials)
    span = min(span, end)
    start = max(0., min(group['time_s']-span/2, end-span))
    center = start+span/2
    # As in AstroFlow's time-downsampling option, integrate raw samples before
    # resizing. Preserve about twelve independent time bins across the boxcar.
    bin_dt = max(min(t['dt'] for t in trials), group['width_ms']/12000)
    bins = max(2, min(2048, round(span/bin_dt)))
    times, matrix = dat_dm_time(trials, center, span*250, group['width_ms'], bins=bins, normalize=False)
    if not np.isfinite(matrix).all() or np.ptp(matrix) == 0:
        group['ai_image'] = ''
        return
    dms = np.asarray([trial['dm'] for trial in trials])
    # AstroFlow maps image y linearly onto DM (low DM at the top).
    # Resample a nonuniform DDplan grid in physical DM, not trial index.
    if not np.allclose(np.diff(dms), np.diff(dms)[0]):
        grid = np.linspace(dms[0], dms[-1], len(dms))
        matrix = np.column_stack([np.interp(grid, dms, column) for column in matrix.T])
    renderer = save_model_image(matrix, path, renderer=renderer or 'auto')
    group.update(ai_image=filename, ai_dm_min=float(dms[0]), ai_dm_max=float(dms[-1]),
                 ai_time_start_s=float(start), ai_time_end_s=float(start+span),
                 ai_renderer=renderer)


SCREEN_SNR = 8.
SCREEN_AI = .4
STRONG_SNR = 15.
SELECTED_REASONS = ('ai_physical', 'strong_physical')


def select_screen_candidate(group):
    """Apply the validated union of AI and strong dispersed-pulse evidence."""
    if group['classification'] == 'rfi':
        return 'rfi'
    if group['snr'] < SCREEN_SNR:
        return 'below_snr'
    if group['snr'] < STRONG_SNR and not group['ai_pass']:
        return 'ai_not_available' if group['ai_pass'] is None else 'ai_below_threshold'
    if group['raw_status'] != 'checked':
        return 'raw_unavailable'
    raw_snr = group['raw_aligned_snr']
    if raw_snr is None:
        return 'insufficient_spectral_support'
    if (group['snr'] >= STRONG_SNR and group['zero_dm_resolved'] and raw_snr >= 6
            and group['valid_subbands'] >= 4 and group['subband_hits'] >= 3):
        return 'strong_physical'
    if group['ai_pass'] and raw_snr >= 4 and group['subband_hits'] >= 2:
        return 'ai_physical'
    return 'insufficient_spectral_support'


def export_for_screen(task):
    group, trials, directory = task
    export_astroflow(group, trials, directory, renderer='pillow-viridis')
    return group


def verify_for_screen(task):
    group, context = task
    group, _ = verify_raw(group, context)
    return group


def screen_batch(batch, trials, events, context, directory, temporary, model, map_tasks):
    tasks = [(row, astroflow_trials(trials, row, events[row['peak_event']]['trial']), temporary) for row in batch]
    prepared = list(map_tasks(export_for_screen, tasks))
    scores = model.score(prepared, temporary)
    for row in prepared:
        row.update(scores.get(row['id'], {'ai_status': 'not_available'}))
    inspect = [(row, context) for row in prepared if row['ai_pass'] or row['snr'] >= STRONG_SNR]
    verified = {row['id']: row for row in map_tasks(verify_for_screen, inspect)}
    for original, row in zip(batch, prepared):
        original.update(verified.get(row['id'], row))
        reason = select_screen_candidate(original)
        original.update(selected=reason in SELECTED_REASONS, selection_reason=reason)
        name = original['ai_image']
        if not name:
            continue
        if original['selected']:
            (directory/'ai').mkdir(exist_ok=True)
            (Path(temporary)/name).replace(directory/name)
        else:
            (Path(temporary)/name).unlink()
            original['ai_image'] = ''
    return len(scores), len(inspect)


def screen_candidates(archive, directory, model_path, ncpus):
    """Score bounded batches, inspect spectra only for potential survivors."""
    from singlepulse_astroflow import OnnxAstroFlow

    started = time.monotonic()
    groups = archive['candidates']
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    archive['screening'] = dict(snr_min=SCREEN_SNR, ai_threshold=SCREEN_AI,
                                strong_snr_min=STRONG_SNR, renderer='pillow-viridis',
                                backend='onnx-cpu', model=str(model_path), model_sha256=None,
                                eligible=0, scored=0, raw_attempted=0, raw_checked=0, selected=0)
    for row in groups:
        row.update(initial_classification=row['classification'], selected=False,
                   selection_reason='rfi' if row['classification'] == 'rfi' else 'below_snr',
                   ai_image='', ai_status='not_scored', ai_confidence=None, ai_pass=None, ai_bbox=None, ai_max_any=None)
    eligible = [row for row in groups if row['classification'] != 'rfi' and row['snr'] >= SCREEN_SNR]
    if not eligible:
        return

    model = OnnxAstroFlow(model_path, min(ncpus, 4))
    archive['screening']['model_sha256'] = model.model_sha256
    context = {key: value for key, value in archive['context'].items() if key != 'frame'}
    workers = min(ncpus, len(eligible))
    thread_vars = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')
    previous_env = {key: os.environ.get(key) for key in thread_vars}
    scored = checked = 0
    try:
        for key in thread_vars:
            os.environ[key] = '1'
        with tempfile.TemporaryDirectory(prefix='.screen-', dir=directory) as temporary, ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            # Keep temporary PNGs and queued DAT descriptors bounded. Workers
            # are idle during CPU inference, sharing the same CPU budget.
            map_tasks = map if workers == 1 else pool.map
            for start in range(0, len(eligible), 128):
                batch = eligible[start:start+128]
                nscore, ncheck = screen_batch(batch, archive['trials'], archive['events'], context,
                                              directory, temporary, model, map_tasks)
                scored += nscore
                checked += ncheck
                if start == 0 or start+len(batch) == len(eligible) or (start//128+1) % 8 == 0:
                    print(f'[SINGLEPULSE] AI screening {start+len(batch)}/{len(eligible)}; '
                          f'{sum(row["selected"] for row in eligible)} retained', flush=True)
    finally:
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    archive['screening'].update(eligible=len(eligible), scored=scored, raw_attempted=checked,
                                raw_checked=sum(row['raw_status'] == 'checked' for row in groups),
                                selected=sum(row['selected'] for row in groups))
    print(f'[SINGLEPULSE] Joint screening: {len(eligible)} eligible, {scored} scored, '
          f'{archive["screening"]["raw_checked"]}/{checked} raw spectra checked, {archive["screening"]["selected"]} retained '
          f'in {time.monotonic()-started:.2f} s', flush=True)


def raw_dm_time(raw, trials, group, context):
    """Offline approximation from the locally dedispersed dynamic spectrum."""
    profiles, edges = band_profiles(raw['waterfall'], 128)
    freq = np.array([raw['frequencies'][lo:hi].mean() for lo, hi in zip(edges[:-1], edges[1:])])
    times = raw['times_ms']
    matrix = np.full((len(trials), len(times)), np.nan)
    valid = np.isfinite(profiles).any(axis=0)
    delays = 1000*K_DM*(freq**-2-group['reference_frequency_mhz']**-2)
    for i, trial in enumerate(trials):
        signed_dm = (-1 if context['invDM'] else 1)*trial['dm']
        offsets = (signed_dm-group['signed_trial_dm'])*delays
        shifted = np.column_stack([np.interp(times+offsets[j], times, profiles[:, j], left=np.nan, right=np.nan)
                                   for j in range(len(freq))])
        counts = np.isfinite(shifted).sum(axis=1)
        matrix[i] = np.divide(np.nansum(shifted, axis=1), counts, out=np.full(len(times), np.nan),
                              where=(counts >= .8*valid.sum()) & (counts > 0))
    return times, normalize_rows(matrix, np.abs(times) >= 2*group['width_ms'])


def display_waterfall(raw, width_ms):
    """Average for display only; detection statistics use the finer raw cutout."""
    data, edges = band_profiles(raw['waterfall'], 256)
    times = raw['times_ms']
    freq = [raw['frequencies'][lo:hi].mean() for lo, hi in zip(edges[:-1], edges[1:])]
    factor = max(1, round(width_ms/(12*(times[1]-times[0]))))
    if factor > 1:
        starts = np.arange(0, len(times), factor)
        ends = np.r_[starts[1:], len(times)]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            data = np.asarray([np.nanmean(data[lo:hi], axis=0) for lo, hi in zip(starts, ends)])
        times = np.asarray([times[lo:hi].mean() for lo, hi in zip(starts, ends)])
    image = normalize_rows(data.T, np.abs(times) >= 2*width_ms)
    return times, freq, image


def render_candidate(task):
    group, trials, events, dm_trials, ai_trials, context, directory = task
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    verified, raw = verify_raw(dict(group), context)
    if 'selected' not in group:
        group = verified
        export_astroflow(group, ai_trials, directory)
    width = group['width_ms']
    half = max(25., 4*width)
    dms = [trial['dm'] for trial in dm_trials]
    times, image = dat_dm_time(dm_trials, group['time_s'], half, width)
    dm_source = 'search DAT'
    if not np.isfinite(image).any() and raw is not None:
        times, image = raw_dm_time(raw, dm_trials, group, context)
        dm_source = 'raw cutout approximation'
    fig, (ax, fx) = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True, sharex=True)
    if np.isfinite(image).any():
        ax.pcolormesh(times, dms, image, shading='nearest', cmap='viridis', vmin=-2, vmax=5)
    else:
        # A cleaned archive without the original input still retains detections.
        members = [events[i] for i in group['members']]
        dm = [trials[e['trial']]['dm'] for e in members]
        t = [(e['sample']*trials[e['trial']]['dt']-group['time_s'])*1000 for e in members]
        ax.scatter(t, dm, c=[e['snr'] for e in members], cmap='viridis', s=16)
        dm_source = 'detections only'
    ax.axhline(group['trial_dm'], color='white', ls='--', lw=.8, alpha=.7)
    ax.set(ylabel='DM (pc cm$^{-3}$)', title='DM-time ('+dm_source+')')
    if raw is not None:
        times, freq, image = display_waterfall(raw, width)
        fx.pcolormesh(times, freq, image, shading='nearest', cmap='viridis', vmin=-2, vmax=5)
    else:
        fx.text(.5, .5, f"Raw data {verified['raw_status']}", transform=fx.transAxes, ha='center', wrap=True, fontsize=9)
    fx.set(ylabel='Frequency (MHz)', title='Dedispersed frequency-time')
    for axis in (ax, fx):
        axis.axvline(0, color='white', ls='--', lw=.8, alpha=.7)
        axis.set(xlabel='Time relative to candidate (ms)', xlim=(-half, half))
    title = f"{group['id']} | {group['classification']} | t={group['time_s']:.6f} s | DM={group['trial_dm']:.6g} | S/N={group['snr']:.2f} | W={width:.3g} ms"
    if 'selected' in group:
        confidence = group['ai_confidence']
        title += f" | AI={confidence:.3f}" if confidence is not None else ' | AI=unavailable'
    fig.suptitle(title)
    filename = group['id']+'.png'
    temporary = Path(directory)/(filename+'.part')
    fig.savefig(temporary, format='png', dpi=115)
    plt.close(fig)
    temporary.replace(Path(directory)/filename)
    group['plot'] = filename
    return group


def write_archive(archive, directory):
    directory = Path(directory)
    archive_tmp = directory/'events.json.gz.part'
    csv_tmp = directory/'candidates.csv.part'
    with gzip.open(archive_tmp, 'wt') as stream:
        json.dump(archive, stream, separators=(',', ':'), allow_nan=False)
    groups = archive['candidates']
    fields = list(dict.fromkeys(key for row in groups for key in row if key != 'members')) if groups else ['id', 'classification', 'snr', 'trial_dm', 'time_s', 'width_ms', 'plot']
    if not groups and 'screening' in archive:
        fields += ['selected', 'selection_reason', 'ai_image', 'ai_status', 'ai_confidence', 'ai_pass', 'ai_bbox', 'ai_max_any']
    with csv_tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(groups)
    archive_tmp.replace(directory/'events.json.gz')
    csv_tmp.replace(directory/'candidates.csv')
    if 'screening' in archive:
        selected = [row for row in groups if row['selected']]
        selected.sort(key=lambda row: (-row['snr'], -(row['ai_confidence'] or 0.), row['id']))
        selected_tmp = directory/'selected_candidates.csv.part'
        with selected_tmp.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(selected)
        selected_tmp.replace(directory/'selected_candidates.csv')


def run_analysis(dat_files, directory, source=None, ncpus=8, limits=None, run_dir=None, screen_model=None,
                 raw_source=None):
    archive = load_events(dat_files, source=source, run_dir=run_dir, raw_source=raw_source)
    started = time.monotonic()
    archive['candidates'] = analyze_events(archive)
    print(f'[SINGLEPULSE] Grouped triggers in {time.monotonic()-started:.2f} s', flush=True)
    directory = Path(directory)
    previous = directory/'candidates.csv'
    old_plots = set()
    old_ai = set()
    if previous.is_file():
        with previous.open() as stream:
            rows = list(csv.DictReader(stream))
            old_plots = {row['plot'] for row in rows if re.fullmatch(r'SP\d+\.png', row.get('plot', ''))}
            old_ai = {row['ai_image'] for row in rows if re.fullmatch(r'ai/SP\d+\.png', row.get('ai_image', ''))}
    if screen_model is not None:
        screen_candidates(archive, directory, screen_model, ncpus)
    if limits is None:
        limits = (0, 0, 0) if screen_model is not None else DEFAULT_LIMITS
    process_plots(archive, directory, ncpus, limits)
    if screen_model is None:
        (directory/'selected_candidates.csv').unlink(missing_ok=True)
    new_plots = {row['plot'] for row in archive['candidates'] if row['plot']}
    for name in old_plots-new_plots:
        (directory/name).unlink(missing_ok=True)
    for name in old_ai-{row.get('ai_image') for row in archive['candidates']}:
        (directory/name).unlink(missing_ok=True)
    return archive


def process_plots(archive, directory, ncpus, limits, candidate_ids=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    groups = archive['candidates']
    if candidate_ids is not None:
        selected = [row for row in groups if row['id'] in candidate_ids]
        if len(selected) != len(set(candidate_ids)):
            raise ValueError('Unknown single-pulse candidate ID')
    else:
        selected = select_plots([row for row in groups if row['selected']] if 'screening' in archive else groups, limits)
    # Send only diagnostics context and event rows referenced by each candidate.
    plot_context = {key: value for key, value in archive['context'].items() if key != 'frame'}
    tasks = []
    for row in selected:
        ids = row['members']
        local_events = [archive['events'][i] for i in ids]
        local_row = dict(row, peak_event=ids.index(row['peak_event']), members=list(range(len(ids))))
        # Keep trial metadata global in the archive; each task only needs member trials and bounds.
        trial_ids = sorted(set([0, len(archive['trials'])-1] + [e['trial'] for e in local_events]))
        local_trials = [archive['trials'][i] for i in trial_ids]
        mapping = {i: j for j, i in enumerate(trial_ids)}
        local_events = [dict(e, trial=mapping[e['trial']]) for e in local_events]
        dm_trials = local_dm_trials(archive['trials'], row, archive['events'][row['peak_event']]['trial'])
        ai_trials = astroflow_trials(archive['trials'], row, archive['events'][row['peak_event']]['trial'])
        tasks.append((local_row, local_trials, local_events, dm_trials, ai_trials, plot_context, str(directory)))
    originals = {row['id']: row for row in groups}
    if tasks:
        workers = min(ncpus, len(tasks))
        if workers == 1:
            results = map(render_candidate, tasks)
            for result in results:
                original = originals[result['id']]
                result.update(members=original['members'], peak_event=original['peak_event'])
                original.update(result)
        else:
            thread_vars = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')
            previous_env = {key: os.environ.get(key) for key in thread_vars}
            try:
                for key in thread_vars:
                    os.environ[key] = '1'
                with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                    for result in pool.map(render_candidate, tasks, chunksize=1):
                        original = originals[result['id']]
                        result.update(members=original['members'], peak_event=original['peak_event'])
                        original.update(result)
            finally:
                for key, value in previous_env.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
    write_archive(archive, directory)
    counts = dict(Counter(row['classification'] for row in groups))
    print(f'[SINGLEPULSE] {len(archive["events"])} triggers -> {len(groups)} candidates {counts}; rendered {len(tasks)} PNGs in {directory}', flush=True)




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--manifest', type=Path, help='DAT list; reads corresponding .singlepulse/.inf files')
    source.add_argument('--archive', type=Path, help='Existing singlepulse/events.json.gz')
    parser.add_argument('--input', help='Original .fil/.fits for local frequency-time diagnostics')
    parser.add_argument('--raw-source', help=argparse.SUPPRESS)
    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--pool-size', type=int, default=8)
    parser.add_argument('--plot-limits', type=int, nargs=3, metavar=('PRIORITY', 'REVIEW', 'RFI'))
    parser.add_argument('--screen-model', type=Path, help='ONNX model for joint S/N, AI and spectral selection')
    parser.add_argument('--candidate-id', nargs='+', help='Render these IDs from an archive')
    parser.add_argument('--search', action='store_true', help='Run the PRESTO search on the DAT manifest before analysis')
    parser.add_argument('--search-dir', type=Path, help='Directory for the PRESTO summary PS (default: --outdir)')
    parser.add_argument('--timing-file', type=Path, help='Write stage timings for the pipeline worker')
    args = parser.parse_args()
    if args.pool_size < 1 or any(n < 0 for n in (args.plot_limits or ())):
        parser.error('Pool size must be positive and plot limits nonnegative')
    if (args.candidate_id and not args.archive) or ((args.search or args.screen_model) and not args.manifest):
        parser.error('--candidate-id requires --archive; --search and --screen-model require --manifest')
    if args.archive:
        with gzip.open(args.archive, 'rt') as stream:
            archive = json.load(stream)
        if args.input or args.raw_source:
            # A relocated observation must have the same raw sampling and frequency grid.
            context = archive['context']
            raw_path = args.raw_source if args.raw_source and Path(args.raw_source).is_file() else args.input or context.get('source')
            with RawObservation(raw_path) as raw:
                if 'raw_offset' not in context or raw.n != context['raw_n'] or raw.dt != context['raw_dt'] or not np.isclose(raw.epoch, context['raw_epoch'], rtol=0, atol=1e-10) or not np.allclose([raw.freq.min(), raw.freq.max()], [context['fmin'], context['fmax']], rtol=0, atol=1e-5):
                    parser.error('Input must match the archived raw observation; use --manifest for a new association')
            if args.input:
                context['source'] = str(Path(args.input).resolve())
                context.pop('raw_source', None)
            if args.raw_source:
                context['raw_source'] = str(Path(args.raw_source).resolve())
            context['raw_error'] = None
            for row in archive['candidates']:
                row['source_file'] = context['source']
        if args.outdir.resolve() != args.archive.resolve().parent:
            for row in archive['candidates']:
                row['plot'] = ''
                name = row.get('ai_image', '')
                if re.fullmatch(r'ai/SP\d+\.png', name) and (args.archive.parent/name).is_file():
                    (args.outdir/'ai').mkdir(parents=True, exist_ok=True)
                    shutil.copy2(args.archive.parent/name, args.outdir/name)
                else:
                    row['ai_image'] = ''
        limits = args.plot_limits or ((0, 0, 0) if 'screening' in archive else DEFAULT_LIMITS)
        process_plots(archive, args.outdir, args.pool_size, limits, args.candidate_id)
    else:
        paths = [Path(line.strip()).resolve() for line in args.manifest.read_text().splitlines() if line.strip()]
        started = time.monotonic()
        timings = {}
        if args.search:
            from presto_singlepulse_list import run_presto_singlepulse_list
            args.outdir.mkdir(parents=True, exist_ok=True)
            run_presto_singlepulse_list(paths, args.search_dir or args.outdir,
                                       Path(args.input).stem if args.input else 'observation', 6., args.pool_size)
            timings['singlepulse_search_sec'] = time.monotonic() - started
        diagnostics_started = time.monotonic()
        run_analysis(paths, args.outdir, args.input, args.pool_size, args.plot_limits, args.manifest.parent,
                     screen_model=args.screen_model, raw_source=args.raw_source)
        timings['singlepulse_diagnostics_sec'] = time.monotonic() - diagnostics_started
        finished = time.monotonic()
        timings.update(singlepulse_sec=finished-started, started=started, finished=finished)
        if args.timing_file:
            args.timing_file.write_text(json.dumps(timings), encoding='utf-8')


if __name__ == '__main__':
    main()
