"""Share one observation's DAT files between independent GPU subprocesses."""

import argparse
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from memory_cache import cache_process_options


def parse_devices(value):
    devices = [part.strip() for part in value.split(',')]
    if len(devices) < 2 or any(not part for part in devices) or len(set(devices)) != len(devices):
        raise argparse.ArgumentTypeError('--devices requires at least two distinct physical GPU identifiers')
    return devices


def cpu_shares(total, count):
    if total < count:
        raise ValueError('CPU worker budget must cover every active GPU')
    return [total // count + (index < total % count) for index in range(count)]


def run_parallel(jobs):
    """Run (command, physical GPU, log path) jobs, stopping peers on failure."""
    processes = []
    logs = []
    complete = False
    started = time.monotonic()
    try:
        for command, gpu, path in jobs:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            log = path.open('w')
            logs.append(log)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                              env=env, start_new_session=True, **cache_process_options(command)))
            print(f'[MULTIGPU] GPU{gpu}: {" ".join(command)}; log={path}', flush=True)
        while any(process.poll() is None for process in processes):
            for index, process in enumerate(processes):
                if process.poll() not in (None, 0):
                    raise RuntimeError(f'GPU{jobs[index][1]} subprocess failed ({process.returncode}); see {jobs[index][2]}')
            time.sleep(.1)
        for index, process in enumerate(processes):
            if process.returncode:
                raise RuntimeError(f'GPU{jobs[index][1]} subprocess failed ({process.returncode}); see {jobs[index][2]}')
        complete = True
    finally:
        import psutil
        if not complete:
            tree = []
            for process in processes:
                try:
                    parent = psutil.Process(process.pid)
                    tree.extend(parent.children(recursive=True) + [parent])
                except psutil.NoSuchProcess:
                    pass
                # The group also catches native children orphaned by a failed wrapper.
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            for child in reversed(tree):
                try:
                    child.terminate()
                except psutil.NoSuchProcess:
                    pass
            _, alive = psutil.wait_procs(tree, timeout=5)
            for process in processes:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            for child in alive:
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            for process in processes:
                process.wait()
        for log in logs:
            log.close()
    return time.monotonic() - started


def run_coherent_shards(inf_files, devices, **options):
    """Return raw candidates in the original full-manifest order; never sift shards."""
    from sifter import Candidate

    directory = Path(options['outdir'])
    metadata = options.pop('inf_metadata', None)
    jobs, results = [], []
    for index, gpu in enumerate(devices[:len(inf_files)]):
        files = list(inf_files[index::len(devices)])
        shard = directory / f'gpu{index}'
        shard.mkdir(parents=True)
        kwargs = dict(options, device_id=0, outdir=str(shard))
        if metadata is not None:
            kwargs['inf_metadata'] = {str(Path(path)): metadata[Path(path)] for path in files}
        config = shard / 'request.json'
        result = shard / 'raw_candidates.json'
        config.write_text(json.dumps(dict(inf_files=files, options=kwargs)))
        jobs.append(([sys.executable, str(Path(__file__).resolve()), '--coherent', str(config), str(result)],
                     gpu, shard / 'worker.log'))
        results.append(result)
    run_parallel(jobs)
    records = [record for path in results for record in json.loads(path.read_text())]
    order = {str(Path(path).with_suffix('.dat').resolve()): index for index, path in enumerate(inf_files)}
    records.sort(key=lambda record: (order[record['source_dat']], record['accel'], record['source_cand_id']))
    candidates = []
    for record in records:
        candidate = Candidate(record['dm'], record['period'], record['freq'], record['sigma'])
        candidate.__dict__.update(record)
        candidates.append(candidate)
    return candidates


def run_accel_shards(command, dat_files, devices, directory, cpu_budget):
    directory = Path(directory) / 'gpu_accel'
    directory.mkdir(parents=True)
    count = min(len(devices), len(dat_files))
    shares = cpu_shares(cpu_budget, count)
    jobs = []
    for index, gpu in enumerate(devices[:count]):
        manifest = directory / f'gpu{index}.dat.list'
        manifest.write_text(''.join(str(path) + '\n' for path in dat_files[index::count]))
        shard_command = list(command)
        shard_command[shard_command.index('-list')+1] = str(manifest)
        shard_command[shard_command.index('-ncpus')+1] = str(shares[index])
        jobs.append((shard_command, gpu, directory / f'gpu{index}.log'))
    return run_parallel(jobs)


def split_fold_candidates(candidates, count, args):
    groups = [[] for _ in range(count)]
    loads = [0] * count
    weighted = []
    for index, candidate in enumerate(candidates):
        period = candidate.fold_period
        defaults = (32, 32, 64) if period < .03 else ((64, 64, 32) if period < .4 else (128, 512, 16))
        nsub, nbin, npart = [getattr(args, name, None) or default
                             for name, default in zip(('nsub', 'nbin', 'npart'), defaults)]
        weighted.append((nsub * nbin * npart, index))
    for weight, index in sorted(weighted, key=lambda item: (-item[0], item[1])):
        shard = min(range(count), key=lambda part: loads[part])
        groups[shard].append(index)
        loads[shard] += weight
    return [sorted(group) for group in groups]


def merge_fold_shards(directory, shards, total_candidates):
    """Flatten products for the existing final scorer and restore global indices."""
    directory = Path(directory).resolve()
    combined = None
    entries = []
    invariant = ('invDM', 'rfi_preprocessing', 'zerodm_mode', 'iqrm_sigma', 'iqrm_radius', 'iqrm_edge',
                 'rfi_gulp', 'refdm', 'sample_time_s', 'lowest_channel_mhz', 'highest_channel_mhz',
                 'channel_width_mhz', 'candidate_frame', 'fold_frame', 'bary', 'tepoch', 'bepoch',
                 'deferred_plots', 'screening_stats', 'pfd_dm_reference')
    for shard, indices in shards:
        shard = Path(shard).resolve()
        manifest = json.loads((shard / 'folding_manifest.json').read_text())
        if combined is None:
            combined = dict(manifest, candidates=[])
        elif any(manifest.get(key) != combined.get(key) for key in invariant):
            raise ValueError('GPU fold observation metadata disagree')
        local = manifest['candidates']
        if sorted(row['candidate_index'] for row in local) != list(range(len(indices))):
            raise ValueError('GPU fold candidate coverage is incomplete or duplicated')
        mapping = {}
        products = [path for path in shard.iterdir() if path.is_file() and path.name != 'folding_manifest.json']
        for path in products:
            target = directory / (shard.name + '_' + path.name)
            if target.exists():
                raise FileExistsError(target)
            mapping[str(path)] = str(target)

        def relocate(value):
            if isinstance(value, dict):
                return {key: relocate(item) for key, item in value.items()}
            if isinstance(value, list):
                return [relocate(item) for item in value]
            if isinstance(value, str):
                absolute = str((shard / value).resolve())
                if absolute in mapping:
                    return mapping[absolute]
                # Deferred PNGs/PS do not exist until the final scorer renders them.
                path = Path(value)
                if path.is_absolute() and path.parent == shard:
                    return str(directory / (shard.name + '_' + path.name))
                return value
            return value

        for row in local:
            global_index = indices[row['candidate_index']]
            row = relocate(row)
            row.update(candidate_index=global_index, candidate_id=global_index+1)
            entries.append(row)
        for path in products:
            path.rename(mapping[str(path)])
    if sorted(row['candidate_index'] for row in entries) != list(range(total_candidates)):
        raise ValueError('Combined GPU fold candidate coverage is incomplete or duplicated')
    entries.sort(key=lambda row: row['candidate_index'])
    layouts = {(row['nsub'], row['nbin'], row['npart']) for row in entries}
    combined.update(candidates=entries, layout_groups=len(layouts),
                    npart=entries[0]['npart'] if len(layouts) == 1 else 0)
    (directory / 'folding_manifest.json').write_text(json.dumps(combined, indent=2)+'\n')


def run_fold_shards(args, candidates, input_path, directory, base, fold_command, save_candidates):
    directory = Path(directory)
    devices = args.devices[:len(candidates)]
    groups = split_fold_candidates(candidates, len(devices), args)
    shares = cpu_shares(args.pool_size, len(devices))
    jobs, shards = [], []
    for index, (gpu, indices) in enumerate(zip(devices, groups)):
        shard = directory / f'gpu_fold{index}'
        shard.mkdir()
        selected = shard / 'selected_candidates.txt'
        save_candidates([candidates[i] for i in indices], selected)
        options = copy.copy(args)
        options.device, options.pool_size = 0, shares[index]
        command = fold_command(options, input_path, selected, str(shard), plot=True, basename=base)
        jobs.append((command, gpu, directory / f'gpu_fold{index}.log'))
        shards.append((shard, indices))
    elapsed = run_parallel(jobs)
    merge_fold_shards(directory, shards, len(candidates))
    return elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--coherent', nargs=2, metavar=('REQUEST', 'RESULT'), required=True)
    args = parser.parse_args()
    request, result = map(Path, args.coherent)
    job = json.loads(request.read_text())
    options = job['options']
    if options.get('inf_metadata') is not None:
        options['inf_metadata'] = {Path(path): meta for path, meta in options['inf_metadata'].items()}
    from coherent_search import run_gpu_coherent_search
    records = run_gpu_coherent_search(job['inf_files'], **options)
    result.write_text(json.dumps([candidate.__dict__ for candidate in records]))


if __name__ == '__main__':
    main()
