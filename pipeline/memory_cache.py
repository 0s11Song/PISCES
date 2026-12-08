"""Shared native/RFI or original-format tmpfs cache admission and ownership."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import argparse
import time
import signal
import struct
import threading
import stat
from contextlib import contextmanager

GIB = 1024 ** 3
COPY_BYTES = 16 * 1024 ** 2
RESERVATION_PATH = Path(os.environ.get('PISCES_MEM_REGISTRY',
                                     f'/tmp/pisces_mem_reservations_{os.getuid()}.json'))
ACTIVE_LEASES = {}


def add_memory_options(parser):
    parser.add_argument('--mem', action='store_true', help='Cache original-width samples and RFI parameters during dedispersion for native folding')
    parser.add_argument('--mem-reserve-gib', type=float, default=64., help='Host memory to keep available when admitting the input cache (GiB)')
    parser.add_argument('--cache-dir', type=str, default='/mnt/tmpfs', help='Tmpfs directory for --mem input caching')
    parser.add_argument('--cache-stokes', action='store_true', default=False, help=argparse.SUPPRESS)
    parser.add_argument('--no-cache-stokes', dest='cache_stokes', action='store_false', help=argparse.SUPPRESS)


def available_memory():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('Cannot read MemAvailable for --mem admission')


def process_start(pid):
    try:
        # comm may contain spaces or parentheses; fields after its final ')' start at state.
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except FileNotFoundError:
        return None


def pending_bytes(records, device=None):
    pending = 0
    for record in records.values():
        if device is not None and record['device'] != device:
            continue
        path = Path(record['path'])
        try:
            allocated = path.stat().st_blocks * 512
        except FileNotFoundError:
            allocated = 0
        pending += max(0, record['bytes'] - allocated)
    return pending


def cache_process_options(command):
    """Pass the cache lease to every child that will consume its private file."""
    fds = tuple({ACTIVE_LEASES[str(arg)] for arg in command if str(arg) in ACTIVE_LEASES})
    return {'pass_fds': fds} if fds else {}


@contextmanager
def raw_cache_source(source, cached):
    """Spawned single-pulse workers hold a separate lease while using a raw copy."""
    if not cached:
        yield source
        return
    path = Path(cached)
    if not path.parent.name.startswith('pisces_mem_'):
        yield cached if path.is_file() else source
        return
    fd = None
    try:
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except (FileNotFoundError, BlockingIOError):
        if fd is not None:
            os.close(fd)
        yield source
        return
    try:
        yield cached if path.is_file() else source
    finally:
        os.close(fd)


def reap_cache(token, record):
    """Remove only an identified, unlocked directory created by this owner protocol."""
    if record.get('lease_version') != 1:
        return False
    work = Path(record['path']).parent
    if not work.is_absolute() or work.name != token or not token.startswith('pisces_mem_'):
        return False
    try:
        fd = os.open(work, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    try:
        identity = os.fstat(fd)
        if (identity.st_dev, identity.st_ino) != (record['device'], record['work_inode']):
            return False
        if identity.st_uid != os.getuid() or stat.S_IMODE(identity.st_mode) != 0o700:
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # A surviving reader/writer inherited the owner's shared lease.
            return False
        current = work.lstat()
        if not stat.S_ISDIR(current.st_mode) or current.st_ino != identity.st_ino or current.st_dev != identity.st_dev:
            return False
        shutil.rmtree(work)
        return True
    finally:
        os.close(fd)


def reap_dead_caches(records):
    for token, record in list(records.items()):
        if record.get('lease_version') != 1:
            # Older versions have no lifetime lock. Drop their stale pending
            # reservation, as before, but never delete their actual files.
            if process_start(record['pid']) != record['start']:
                records.pop(token)
        elif reap_cache(token, record):
            # No holder in ANY PID namespace: let the filesystem lease decide
            # whether a fully registered cache is abandoned.
            records.pop(token)
            print(f"[PIPELINE] Reclaimed abandoned --mem cache: {Path(record['path']).parent}", flush=True)
    return records


class RawMemoryCache:
    """Own only this process's reservation and tmpfs files."""

    def __init__(self, source, directory, reserve_gib=64):
        self.source = Path(source).resolve()
        self.directory = Path(directory).resolve()
        self.reserve_gib = reserve_gib
        self.work = None
        self.path = None
        self.token = None
        self.metadata = None
        self.previous_sigterm = None
        self.owner_pid = None
        self.original = None
        self.budget_bytes = 0
        self.native = False
        self.lease = None
        self.work_record = None
        self.metadata_path = None

    def interrupted(self, signum, frame):
        if os.getpid() != self.owner_pid:
            # Forked pool workers must retain normal termination semantics:
            # their work loop can otherwise swallow InterruptedError.
            signal.signal(signum, self.previous_sigterm)
            os.kill(os.getpid(), signum)
            return
        raise InterruptedError('--mem task interrupted by SIGTERM')

    def registry(self):
        descriptor = os.open(RESERVATION_PATH, os.O_RDWR | os.O_CREAT, 0o600)
        return os.fdopen(descriptor, 'r+')

    def reserve(self, original, budget_bytes, filename):
        if not math.isfinite(self.reserve_gib) or self.reserve_gib < 0:
            raise ValueError('--mem-reserve-gib must be finite and non-negative')
        if not self.directory.is_dir():
            raise ValueError('--mem requires an existing tmpfs --cache-dir: ' + str(self.directory))
        filesystem = subprocess.check_output(['stat', '-f', '-c', '%T', str(self.directory)], text=True).strip()
        if filesystem != 'tmpfs':
            raise ValueError('--mem requires tmpfs --cache-dir; found ' + filesystem)
        if not self.source.is_file():
            raise ValueError('--mem input must be a regular file')
        if threading.current_thread() is threading.main_thread():
            self.owner_pid = os.getpid()
            self.previous_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, self.interrupted)
        try:
            with self.registry() as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                lock.seek(0)
                records = json.loads(lock.read() or '{}')
                records = reap_dead_caches(records)
                # Save reclamations even when this run cannot be admitted.
                self.write_registry(lock, records)
                pending = pending_bytes(records)
                device = self.directory.stat().st_dev
                pending_filesystem = pending_bytes(records, device)
                available = available_memory()
                free = shutil.disk_usage(self.directory).free
                needed = budget_bytes + pending
                if available < needed + self.reserve_gib * GIB or free < budget_bytes + pending_filesystem:
                    raise MemoryError(f'--mem cannot stage {budget_bytes/GIB:.2f} GiB: '
                                      f'MemAvailable={available/GIB:.2f} GiB, tmpfs free={free/GIB:.2f} GiB, '
                                      f'pending={pending/GIB:.2f} GiB, reserve={self.reserve_gib:.2f} GiB')
                self.work = Path(tempfile.mkdtemp(prefix='pisces_mem_', dir=self.directory))
                self.path = self.work / filename
                self.token = self.work.name
                self.lease = os.open(self.work, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                fcntl.flock(self.lease, fcntl.LOCK_SH)
                ACTIVE_LEASES[str(self.path)] = self.lease
                self.work_record = dict(pid=os.getpid(), start=process_start(os.getpid()),
                                        bytes=budget_bytes, path=str(self.path), device=device,
                                        work_inode=os.fstat(self.lease).st_ino, lease_version=1)
                records[self.token] = self.work_record
                self.write_registry(lock, records)
            self.original = original
            self.budget_bytes = budget_bytes
        except BaseException:
            self.close()
            raise

    @staticmethod
    def write_registry(lock, records):
        lock.seek(0)
        json.dump(records, lock)
        lock.truncate()
        lock.flush()

    def stage(self):
        original = self.source.stat()
        try:
            self.reserve(original, original.st_size, self.source.name)
            digest = hashlib.sha256()
            copied = 0
            next_check = time.monotonic() + 1
            with self.source.open('rb') as source, self.path.open('xb') as destination:
                while chunk := source.read(COPY_BYTES):
                    destination.write(chunk)
                    digest.update(chunk)
                    copied += len(chunk)
                    if time.monotonic() >= next_check:
                        if available_memory() < self.reserve_gib * GIB + original.st_size - copied:
                            raise MemoryError('--mem host memory dropped below the remaining copy budget and reserve')
                        next_check = time.monotonic() + 1
            after = self.source.stat()
            if source_identity(after) != source_identity(original) or copied != original.st_size or self.path.stat().st_size != copied:
                raise RuntimeError('Original input changed or memory staging was incomplete')
            shutil.copystat(self.source, self.path)
            self.metadata = dict(source=str(self.source), cached=str(self.path), bytes=copied,
                                 sha256=digest.hexdigest(), format='original-bytes', reserve_gib=self.reserve_gib)
            return str(self.path)
        except BaseException:
            self.close()
            raise

    def stage_native(self, plan, original):
        """Reserve before any child writes. The native writer creates the file."""
        try:
            self.reserve(original, plan['budget_bytes'], 'native_rfi.bin')
            if source_identity(self.source.stat()) != source_identity(original):
                raise RuntimeError('Original input changed while planning memory cache')
            self.native = True
            self.metadata = dict(source=str(self.source), cached=str(self.path),
                                 format='native-rfi-v1', state='WRITING',
                                 reserve_gib=self.reserve_gib, **plan)
            return str(self.path)
        except BaseException:
            self.close()
            raise

    def complete_native(self):
        if source_identity(self.source.stat()) != source_identity(self.original):
            raise RuntimeError('Original input changed during native cache creation')
        with self.path.open('rb') as stream:
            header = stream.read(16)
        if len(header) != 16 or struct.unpack('=8sII', header) != (b'PISCRFI1', 1, 1):
            raise RuntimeError('Native memory cache was not committed by dedispersion')
        size = self.path.stat().st_size
        if size != self.metadata['cache_bytes'] or size > self.budget_bytes:
            raise RuntimeError('Native memory cache size differs from reserved layout')
        self.metadata.update(state='READY', bytes=size)
        return str(self.path)

    def close(self):
        try:
            if self.token is not None or self.work is not None:
                with self.registry() as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    lock.seek(0)
                    records = json.loads(lock.read() or '{}')
                    if self.lease is not None:
                        ACTIVE_LEASES.pop(str(self.path), None)
                        os.close(self.lease)
                        self.lease = None
                    record = self.work_record
                    if record is not None and reap_cache(self.token, record):
                        records.pop(self.token)
                    elif record is not None:
                        records[self.token] = record
                    elif record is None and self.work is not None:
                        # Reservation failed before publishing; no child
                        # could have received this path yet.
                        shutil.rmtree(self.work)
                    self.work = None
                    self.write_registry(lock, records)
                self.token = None
            if self.metadata_path and self.metadata.get('state') == 'WRITING':
                self.metadata['state'] = 'ABORTED'
                self.metadata_path.write_text(json.dumps(self.metadata, indent=2) + '\n')
        finally:
            if self.previous_sigterm is not None:
                if signal.getsignal(signal.SIGTERM) == self.interrupted:
                    signal.signal(signal.SIGTERM, self.previous_sigterm)
                self.previous_sigterm = None


def source_identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def native_cache_plan(source, args, read_filterbank_metadata):
    """Budget the C++ cache layout, without reading DATA or calibration columns."""
    source = Path(source)
    with source.open('rb') as stream:
        fits_input = stream.read(8) == b'SIMPLE  '
    nsblk = 0
    if fits_input or source.suffix.lower() in ('.fits', '.fit', '.sf'):
        from astropy.io import fits
        with fits.open(source, memmap=True) as hdus:
            header = hdus['SUBINT'].header
            nchan, nbits, npol = (int(header[key]) for key in ('NCHAN', 'NBITS', 'NPOL'))
            nsblk = int(header['NSBLK'])
            nsamples = int(header['NAXIS2']) * nsblk
            pol_type = ''.join(str(header.get('POL_TYPE', 'INTEN' if npol == 1 else '')).split()).upper()
        stored_planes = min(npol, 2) if pol_type in ('AABB', 'AABBCRCI') else 1
        if nchan * stored_planes * nbits % 8:
            stored_planes = npol
    else:
        header = read_filterbank_metadata(source)
        nchan, nbits, npol = (int(header[key]) for key in ('nchans', 'nbits', 'nifs'))
        nsamples = int(header['pisces_nsamples'] if 'pisces_nsamples' in header else header['nsamples'])
        if npol != 1:
            raise ValueError('Native FILTERBANK cache requires one intensity plane')
        stored_planes = 1
    if nchan <= 0 or nbits not in (1, 2, 4, 8, 16, 32) or nsamples <= 0 or npol <= 0 or nchan * npol * nbits % 8:
        raise ValueError('Invalid native cache dimensions')
    first, last = map(float, args.time_window.split(':'))
    start = math.floor(nsamples * first)
    stop = min(nsamples, math.ceil(nsamples * last))
    samples = stop - start
    if args.num_gulps:
        samples = min(samples, args.gulp * args.num_gulps)
    if samples <= 0 or args.gulp <= 0:
        raise ValueError('No samples available for native cache')
    gulps = (samples + args.gulp - 1) // args.gulp
    subints = (start + samples - 1) // nsblk - start // nsblk + 1 if nsblk else 0
    preprocess = bool(args.iqrm or args.zerodm or args.zap)
    data_bytes = samples * (nchan * stored_planes * nbits // 8)
    calibration_bytes = subints * nchan * (1 + 2 * stored_planes) * 4

    # Keep the binary layout in include/native_rfi_cache.h: the native writer
    # also enforces this reservation bound before allocating the cache.
    offset = 4096
    for length in (data_bytes, calibration_bytes, nchan,
                   gulps * nchan if preprocess else 0,
                   gulps * 4 if preprocess else 0,
                   samples * 4 if args.zerodm else 0):
        offset = ((offset + 63) // 64) * 64 + length
    size = ((offset + 63) // 64) * 64
    page_size = os.sysconf('SC_PAGE_SIZE')
    reservation = ((size + page_size - 1) // page_size) * page_size
    return dict(cache_bytes=size, budget_bytes=reservation, start_sample=start,
                samples=samples, nchans=nchan, nbits=nbits, original_planes=npol,
                stored_planes=stored_planes, data_bytes=data_bytes,
                calibration_bytes=calibration_bytes, nsblk=nsblk, gulp=args.gulp,
                rfi=preprocess, zerodm=bool(args.zerodm))


def prepare_memory_cache(args, source, dedisp_cmd, outdir, timing_report, read_filterbank_metadata):
    """One owner for all pipeline entrypoints and both cache modes."""
    args.mem_input = None
    args.mem_cache = None
    args.mem_original_zap = ""
    args.mem_native_fold = False
    if not getattr(args, 'mem', False):
        return None

    start = time.monotonic()
    original_command = list(dedisp_cmd)
    cache = RawMemoryCache(source, args.cache_dir, args.mem_reserve_gib)
    try:
        # Existing DATs cannot supply per-gulp RFI history. External archive
        # folders and SP diagnostics require a standard FITS/FIL input.
        reason = None
        if args.skip_dedisp:
            reason = '--skip-dedisp'
        elif getattr(args, 'fold_dspsr', False):
            reason = 'DSPSR folding'
        elif not args.fold or getattr(args, 'sp_only', False):
            reason = 'no native raw folding'
        elif args.num_gulps and not (args.iqrm or args.zerodm or args.zap):
            reason = 'limited non-RFI prefix with raw dispersion lookahead'
        if reason:
            args.mem_input = cache.stage()
            dedisp_cmd[1] = args.mem_input
            print(f"[PIPELINE] Shared original input in tmpfs ({reason}): {args.mem_input}; "
                  f"{cache.metadata['bytes']} bytes, original format unchanged", flush=True)
        else:
            # Retain these semantics even if native cache admission fails.
            args.mem_native_fold = True
            original = cache.source.stat()
            plan = native_cache_plan(cache.source, args, read_filterbank_metadata)
            path = cache.stage_native(plan, original)
            # prepare_search_outputs later merges the generated persistent IQRM
            # list into args.zap. Replay requires the manual mask as it was
            # actually supplied to dedispersion, not that final list.
            if '--zap' in dedisp_cmd:
                position = dedisp_cmd.index('--zap') + 1
                manual_zap = cache.work / 'manual_zap.chans'
                shutil.copyfile(dedisp_cmd[position], manual_zap)
                cache.metadata['manual_zap_source'] = str(Path(dedisp_cmd[position]).resolve())
                args.mem_original_zap = str(manual_zap)
                dedisp_cmd[position] = args.mem_original_zap
            dedisp_cmd.extend(['--mem-cache-out', path,
                               '--mem-cache-max-bytes', str(cache.budget_bytes),
                               '--mem-cache-reserve-bytes', str(math.ceil(cache.reserve_gib * GIB))])
            print(f"[PIPELINE] Reserved native/RFI cache: {path}; "
                  f"{plan['samples']} samples, {plan['nbits']}-bit, "
                  f"{plan['stored_planes']}/{plan['original_planes']} planes, "
                  f"{plan['budget_bytes']} bytes; populated during dedispersion", flush=True)
        timing_report['memory_staging_sec'] = time.monotonic() - start
        cache.metadata_path = Path(outdir, 'memory_cache.json')
        cache.metadata_path.write_text(json.dumps(cache.metadata, indent=2) + '\n')
        return cache
    except MemoryError as exc:
        cache.close()
        # No dedispersion child has started. Keep the unchanged disk command.
        args.mem_input = args.mem_cache = None
        args.mem_original_zap = ""
        dedisp_cmd[:] = original_command
        timing_report['memory_staging_sec'] = time.monotonic() - start
        metadata = dict(source=str(cache.source), cached=None, bytes=0, format='original-disk',
                        state='FALLBACK', reason=str(exc), reserve_gib=args.mem_reserve_gib)
        if args.mem_native_fold and '--zap' in dedisp_cmd:
            # The fallback fold must redetect RFI using the same original
            # manual mask, even if dedisp overwrites that file with its
            # derived persistent zap. Preserve a disk-side snapshot.
            position = dedisp_cmd.index('--zap') + 1
            original_zap = Path(dedisp_cmd[position]).resolve()
            with original_zap.open('rb') as source, tempfile.NamedTemporaryFile(
                    dir=outdir, prefix='.pisces_manual_zap_', suffix='.chans', delete=False) as snapshot:
                shutil.copyfileobj(source, snapshot)
                args.mem_original_zap = snapshot.name
            dedisp_cmd[position] = args.mem_original_zap
            metadata.update(manual_zap_source=str(original_zap), manual_zap_snapshot=args.mem_original_zap)
        Path(outdir, 'memory_cache.json').write_text(json.dumps(metadata, indent=2) + '\n')
        print(f"[PIPELINE] Memory cache unavailable, using original input on disk: {exc}", flush=True)
        return None
    except BaseException:
        cache.close()
        raise


def publish_memory_cache(cache, args, outdir):
    if cache is not None and cache.native:
        args.mem_cache = cache.complete_native()
        Path(outdir, 'memory_cache.json').write_text(json.dumps(cache.metadata, indent=2) + '\n')
        print(f"[PIPELINE] Native/RFI cache ready: {args.mem_cache}; "
              f"{cache.metadata['bytes']} bytes", flush=True)


def release_native_cache(cache):
    if cache is not None and cache.native:
        cache.close()
