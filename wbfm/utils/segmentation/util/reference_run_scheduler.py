"""Resource planning and isolated first passes for segmented reference recordings."""
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, suppress
from numbers import Integral
from pathlib import Path


def validate_parallel_runs(value):
    if value is None or value == 'auto':
        return
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"segment_parallel_runs must be null, 'auto', or a positive integer, got {value!r}")


def first_pass_plan(count, length, shape, params, requested, budget, memory):
    """Budget for the largest uncached run. Float16 slab fields coexist with projections, IPC copies and scratch."""
    validate_parallel_runs(requested)
    if isinstance(requested, Integral):
        parallel = min(count, budget, requested)
        workers = min(12 if parallel == 1 else 4, budget // parallel)
    else:
        # With a small allocation, share it between two independent runs if possible.
        workers = max(1, min(4, budget // min(count, 2)))
    z, y, x = shape
    slabs = max(1, params.get('flow_slabs', 6) or 0) if params.get('motion_model') == 'flow' else 1
    field = length * slabs * 2 * y * x * 2
    # Runtime/model, fields and their temporary copies, and float32 volumes in each reference-chunk worker.
    volume_bytes = z * y * x * 4
    fixed = 4 * 1024**3 + 4 * field + 12 * volume_bytes
    per_worker = 16 * volume_bytes
    available = int(0.85 * memory)
    automatic = not isinstance(requested, Integral)
    if automatic:
        workers = max(1, min(workers, (available - fixed) // per_worker))
    estimate = fixed + workers * per_worker
    if automatic:
        if estimate > available:
            logging.warning(f"One first-pass worker exceeds the memory budget "
                            f"({estimate / 1024**3:.1f} vs {available / 1024**3:.1f} GiB); running one run at a time")
        parallel = max(1, min(count, budget // workers, available // estimate))
    return parallel, workers, estimate


def compute_run(job, logger):
    from wbfm.utils.segmentation.util.utils_reference_segmentation import run_reference_segmentation
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import write_run_provenance

    folder = Path(job['folder'])
    prov = job['provenance']
    # Run signatures store a single path or the ordered [red, green] pair, both JSON-native.
    video = prov['video']
    if isinstance(video, list):
        from wbfm.utils.external.utils_zarr import SummedZarrVideos
        video = SummedZarrVideos(*video)
    run_reference_segmentation(video, prov['start'], prov['end'], folder, n_total=job['n_total'],
                               n_workers=job['workers'], masks_out_fname=False,
                               tracks_out_fname=str(folder / 'tracks.h5'), logger=logger, **job['params'])
    write_run_provenance(folder, prov)


def _json_argument(value):
    # Programmatic callers also supply NumPy scalar settings and pathlib model paths.
    import numpy as np
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    raise TypeError(f"Unsupported first-pass setting {value!r}")


def _thread_environment(workers):
    limits = {}
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'TF_NUM_INTRAOP_THREADS'):
        current = os.environ.get(key, '').split(',')[0]
        limits[key] = str(min(int(current), workers) if current.isdigit() and int(current) > 0 else workers)
    return dict(limits, TF_NUM_INTEROP_THREADS='1')


@contextmanager
def limit_native_threads(workers):
    """Limit loaded native libraries and pass the same budget to newly spawned workers."""
    from threadpoolctl import threadpool_info, threadpool_limits

    env = _thread_environment(workers)
    old = {key: os.environ.get(key) for key in env}
    pools = {p['prefix']: min(p['num_threads'], workers) for p in threadpool_info()}
    os.environ.update(env)
    try:
        with threadpool_limits(limits=pools):
            yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _kill_run_group(proc):
    if os.name == 'posix':
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
    else:
        # Windows retains the creating parent's pid on orphaned processes.
        import psutil
        children = {}
        for child in psutil.process_iter(['ppid']):
            children.setdefault(child.info['ppid'], []).append(child)
        proc.kill()
        pending = children.get(proc.pid, [])
        while pending:
            child = pending.pop()
            with suppress(psutil.NoSuchProcess):
                child.kill()
            pending.extend(children.pop(child.pid, []))


class _ActiveRuns:
    """Serialize starting a session with shutdown, including jobs already dequeued by the executor."""

    def __init__(self):
        self.lock = threading.Lock()
        self.processes = set()
        self.stopping = False

    @contextmanager
    def open(self, *args, **kwargs):
        with self.lock:
            if self.stopping:
                raise RuntimeError("Reference run controller is stopping")
            proc = subprocess.Popen(*args, **kwargs)
            self.processes.add(proc)
        try:
            with proc:
                yield proc
        finally:
            with self.lock:
                self.processes.discard(proc)

    def stop(self):
        with self.lock:
            self.stopping = True
            active = list(self.processes)
        for proc in active:
            _kill_run_group(proc)
        for proc in active:
            proc.wait()


@contextmanager
def _controller_signals():
    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _threaded_controller(jobs, parallel, workers, logger):
    # Snakemake runs rule bodies in a thread. Give the scheduler a main thread for its signal handlers.
    # This process shares the foreground process group so it also receives terminal interrupts.
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(os.path.abspath(path) for path in sys.path))
    cmd = [sys.executable, '-u', '-m', __spec__.name, '--controller']
    payload = json.dumps([jobs, parallel, workers], default=_json_argument)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors='replace', env=env) as proc:
        try:
            proc.stdin.write(payload + '\n')
            proc.stdin.flush()
            for line in proc.stdout:
                logger.info(line.rstrip())
            if proc.wait():
                raise RuntimeError(f"Reference run controller exited with status {proc.returncode}")
        finally:
            # EOF also tells the controller to shut down if this interpreter exits.
            proc.stdin.close()


def _isolated_run(job, logger, active):
    # A fresh interpreter per run keeps TensorFlow out of forked processes and releases its model between runs.
    env = dict(os.environ, **_thread_environment(job['workers']))
    env['PYTHONPATH'] = os.pathsep.join(os.path.abspath(path) for path in sys.path)
    if sys.platform == 'linux':
        env['WBFM_RUN_CONTROLLER_PID'] = str(os.getpid())
    payload = json.dumps(job, default=_json_argument)
    with active.open([sys.executable, '-u', '-m', __spec__.name], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, errors='replace', env=env,
                     start_new_session=os.name == 'posix') as proc:
        def drain_log():
            for line in proc.stdout:
                line = line.rstrip()
                if line:
                    logger.info(f"{job['name']}: {line}")

        with ThreadPoolExecutor(1) as reader:
            log = reader.submit(drain_log)
            try:
                with proc.stdin:
                    proc.stdin.write(payload)
                if proc.wait():
                    raise RuntimeError(f"{job['name']} exited with status {proc.returncode}; see the preceding run log")
            except BaseException:
                # A dead run's pool can still hold stdout open. Stop it before joining the log reader.
                _kill_run_group(proc)
                raise
            log.result()


def _stop_with_controller(controller_pid):
    """Terminate this Linux session leader and its workers if its spawning controller dies."""
    import ctypes

    def kill_group(signum, frame):
        os.killpg(os.getpid(), signal.SIGKILL)

    signal.signal(signal.SIGTERM, kill_group)
    pr_set_pdeathsig = 1
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(pr_set_pdeathsig, signal.SIGTERM, 0, 0, 0) != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    # The controller may already have died before prctl installed the signal.
    if os.getppid() != controller_pid:
        kill_group(None, None)


def compute_first_passes(jobs, parallel, workers, logger):
    if not jobs:
        return
    if parallel > 1 and threading.current_thread() is not threading.main_thread():
        return _threaded_controller(jobs, parallel, workers, logger)
    logger.info(f"computing {len(jobs)} runs, {parallel} at a time, {workers} workers each")
    started = time.monotonic()
    # Estimate elapsed wall time from volumes per lane so other running jobs count towards progress.
    from heapq import heapreplace
    volumes = [job['provenance']['end'] - job['provenance']['start'] for job in jobs]
    lanes = [0] * parallel
    for length in volumes:
        heapreplace(lanes, lanes[0] + length)
    completed_seconds = 0.
    completed_volumes = 0

    def run(job):
        job['workers'] = workers
        begin = time.monotonic()
        try:
            if parallel == 1:
                with limit_native_threads(workers):
                    compute_run(job, logger)
            else:
                _isolated_run(job, logger, active)
        except Exception as exc:
            raise RuntimeError(f"Failed {job['name']} in {job['folder']}: {exc}") from exc
        return time.monotonic() - begin

    def complete(job, duration, count):
        nonlocal completed_seconds, completed_volumes
        completed_seconds += duration
        completed_volumes += job['provenance']['end'] - job['provenance']['start']
        estimate = max(lanes) * completed_seconds / completed_volumes
        eta = max(0., estimate - (time.monotonic() - started)) if count < len(jobs) else 0.
        logger.info(f"{job['name']} complete ({duration:.1f}s), first-pass ETA {eta:.1f}s")

    if parallel == 1:
        for i, job in enumerate(jobs, 1):
            complete(job, run(job), i)
    else:
        active = _ActiveRuns()
        with _controller_signals(), ThreadPoolExecutor(parallel) as pool:
            futures = {}
            try:
                for job in jobs:
                    futures[pool.submit(run, job)] = job
                for i, future in enumerate(as_completed(futures), 1):
                    complete(futures[future], future.result(), i)
            except BaseException:
                active.stop()
                for future in futures:
                    future.cancel()
                raise


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    if sys.argv[1:] == ['--controller']:
        jobs, parallel, workers = json.loads(sys.stdin.readline())
        def watch_parent():
            os.read(sys.stdin.fileno(), 1)
            os.kill(os.getpid(), signal.SIGTERM)
        threading.Thread(target=watch_parent, daemon=True).start()
        compute_first_passes(jobs, parallel, workers, logging.getLogger(__name__))
    else:
        if sys.platform == 'linux' and 'WBFM_RUN_CONTROLLER_PID' in os.environ:
            _stop_with_controller(int(os.environ.pop('WBFM_RUN_CONTROLLER_PID')))
        compute_run(json.load(sys.stdin), logging.getLogger(__name__))
