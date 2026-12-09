"""Resource planning and isolated first passes for segmented reference recordings."""
import json
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    estimate = 4 * 1024**3 + 4 * field + (workers * 16 + 12) * z * y * x * 4
    if not isinstance(requested, Integral):
        parallel = max(1, min(count, budget // workers, int(0.85 * memory) // estimate))
    return parallel, workers, estimate


def compute_run(job, logger):
    from wbfm.utils.segmentation.util.utils_reference_segmentation import run_reference_segmentation
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import write_run_provenance

    folder = Path(job['folder'])
    prov = job['provenance']
    run_reference_segmentation(prov['video'], prov['start'], prov['end'], folder, n_total=job['n_total'],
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


def _isolated_run(job, logger):
    # A fresh interpreter per run keeps TensorFlow out of forked processes and releases its model between runs.
    env = os.environ.copy()
    # The controller can be running from an editable checkout or a project-local import path.
    env['PYTHONPATH'] = os.pathsep.join(os.path.abspath(path) for path in sys.path)
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'TF_NUM_INTRAOP_THREADS'):
        limit = env.get(key, '').split(',')[0]
        env[key] = str(min(int(limit), job['workers']) if limit.isdigit() and int(limit) > 0 else job['workers'])
    env['TF_NUM_INTEROP_THREADS'] = '1'
    with subprocess.Popen([sys.executable, '-u', '-m', __name__], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors='replace', env=env) as proc:
        proc.stdin.write(json.dumps(job, default=_json_argument))
        proc.stdin.close()
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                logger.info(f"{job['name']}: {line}")
        if proc.wait():
            raise RuntimeError(f"{job['name']} exited with status {proc.returncode}; see the preceding run log")


def compute_first_passes(jobs, parallel, workers, logger):
    if not jobs:
        return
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
                compute_run(job, logger)
            else:
                _isolated_run(job, logger)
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
        with ThreadPoolExecutor(parallel) as pool:
            futures = {pool.submit(run, job): job for job in jobs}
            try:
                for i, future in enumerate(as_completed(futures), 1):
                    complete(futures[future], future.result(), i)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    compute_run(json.load(sys.stdin), logging.getLogger(__name__))
