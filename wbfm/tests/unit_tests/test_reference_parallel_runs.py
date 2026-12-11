"""First-pass scheduling, independent of the installed StarDist weights."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wbfm.utils.general import compute_resources
from wbfm.utils.segmentation.util import reference_run_scheduler as scheduler


def test_programmatic_first_pass_settings_can_cross_processes():
    settings = {'window': np.int32(5), 'track_z': np.bool_(True), 'stardist_model_name': Path('my-model')}
    assert json.loads(json.dumps(settings, default=scheduler._json_argument)) == {
        'window': 5, 'track_z': True, 'stardist_model_name': 'my-model'}


def test_auto_plan_respects_cpu_and_memory(monkeypatch):
    monkeypatch.setattr(compute_resources.os, 'sched_getaffinity', lambda _: set(range(24)))
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '20')
    assert compute_resources.usable_cpus() == 20
    args = (15, 300, (22, 650, 900), dict(motion_model='flow', flow_slabs=6))
    runs, workers, size = scheduler.first_pass_plan(*args, None, 20, 256 * 1024**3)
    assert (runs, workers) == (5, 4)
    assert scheduler.first_pass_plan(*args, 'auto', 20, 3 * size)[:2] == (2, 4)
    assert scheduler.first_pass_plan(*args, None, 20, 1)[0] == 1
    assert scheduler.first_pass_plan(*args, 'auto', 4, 256 * 1024**3)[:2] == (2, 2)
    assert scheduler.first_pass_plan(*args, 6, 12, 256 * 1024**3)[:2] == (6, 2)
    assert scheduler.first_pass_plan(*args, np.int64(6), 12, 256 * 1024**3)[:2] == (6, 2)
    assert scheduler.first_pass_plan(2, *args[1:], None, 20, 256 * 1024**3)[0] == 2


def test_auto_memory_budget_accounts_for_job_and_ancestor_usage(tmp_path, monkeypatch):
    from types import SimpleNamespace
    mib = 1024**2
    group = tmp_path / 'cgroup'
    (group / 'job/step').mkdir(parents=True)
    (group / 'job/memory.max').write_text(str(1000 * mib))
    (group / 'job/memory.current').write_text(str(600 * mib))
    membership = tmp_path / 'membership'
    membership.write_text('0::/job/step')
    paths = {'/proc/self/cgroup': membership, '/sys/fs/cgroup': group}
    monkeypatch.setattr(compute_resources, 'Path', paths.__getitem__)
    monkeypatch.setattr(compute_resources.psutil, 'virtual_memory', lambda: SimpleNamespace(available=2000 * mib))
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '500')
    assert compute_resources.available_memory(4) == 400 * mib
    monkeypatch.delenv('SLURM_MEM_PER_NODE')
    monkeypatch.setenv('SLURM_MEM_PER_CPU', '80')
    assert compute_resources.available_memory(4) == 320 * mib


def _assert_array_identical(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize('summed', [False, True], ids=['single-channel', 'summed'])
def test_spawned_first_passes_and_final_traces_match_serial(tmp_path, monkeypatch, summed):
    import zarr
    from wbfm.tests.fixtures.reference_detector import install_synthetic_detector
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.pipeline import traces
    from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util import utils_reference_segmentation as ref

    install_synthetic_detector(monkeypatch)
    monkeypatch.setattr(traces, 'make_default_summary_plots_using_config', lambda _: None)
    roots = []
    for parallel in (1, 2):
        sp = make_synthetic_project(tmp_path, project_name=f'project_{parallel}', single_channel=not summed, num_frames=24)
        if summed:
            # Disjoint intensity ranges identify the video measured by each step-4 trace.
            green = zarr.open(str(sp.project_dir / 'dat/green.zarr'), mode='r+')
            green[:] += 200
        cfg = ModularProjectConfig(str(sp.project_config_fname))
        prep = cfg.get_preprocessing_config()
        prep.config['bounding_boxes_fname'] = None
        prep.update_self_on_disk()
        seg = cfg.get_segmentation_config()
        seg.config['segmentation_params']['sum_red_and_green_channels'] = summed
        seg.config.update(segmentation_type='reference_propagation',
                          reference_segmentation_params=dict(segment_volumes=12, segment_overlap=4, n_workers=2,
                                                             tile_size=32, tile_stride=16, z_block=4,
                                                             segment_parallel_runs=parallel))
        seg.update_self_on_disk()
        tracking = cfg.get_tracking_config()
        tracking.config['final_3d_tracks_df'] = None
        tracking.update_self_on_disk()
        ref.segment_video_using_reference(prep, seg, cfg)
        np.random.seed(123)
        traces.full_step_4_make_traces_from_config(cfg)
        if summed:
            # Step 4 subtracts each video's camera offset (reference_traces offset auto); add it back
            offsets = cfg.get_traces_config().config['traces']['subtracted_offsets']
            for color in ('red', 'green'):
                video = zarr_reader_folder_or_zipstore(sp.project_dir / 'dat' / f'{color}.zarr')[:]
                raw = pd.read_hdf(sp.project_dir / '4-traces' / f'{color}_traces.h5')
                mean = raw.xs('intensity_image', axis=1, level=1) / raw.xs('area', axis=1, level=1) + offsets[color]
                assert video.min() <= np.nanmin(mean) <= np.nanmax(mean) <= video.max()
            refdir = sp.project_dir / '1-segmentation/reference_segmentation'
            for folder in refdir.glob('segment_*'):
                # The static background of each summed reference is about 75 + 275.
                assert np.median(np.load(folder / 'ref_mean.npy')) == pytest.approx(350, abs=1)
        roots.append(sp.project_dir)
    a, b = roots
    files = [p.relative_to(a) for p in (a / '1-segmentation/reference_segmentation').rglob('*') if p.is_file()]
    files += [Path('1-segmentation/masks.zarr.zip'), Path('4-traces/reindexed_masks.zarr.zip')]
    files += [Path('4-traces') / f'{name}.h5' for name in
              ('red_traces', 'green_traces', 'paper_traces', 'paper_traces_no_interpolation', 'paper_traces_green',
               'paper_traces_red')]
    for path in files:
        if path.suffix == '.npz':
            with np.load(a / path) as left, np.load(b / path) as right:
                assert set(left.files) == set(right.files)
                for key in left.files:
                    _assert_array_identical(left[key], right[key])
        elif path.suffix == '.npy':
            _assert_array_identical(np.load(a / path), np.load(b / path))
        elif path.suffix == '.h5':
            left, right = pd.read_hdf(a / path), pd.read_hdf(b / path)
            pd.testing.assert_frame_equal(left, right, check_exact=True)
            _assert_array_identical(left.to_numpy(), right.to_numpy())
        elif path.suffix == '.zip':
            left, right = (zarr_reader_folder_or_zipstore(root / path) for root in roots)
            try:
                _assert_array_identical(left[:], right[:])
            finally:
                left.store.close()
                right.store.close()


def test_failed_run_keeps_successful_signature(tmp_path, monkeypatch):
    import zarr
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import run_reference_segmentation_in_segments
    movie = tmp_path / 'movie.zarr'
    zarr.save(str(movie), np.ones((8, 1, 4, 4), dtype=np.uint16))
    completed = []
    def fail_second(job, logger):
        if job['provenance']['start']:
            raise ValueError('bad volume')
        folder = Path(job['folder'])
        folder.mkdir(exist_ok=True)
        from wbfm.tests.unit_tests.test_reference_segmentation_subpixel import _write_run
        mask = np.ones((1, 4, 4), dtype=np.uint16)
        _write_run(folder, mask, np.zeros((job['provenance']['end'], 1, 2)))
        np.save(folder / 'masks_ref.npy', mask)
        pd.DataFrame(index=range(job['n_total'])).to_hdf(folder / 'tracks.h5', key='df')
        from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import write_run_provenance
        write_run_provenance(folder, job['provenance'])
        completed.append(folder)
    monkeypatch.setattr(scheduler, '_isolated_run', lambda job, logger, active: fail_second(job, logger))
    out = tmp_path / 'segments'
    opts = dict(segment_volumes=4, overlap=3, segment_parallel_runs=2, n_workers=2)
    with pytest.raises(RuntimeError, match=r'run 2/2 .*bad volume'):
        run_reference_segmentation_in_segments(str(movie), 0, 8, out, **opts)
    assert (out / 'segment_00/run_params.json').exists()
    assert not (out / 'segment_01/run_params.json').exists()
    assert not (out / 'segments.npz').exists()
    monkeypatch.setattr(scheduler, 'compute_run', fail_second)
    with pytest.raises(RuntimeError, match=r'run 2/2 .*bad volume'):
        run_reference_segmentation_in_segments(str(movie), 0, 8, out, **opts)
    assert completed == [out / 'segment_00']


def test_auto_reduces_workers_to_fit_memory(caplog):
    args = (3, 300, (22, 650, 900), {'motion_model': 'flow'}, 'auto', 12)
    memory = 26 * 1024**3
    runs, workers, size = scheduler.first_pass_plan(*args, memory)
    assert runs == 1 and 1 <= workers < 4 and size <= 0.85 * memory
    assert scheduler.first_pass_plan(*args, 1024**3)[:2] == (1, 1)
    assert 'exceeds' in caplog.text


@pytest.mark.skipif(os.name != 'posix', reason='uses SIGKILL to simulate an OOM kill')
def test_failed_run_with_inherited_stdout(tmp_path, monkeypatch):
    import logging
    import subprocess
    import sys
    import time
    import psutil

    # A finite timeout also lets the old implementation fail without hanging pytest.
    pidfile = tmp_path / 'grandchild.pid'
    child = ("import os, signal, subprocess, sys\n"
             "sys.stdin.read()\n"
             "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(8)'])\n"
             f"open({str(pidfile)!r}, 'w').write(str(p.pid))\n"
             "print('last log line', flush=True)\n"
             "os.kill(os.getpid(), signal.SIGKILL)")
    popen = subprocess.Popen
    monkeypatch.setattr(subprocess, 'Popen', lambda args, **kw: popen([sys.executable, '-c', child], **kw))
    started = time.monotonic()
    with pytest.raises(RuntimeError, match='exited with status'):
        scheduler._isolated_run({'name': 'failed run', 'workers': 1}, logging.getLogger(__name__), scheduler._ActiveRuns())
    assert time.monotonic() - started < 5
    pid = int(pidfile.read_text())
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


def test_sequential_first_pass_limits_native_threads(monkeypatch):
    import logging
    from threadpoolctl import threadpool_info

    monkeypatch.setenv('OMP_NUM_THREADS', '4')
    def check(job, logger):
        assert job['workers'] == 1
        assert os.environ['OMP_NUM_THREADS'] == '1'
        assert all(pool['num_threads'] == 1 for pool in threadpool_info())
    monkeypatch.setattr(scheduler, 'compute_run', check)
    scheduler.compute_first_passes([dict(name='run', folder='.', provenance=dict(start=0, end=3))],
                                   1, 1, logging.getLogger(__name__))
    assert os.environ['OMP_NUM_THREADS'] == '4'


@pytest.mark.skipif(os.name != 'posix', reason='POSIX controller signals and process groups')
@pytest.mark.parametrize('stop', ['SIGTERM', 'SIGINT', 'job_failure', 'threaded_SIGTERM',
                                  pytest.param('SIGKILL', marks=pytest.mark.skipif(sys.platform != 'linux',
                                                                                 reason='Linux parent-death signal'))])
def test_parallel_controller_reaps_active_runs(tmp_path, stop):
    import signal
    import subprocess
    import sys
    import time
    import psutil

    # Keep the real run entry point and process groups, replacing only the segmentation work.
    (tmp_path / 'sitecustomize.py').write_text("""import os, pathlib, subprocess, sys, time, types
def segment(video, start, end, folder, **kwargs):
    directory = pathlib.Path(os.environ['PID_DIR'])
    if os.environ['STOP'] == 'SIGKILL':
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'])
        (directory / (folder.name + '.worker')).write_text(str(child.pid))
    (directory / folder).write_text(str(os.getpid()))
    while not (directory / 'first').exists():
        time.sleep(.02)
    if folder.name == 'second' and os.environ['STOP'] == 'job_failure':
        sys.exit(2)
    time.sleep(20)
prefix = 'wbfm.utils.segmentation.util.utils_reference_segmentation'
sys.modules[prefix] = types.SimpleNamespace(run_reference_segmentation=segment)
sys.modules[prefix + '_segments'] = types.SimpleNamespace(write_run_provenance=lambda *args: None)
""")
    controller = """import logging, os, threading
from wbfm.utils.segmentation.util import reference_run_scheduler as scheduler
jobs = [dict(name=name, folder=name, n_total=2, params={}, provenance=dict(video='', start=0, end=2))
        for name in ('first', 'second')]
args = jobs, 2, 1, logging.getLogger()
if os.environ['STOP'] == 'threaded_SIGTERM':
    thread = threading.Thread(target=scheduler.compute_first_passes, args=args)
    thread.start()
    thread.join()
else:
    scheduler.compute_first_passes(*args)
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path), *sys.path]), PID_DIR=str(tmp_path), STOP=stop)
    proc = subprocess.Popen([sys.executable, '-c', controller], env=env)
    files = [tmp_path / name for name in ('first', 'second')]
    try:
        deadline = time.monotonic() + 10
        while not all(p.exists() and p.stat().st_size for p in files):
            assert time.monotonic() < deadline and proc.poll() is None
            time.sleep(.05)
        if stop == 'SIGKILL':
            proc.kill()
        elif stop != 'job_failure':
            proc.send_signal(signal.SIGINT if stop == 'SIGINT' else signal.SIGTERM)
        assert proc.wait(timeout=4) != 0
        # A terminated embedding process closes its pipe to the controller, which reaps its own children.
        deadline = time.monotonic() + 3
        # A hard-killed controller cannot reap its children; an orphaned zombie has stopped executing.
        monitored = files if stop != 'SIGKILL' else files + [p.with_suffix('.worker') for p in files]
        def alive(path):
            try:
                status = psutil.Process(int(path.read_text())).status()
            except psutil.NoSuchProcess:
                return False
            return stop != 'SIGKILL' or status != psutil.STATUS_ZOMBIE

        while any(alive(path) for path in monitored):
            assert time.monotonic() < deadline
            time.sleep(.05)
    finally:
        for path in files:
            if path.exists():
                try:
                    os.killpg(int(path.read_text()), signal.SIGKILL)
                except ProcessLookupError:
                    pass
        proc.kill()
        proc.wait()
