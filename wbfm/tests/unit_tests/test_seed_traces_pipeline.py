"""Seed traces in a project (wbfm/pipeline/seed_traces.py): options, files written, stitching, single channel."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from wbfm.pipeline import seed_traces as pst


def _cfg(block):
    return SimpleNamespace(config={} if block == 'missing' else dict(seed_traces=block))


def test_seed_trace_options_defaults_and_validation():
    from wbfm.utils.traces.seed_footprints import SeedTrackingOptions
    for block in ('missing', None, {}):
        opts = pst.seed_trace_options(_cfg(block))
        assert opts['enabled'] is False and opts['device'] == 'auto' and opts['tracking'] == SeedTrackingOptions()
    opts = pst.seed_trace_options(_cfg(dict(enabled=True, n_workers=4, tracking=dict(iterations=50))))
    assert opts['enabled'] and opts['n_workers'] == 4 and opts['tracking'].iterations == 50
    for block, match in ((dict(enable=True), 'Unknown seed_traces'), ([1], 'mapping'), (dict(enabled='yes'), 'boolean'),
                         (dict(device='gpu'), 'device'), (dict(n_workers=0), 'n_workers'),
                         (dict(min_overlap=True), 'min_overlap'), (dict(tracking=dict(iters=3)), 'tracking options')):
        with pytest.raises(ValueError, match=match):
            pst.seed_trace_options(_cfg(block))


def test_default_traces_config_has_seed_traces_off():
    from pathlib import Path
    import yaml
    import wbfm
    default = Path(wbfm.__file__).parent / 'new_project_defaults' / '4-traces' / 'traces_config.yaml'
    cfg = yaml.safe_load(default.read_text())
    assert cfg['seed_traces'] == {}
    assert pst.seed_trace_options(SimpleNamespace(config=cfg))['enabled'] is False


def _stub_stages(monkeypatch, n_runs, gids, single_channel):
    """Fake run means, tracking and per-run solves: run k's level = (k + 1) x a smooth signal per seed, over its
    window [150 k, 150 k + 300)."""
    from wbfm.utils.traces import seed_footprints, seed_traces
    calls = dict(means=[], solved=[], fitted_channels=[])
    T = 150 * (n_runs + 1)
    signal = 100 + 10 * np.sin(np.arange(T)[:, None] / 9 + np.arange(len(gids))[None])

    def means(run_dir, videos, n_workers=1):
        k = int(str(run_dir)[-2:])
        calls['means'].append((k, sorted(videos)))
        return {c: np.full((2, 3, 3), 10.0 * (k + 1)) for c in videos}

    def track(refseg_dir, mean_images, out_dir=None, options=None, device='auto', logger=None, after_run=None):
        for k in range(n_runs):
            m = mean_images(k)
            calls['fitted_channels'].append(sorted(m))
            after_run(k, dict(k=k), m)
        return {}, [dict(run=k, seeds=len(gids)) for k in range(n_runs)]

    def solve(run_dir, footprints, videos, means=None, n_workers=1):
        k = footprints['k']
        assert int(str(run_dir)[-2:]) == k and all(m[0, 0, 0] == 10.0 * (k + 1) for m in means.values())
        calls['solved'].append((k, sorted(videos), sorted(means)))
        t = np.arange(150 * k, 150 * k + 300)
        out = dict(t=t, gids=np.array(gids))
        for c in videos:
            out[f'level_{c}'] = (signal[t] * (k + 1) * (2 if c == 'green' else 1)).astype(np.float32)
            out[f'amp_{c}'] = out[f'level_{c}']
        return out

    monkeypatch.setattr(seed_footprints, 'run_mean_images', means)
    monkeypatch.setattr(seed_footprints, 'track_seeds', track)
    monkeypatch.setattr(seed_traces, 'run_seed_amplitudes', solve)
    return calls, signal


def _segments(tmp_path, n_runs, **extra):
    ref = tmp_path / 'refseg'
    ref.mkdir()
    ranges = [[0, 225]] + [[150 * k + 75, 150 * k + 225] for k in range(1, n_runs - 1)] + \
             [[150 * (n_runs - 1) + 75, 150 * (n_runs + 1)]]
    np.savez(ref / 'segments.npz', ranges=np.array(ranges), **extra)
    return ref


def test_calc_seed_traces_two_channels(tmp_path, monkeypatch):
    gids = [3, 7, 12]
    calls, signal = _stub_stages(monkeypatch, 3, gids, single_channel=False)
    ref = _segments(tmp_path, 3)
    out = tmp_path / '4-traces'
    written = pst.calc_seed_traces(ref, dict(red='r.zarr', green='g.zarr'), out, n_volumes=610, single_channel=False)
    assert set(written) == {'red', 'green'}
    assert calls['means'] == [(k, ['green', 'red']) for k in range(3)]
    assert calls['solved'] == [(k, ['green', 'red'], ['green', 'red']) for k in range(3)]
    red, green = pd.read_hdf(written['red']), pd.read_hdf(written['green'])
    assert red.columns.tolist() == ['neuron_003', 'neuron_007', 'neuron_012'] and red.shape == (610, 3)
    assert np.allclose(red.iloc[:600], signal[:600], rtol=1e-5)          # stitched to run 0's level
    assert np.allclose(green.iloc[:600], 2 * signal[:600], rtol=1e-5)
    assert red.iloc[600:].isna().all().all()
    for k in range(3):
        assert (out / 'seed_traces' / f'amplitudes_k{k:02d}.npz').exists()
    qc = pd.read_csv(out / 'seed_traces' / 'qc_seed_tracking.csv')
    assert qc.run.tolist() == [0, 1, 2]
    scales = pd.read_csv(out / 'seed_traces' / 'qc_seed_stitching.csv')
    assert len(scales) == 2 * 3 * 3
    assert np.allclose(scales.query("run == 2 and channel == 'red'").scale, 1 / 3, rtol=1e-5)


def test_calc_seed_traces_single_channel(tmp_path, monkeypatch):
    calls, signal = _stub_stages(monkeypatch, 2, [1, 2], single_channel=True)
    ref = _segments(tmp_path, 2)
    out = tmp_path / '4-traces'
    written = pst.calc_seed_traces(ref, dict(red='r.zarr', green='r.zarr'), out, n_volumes=450, single_channel=True)
    assert calls['means'] == [(0, ['red']), (1, ['red'])]
    # the fit sees the one channel twice (red + green as the scripts); the solve only the one channel
    assert calls['fitted_channels'] == [['green', 'red'], ['green', 'red']]
    assert calls['solved'] == [(0, ['red'], ['red']), (1, ['red'], ['red'])]
    red, green = pd.read_hdf(written['red']), pd.read_hdf(written['green'])
    pd.testing.assert_frame_equal(red, green)
    assert np.allclose(red.values, signal[:450], rtol=1e-5)


def test_calc_seed_traces_names_with_step1_width(tmp_path, monkeypatch):
    _stub_stages(monkeypatch, 2, [5, 1200], single_channel=True)
    ref = _segments(tmp_path, 2, n_global=1200, neuron_name_width=4)
    written = pst.calc_seed_traces(ref, dict(red='r.zarr'), tmp_path / '4-traces', n_volumes=450, single_channel=True)
    assert pd.read_hdf(written['red']).columns.tolist() == ['neuron_0005', 'neuron_1200']


def test_calc_seed_traces_using_config_needs_runs(monkeypatch):
    segment = SimpleNamespace(config=dict(segmentation_type='stardist'))
    traces = SimpleNamespace(config={})
    project = SimpleNamespace(get_traces_config=lambda: traces, get_segmentation_config=lambda: segment)
    with pytest.raises(ValueError, match='reference segmentation in runs'):
        pst.calc_seed_traces_using_config(project)
