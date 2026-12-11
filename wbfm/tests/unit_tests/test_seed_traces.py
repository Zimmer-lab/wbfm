"""Seed traces (wbfm/utils/traces/seed_traces.py): per-volume joint solve of the footprints and stitching of runs."""
import numpy as np
import pytest

from wbfm.utils.traces import seed_traces as st

SHAPE = (6, 40, 48)


def _footprints(boxes, n_seed=None, half=(2, 5, 5)):
    """Gaussian footprints (peak 1) in boxes of half-size half around integer centres."""
    bz, by, bx = [2 * h + 1 for h in half]
    zz, yy, xx = np.meshgrid(np.arange(bz) - half[0], np.arange(by) - half[1], np.arange(bx) - half[2], indexing='ij')
    S = []
    for i, _ in enumerate(boxes):
        sub = 0.2 * (i % 3)          # slightly different shapes and sub-voxel centres
        S.append(np.exp(-((zz - sub) ** 2 / 1.0 + (yy + sub) ** 2 / 4.0 + (xx - sub) ** 2 / 3.0)))
    S = np.array(S, dtype=np.float32)
    S /= S.max(axis=(1, 2, 3), keepdims=True)
    n = len(boxes)
    return dict(S=S.astype(np.float16), box=np.array(boxes), n_seed=n if n_seed is None else n_seed,
                gids=np.arange(10, 10 + (n if n_seed is None else n_seed)), shape=np.array(SHAPE))


def _render(fp, amps, background):
    """Volume = sum of footprints x amplitudes + per-plane a + b y + c x."""
    Z, H, W = SHAPE
    design = st.FootprintDesign.from_footprints(fp)
    vol = (design.F @ np.asarray(amps, dtype=float)).reshape(SHAPE)
    yy, xx = np.meshgrid((np.arange(H) - H / 2) / H, (np.arange(W) - W / 2) / W, indexing='ij')
    for z, (a, b, c) in enumerate(background):
        vol[z] += a + b * yy + c * xx
    return vol


BOXES = [[2, 10, 10], [3, 12, 13], [2, 30, 35], [4, 20, 24]]   # the first two overlap
BACKGROUND = [(100 + 5 * z, 20 - 3 * z, -15 + z) for z in range(SHAPE[0])]


def test_solve_recovers_overlapping_amplitudes_under_tilted_backgrounds():
    fp = _footprints(BOXES)
    amps = np.array([300., 120., 50., 80.])
    design = st.FootprintDesign.from_footprints(fp)
    assert design.F.shape == (np.prod(SHAPE), 4) and design.n_seed == 4
    assert np.allclose(design.solve(_render(fp, amps, BACKGROUND)), amps, rtol=1e-4)


def test_solve_is_non_negative():
    fp = _footprints(BOXES)
    amps = np.array([300., 0., 50., 80.])
    vol = _render(fp, amps, BACKGROUND)
    vol[3, 12, 13] -= 200                      # pushes the unconstrained solution of footprint 1 below 0
    design = st.FootprintDesign.from_footprints(fp)
    unconstrained = np.linalg.solve(design.Q, design.F.T @ vol.ravel()
                                    - np.einsum('nzj,jk,zk->n', design.FtB, design.BtB_inv,
                                                np.stack([vol.reshape(SHAPE[0], -1).sum(1),
                                                          vol.reshape(SHAPE[0], -1) @ design.yy,
                                                          vol.reshape(SHAPE[0], -1) @ design.xx], 1)))
    assert unconstrained[1] < 0
    c = design.solve(vol)
    assert (c >= 0).all() and c[1] == 0
    assert c[2] == pytest.approx(50, rel=1e-3)   # far footprints unaffected


def test_footprints_at_the_edge_of_the_volume():
    fp = _footprints([[0, 1, 2], [5, 38, 46], [3, 20, 20]])
    design = st.FootprintDesign.from_footprints(fp)
    amps = np.array([40., 60., 90.])
    assert np.allclose(design.solve(_render(fp, amps, BACKGROUND)), amps, rtol=1e-4)
    # the level uses the brightest half of the footprint box's voxels (below 1e-3 counted as 0), as the scripts
    S0 = fp['S'][2].astype(np.float32).ravel()
    S0 = np.sort(np.where(S0 > 1e-3, S0, 0))
    assert design.top[2] == pytest.approx(S0[len(S0) // 2:].mean(), rel=1e-6)


RED, GREEN = object(), object()     # stand-ins for the videos


def _fake_run(tmp_path, monkeypatch, vols, start):
    from wbfm.utils.traces import cnmf_demixing
    np.savez(tmp_path / 'motion.npz', start=start, end=start + len(vols))

    first = start

    def fake(run_dir, video, start=None, end=None):
        for t in range(start, end):
            yield vols[t - first] * (2.0 if video is GREEN else 1.0)

    monkeypatch.setattr(cnmf_demixing, 'registered_run_volumes', fake)


def test_run_seed_amplitudes_per_channel_with_outside_voxels(tmp_path, monkeypatch):
    fp = _footprints(BOXES, n_seed=3)                         # footprint 3 is a nuisance footprint
    truth = np.array([[300., 120., 50., 80.], [310., 100., 55., 0.], [280., 130., 60., 10.]])
    vols = [_render(fp, a, BACKGROUND) for a in truth]
    mean = np.mean(vols, 0)
    vols[1] = vols[1].copy()
    vols[1][0, :3, :] = np.nan                                 # sampled outside the volume: the run mean there
    _fake_run(tmp_path, monkeypatch, vols, start=40)
    out = st.run_seed_amplitudes(tmp_path, fp, dict(red=RED, green=GREEN), means=dict(red=mean, green=2 * mean),
                                 chunk=2)
    assert out['t'].tolist() == [40, 41, 42] and out['gids'].tolist() == [10, 11, 12]
    assert out['amp_red'].shape == (3, 3) and out['amp_red'].dtype == np.float32
    assert np.allclose(out['amp_red'][[0, 2]], truth[[0, 2], :3], rtol=1e-4)
    assert np.allclose(out['amp_green'][[0, 2]], 2 * truth[[0, 2], :3], rtol=1e-4)
    assert np.abs(out['amp_red'][1] / truth[1, :3] - 1).max() < 0.05
    design = st.FootprintDesign.from_footprints(fp)
    assert np.allclose(out['level_red'], out['amp_red'] * design.top[:3], rtol=1e-6)
    # a sub-range of the window, and no mean: the volume's own mean fills the gap
    out = st.run_seed_amplitudes(tmp_path, fp, dict(red=RED), volumes=(41, 100))
    assert out['t'].tolist() == [41, 42] and set(out) == {'t', 'gids', 'amp_red', 'level_red'}
    assert np.isfinite(out['amp_red']).all()


def test_stitch_runs_scales_each_run_to_the_previous_one():
    T = 400
    signal = np.c_[100 + 10 * np.sin(np.arange(T) / 7), 50 + 5 * np.cos(np.arange(T) / 5)]
    times = [np.arange(0, 200), np.arange(100, 300), np.arange(200, 400)]
    gains = [np.array([1.0, 1.0]), np.array([2.0, 0.5]), np.array([3.0, 1.5])]
    values = [signal[t] * g for t, g in zip(times, gains)]
    ranges = [(0, 150), (150, 250), (250, 400)]
    out, factors = st.stitch_runs(times, values, ranges, n_volumes=T + 5)
    assert out.shape == (T + 5, 2) and np.isnan(out[T:]).all()
    assert np.allclose(out[:T], signal, rtol=1e-9)
    assert np.allclose(factors[1], [0.5, 2.0]) and np.allclose(factors[2], [1 / 3, 1 / 1.5])


def test_stitch_runs_leaves_unmatched_runs_unscaled():
    times = [np.arange(0, 100), np.arange(90, 200)]           # 10 shared volumes < min_overlap
    values = [np.ones((100, 2)), np.full((110, 2), 4.0)]
    out, factors = st.stitch_runs(times, values, [(0, 95), (95, 200)], n_volumes=200)
    assert (factors == 1).all() and out[150, 0] == 4.0
    times = [np.arange(0, 100), np.arange(50, 200)]
    values = [np.c_[np.zeros(100), np.ones(100)], np.full((150, 2), 4.0)]
    _, factors = st.stitch_runs(times, values, [(0, 75), (75, 200)], n_volumes=200)
    assert factors[1].tolist() == [1.0, 0.25]                   # a zero median: no scaling


def test_workers_open_summed_sources_as_such(monkeypatch):
    from wbfm.utils.external import utils_zarr
    summed = utils_zarr.SummedZarrVideos('/x/red.zarr', '/x/green.zarr')
    monkeypatch.setattr(utils_zarr, 'zarr_reader_folder_or_zipstore', lambda v: ('opened', v))
    assert st._is_source(summed) and st._open(summed) == ('opened', summed)
