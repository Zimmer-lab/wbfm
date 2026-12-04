"""Local z motion of the reference segmentation on synthetic volumes (no cluster data needed)."""
import numpy as np
import pandas as pd
from scipy import ndimage

from wbfm.utils.segmentation.util.utils_reference_segmentation import (
    TileGrid, block_max, profile_z_shift, track_tiles_z, z_shifts_per_volume, z_shifts_at, tracks_from_propagation,
    propagate_masks_to_zarr)

NZ, NY, NX, BLOCK = 20, 192, 384, 16


def _volumes(n_t=60, jump_at=30, dz_right=2, activity=0.5, seed=0):
    """Blobs (neurons) at random depths around the middle planes; from jump_at on, the right half (x >= NX / 2, 'the
    tail') sits dz_right planes deeper. Each neuron's brightness varies independently over time by +-activity."""
    rng = np.random.default_rng(seed)
    n = 300
    zs = rng.normal(NZ / 2, 2.5, n).clip(3, NZ - 4)
    ys, xs = rng.uniform(8, NY - 8, n), rng.uniform(8, NX - 8, n)
    amp = rng.uniform(500, 1500, n)
    vols = []
    for t in range(n_t):
        v = np.zeros((NZ, NY, NX), np.float32)
        a = amp * (1 + activity * rng.uniform(-1, 1, n))
        dz = np.where((t >= jump_at) & (xs >= NX / 2), dz_right, 0)
        zi = np.round(zs + dz).astype(int).clip(0, NZ - 1)
        v[zi, ys.astype(int), xs.astype(int)] = a
        v = ndimage.gaussian_filter(v, (1.0, 2.0, 2.0)) * 30 + 100 + rng.normal(0, 3, v.shape)
        vols.append(v)
    return np.stack(vols)


def _run(vols, window=5):
    grid = TileGrid((NZ, NY, NX), size=128, stride=64)
    blocks = np.stack([block_max(v, BLOCK) for v in vols])
    active = np.ones(len(grid.tiles), bool)
    starts = np.arange(0, len(vols), window)
    shifts_yx = np.zeros((len(vols), len(grid.tiles), 2), np.float32)
    zws, zwq = track_tiles_z(blocks, grid, active, shifts_yx, starts, window, BLOCK)
    z_full = z_shifts_per_volume(zws, zwq, starts, window, len(vols), grid.centers, active)
    return grid, zws, zwq, z_full


def test_profile_z_shift_convention():
    zs = np.arange(20, dtype=float)
    template = np.exp(-(zs - 9) ** 2 / 4)
    moved = np.exp(-(zs - 11.5) ** 2 / 4)          # content 2.5 planes deeper: moved(z + 2.5) = template(z)
    s, c = profile_z_shift(template, moved[None])
    assert abs(s[0] - 2.5) <= 0.1 and c[0] > 0.99


def test_local_z_jump_only_moves_that_part():
    vols = _volumes()
    grid, zws, zwq, z_full = _run(vols)
    right = grid.centers[:, 1] >= NX / 2 + 64          # tiles fully in the moving half
    left = grid.centers[:, 1] <= NX / 2 - 64
    after, before = z_full[35:], z_full[:28]
    np.testing.assert_allclose(np.median(after[:, right]), 2, atol=0.3)
    np.testing.assert_allclose(np.median(after[:, left]), 0, atol=0.3)
    assert np.max(np.abs(before)) < 0.5
    # masks take the z motion of their own region
    pts = np.array([[NY / 2, 40.0], [NY / 2, NX - 40.0]])
    dz = z_shifts_at(pts, z_full, grid.centers)
    assert abs(dz[50, 0]) < 0.3 and abs(dz[50, 1] - 2) < 0.3


def test_activity_alone_is_not_z_motion():
    vols = _volumes(dz_right=0, activity=0.8, seed=1)
    _, _, _, z_full = _run(vols)
    assert np.max(np.abs(z_full)) < 0.5


def test_masks_and_tracks_move_in_z(tmp_path):
    masks = np.zeros((NZ, 32, 32), np.uint16)
    masks[8:10, 10:14, 10:14] = 1
    n_t = 4
    shifts = np.zeros((n_t, 1, 2), np.float32)
    shifts_z = np.array([[0.0], [0.4], [1.6], [-2.0]], np.float32)
    ok = np.ones((n_t, 1), bool)
    out = str(tmp_path / 'm.zarr')
    propagate_masks_to_zarr(masks, shifts, ok, out, 0, n_t, n_workers=1, shifts_z=shifts_z)
    import zarr
    z = zarr.open(out, mode='r')
    planes = [sorted(set(np.nonzero(np.asarray(z[t]))[0])) for t in range(n_t)]
    assert planes == [[8, 9], [8, 9], [10, 11], [6, 7]]
    df = tracks_from_propagation(masks, np.array([1]), shifts, ok, np.ones((n_t, 1)), 0, n_t, shifts_z=shifts_z)
    np.testing.assert_allclose(df['neuron_001']['z'].values, [8.5, 8.5, 10.5, 6.5])
    # without z shifts: unchanged behaviour
    df0 = tracks_from_propagation(masks, np.array([1]), shifts, ok, np.ones((n_t, 1)), 0, n_t)
    assert isinstance(df0, pd.DataFrame) and np.allclose(df0['neuron_001']['z'].values, 8.5)


def _two_peak_correlations(n_w, true_at, false_at, cand, c_true=0.9, c_false=0.85, width=0.4):
    """Correlation curves with a true peak (moving as true_at[k]) and a second peak (false_at[k])"""
    corr = np.zeros((n_w, len(cand)))
    for k in range(n_w):
        ct = c_true[k] if np.ndim(c_true) else c_true
        cf = c_false[k] if np.ndim(c_false) else c_false
        corr[k] = np.maximum(ct * np.exp(-(cand - true_at[k]) ** 2 / (2 * width ** 2)),
                             cf * np.exp(-(cand - false_at[k]) ** 2 / (2 * width ** 2)))
    return corr


def test_brief_flip_to_second_peak_is_ignored():
    """Layers ~2 planes apart give a second matching peak; for a few windows it wins, although nothing moved"""
    from wbfm.utils.segmentation.util.utils_reference_segmentation import continuous_shift_path
    cand = np.arange(-4, 4.05, 0.1)
    n_w = 40
    c_false = np.full(n_w, 0.8)
    c_false[[10, 11, 20, 21, 22]] = 0.95                         # the second peak wins in these windows
    corr = _two_peak_correlations(n_w, np.zeros(n_w), np.full(n_w, -2.2), cand, c_false=c_false)
    assert np.sum(np.abs(cand[np.argmax(corr, 1)]) > 1) == 5        # what a per-window argmax would do
    path = continuous_shift_path(corr, cand, jump_penalty=0.15)
    assert np.max(np.abs(path)) < 0.15


def test_real_jump_and_drift_are_followed():
    from wbfm.utils.segmentation.util.utils_reference_segmentation import continuous_shift_path
    cand = np.arange(-4, 4.05, 0.1)
    n_w = 60
    true_at = np.where(np.arange(n_w) < 30, 0.0, 1.2)            # abrupt jump of 1.2 planes (as in a real recording)
    true_at = true_at + np.linspace(0, 0.6, n_w)                  # plus a slow drift
    corr = _two_peak_correlations(n_w, true_at, true_at - 2.0, cand, c_false=0.8)
    path = continuous_shift_path(corr, cand, jump_penalty=0.15)
    assert np.max(np.abs(path[2:28] - true_at[2:28])) < 0.15
    assert np.max(np.abs(path[31:] - true_at[31:])) < 0.15       # followed within a window


def test_missing_windows_do_not_break_the_path():
    from wbfm.utils.segmentation.util.utils_reference_segmentation import continuous_shift_path
    cand = np.arange(-4, 4.05, 0.1)
    corr = _two_peak_correlations(20, np.full(20, 0.5), np.full(20, -1.5), cand)
    corr[5:8] = np.nan
    corr[:, :10] = np.nan                                         # candidates without enough overlap
    path = continuous_shift_path(corr, cand, jump_penalty=0.15)
    assert np.allclose(path, 0.5, atol=0.11)
