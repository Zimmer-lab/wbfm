"""The reference diagnostics must find a known residual shift between two references, and none between equal ones."""
import numpy as np
from scipy import ndimage

from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import tile_residuals


def _blobs(seed=0, shape=(12, 128, 128), n=60):
    rng = np.random.default_rng(seed)
    v = np.zeros(shape, dtype=np.float32)
    for z, y, x in zip(rng.integers(2, shape[0] - 2, n), rng.integers(8, shape[1] - 8, n),
                       rng.integers(8, shape[2] - 8, n)):
        v[z, y, x] = 100
    return ndimage.gaussian_filter(v, (1, 2.5, 2.5)) + 10


def test_known_shift_is_found():
    ref = _blobs()
    moved = ndimage.shift(ref, (0, 3, -2), order=1, mode='nearest')
    tiles = [(0, 128, 0, 128)]
    sh, ncc = tile_residuals(ref, moved, tiles, np.array([True]))
    np.testing.assert_allclose(np.abs(sh[0]), [0, 3, 2], atol=0.3)
    sh0, ncc0 = tile_residuals(ref, ref, tiles, np.array([True]))
    np.testing.assert_allclose(sh0[0], 0, atol=1e-6)
    assert ncc0[0] > 0.999 and ncc[0] < ncc0[0]



def test_maxproj_check_finds_a_blurred_region(tmp_path):
    """The blur map is ~1 where the corrected mean is as sharp as the middle volumes, < 1 where it is blurred
    (motion left in one half), and the uncorrected mean (blurred everywhere) is < 1 everywhere."""
    import pandas as pd
    from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import maxproj_check, \
        save_maxproj_diagnostic
    mid = _blobs(shape=(6, 128, 128), n=120).max(0)
    corrected = mid.copy()
    corrected[:, 64:] = ndimage.gaussian_filter(mid, 2.5)[:, 64:]
    raw = ndimage.gaussian_filter(mid, 2.5)
    c = maxproj_check(corrected, raw, mid, block=16)
    left, right = c['ratio'][:, :4], c['ratio'][:, 4:]
    assert np.nanmedian(left) > 0.95 and np.nanmedian(right) < 0.7
    assert np.nanmedian(c['ratio_raw']) < 0.7 and c['corrected_p10'] < 0.7
    # figure + table from per-run files
    for k in range(2):
        d = tmp_path / f'segment_{k:02d}'
        d.mkdir()
        np.savez(d / 'maxproj.npz', corrected=corrected, raw=raw, middle=mid, start=100 * k, end=100 * k + 150,
                 **maxproj_check(corrected, raw, mid))
    df = save_maxproj_diagnostic(tmp_path, title='test')
    assert len(df) == 2 and (tmp_path / 'diagnostics' / 'maxproj.png').exists()
    assert pd.read_csv(tmp_path / 'diagnostics' / 'maxproj_summary.csv').shape[0] == 2


def test_single_volume_sharpness(tmp_path):
    """Noisy volumes of one still worm: their mean is as sharp as one volume once the noise is removed from the
    measure (ratio ~ 1, as the floor), a blurred mean is not."""
    import zarr
    from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import single_volume_sharpness
    rng = np.random.default_rng(0)
    clean = _blobs(shape=(8, 128, 128), n=150) * 20
    n_t = 30
    video = str(tmp_path / 'v.zarr')
    z = zarr.open(video, mode='w', shape=(n_t,) + clean.shape, chunks=(1,) + clean.shape, dtype=np.float32)
    vols = np.stack([rng.poisson(clean).astype(np.float32) for _ in range(n_t)])
    z[:] = vols
    mean = vols.mean(0)
    s = single_volume_sharpness(video, mean, 15, 0, n_t, n_mean=n_t)
    assert abs(s['single_med'] - 1) < 0.05 and abs(s['floor_med'] - 1) < 0.05, s
    blurred = ndimage.gaussian_filter(mean, (0, 1.0, 1.0))
    sb = single_volume_sharpness(video, blurred, 15, 0, n_t, n_mean=n_t)
    assert sb['single_med'] < 0.85, sb


def test_single_volume_sharpness_with_a_jump_at_the_anchor(tmp_path):
    """A stage jump (20 px) one volume before the anchor: the reference is in the frame of the volumes before it
    (jump offsets removed). Without the offsets the volumes around the anchor do not line up with the reference
    (low ratio); with them, ratio ~ 1 as without a jump."""
    import zarr
    from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import single_volume_sharpness
    rng = np.random.default_rng(1)
    clean = _blobs(shape=(8, 128, 256), n=300) * 20
    n_t, t_jump = 30, 14
    offsets = np.zeros((n_t, 2))
    offsets[t_jump:] = (0, 20)
    video = str(tmp_path / 'v.zarr')
    z = zarr.open(video, mode='w', shape=(n_t,) + clean.shape, chunks=(1,) + clean.shape, dtype=np.float32)
    shifted = ndimage.shift(clean, (0, 0, 20), order=0, mode='nearest')     # vol(r) = clean(r - 20): offset +20
    vols = np.stack([rng.poisson(shifted if t >= t_jump else clean).astype(np.float32) for t in range(n_t)])
    z[:] = vols
    ref = np.stack([rng.poisson(clean).astype(np.float32) for _ in range(n_t)]).mean(0)
    s = single_volume_sharpness(video, ref, 15, 0, n_t, n_mean=n_t, offsets=offsets)
    assert abs(s['single_med'] - 1) < 0.07 and abs(s['floor_med'] - 1) < 0.07, s
    s0 = single_volume_sharpness(video, ref, 15, 0, n_t, n_mean=n_t)
    assert s0['single_p10'] < s['single_p10'] - 0.1, (s0, s)


def test_warp_volume_nearest_plane():
    from wbfm.utils.segmentation.util import utils_reference_segmentation_flow as F
    vol = np.arange(5, dtype=np.float32)[:, None, None] * np.ones((5, 8, 8), np.float32)
    flow = np.zeros((2, 8, 8), np.float32)
    lin, _ = F.warp_volume(vol, flow, np.full((8, 8), 0.3, np.float32))
    near, _ = F.warp_volume(vol, flow, np.full((8, 8), 0.3, np.float32), z_interp='nearest')
    assert np.allclose(lin[1], 1.3) and np.allclose(near[1], 1.0)
    near, _ = F.warp_volume(vol, flow, np.full((8, 8), 0.7, np.float32), z_interp='nearest')
    assert np.allclose(near[1], 2.0) and np.allclose(near[4], 4.0)
