"""Tile tracking of the reference segmentation on synthetic MIPs (no cluster data needed)."""
import numpy as np
from scipy import ndimage

from wbfm.utils.segmentation.util.utils_reference_segmentation import TileGrid, active_tiles_2d, track_tiles


def _blob_image(shape, n_blobs, rng, pad):
    img = np.zeros((shape[0] + 2 * pad, shape[1] + 2 * pad), dtype=np.float32)
    ys = rng.integers(0, img.shape[0], n_blobs)
    xs = rng.integers(0, img.shape[1], n_blobs)
    img[ys, xs] = rng.uniform(500, 1500, n_blobs)
    return ndimage.gaussian_filter(img, 2.5) * 40 + 100


def _mips_with_jump(n_t=60, jump_at=30, jump_y=50, shape=(384, 384), seed=0):
    rng = np.random.default_rng(seed)
    pad = 80
    big = _blob_image(shape, 400, rng, pad)
    mips = []
    for t in range(n_t):
        dy = jump_y if t >= jump_at else 0
        # volume_t(r + s) ~ reference(r) with s = (dy, 0): the content moves by +dy in y
        frame = big[pad - dy:pad - dy + shape[0], pad:pad + shape[1]]
        mips.append(frame + rng.normal(0, 3, shape))
    return np.stack(mips).astype(np.float32)


def test_track_tiles_follows_large_global_jump():
    mips = _mips_with_jump()
    grid = TileGrid(shape=(1,) + mips.shape[1:], size=128, stride=64)
    active = active_tiles_2d(mips[:10].mean(0), grid, border=0)
    assert active.sum() >= 4
    shifts, quality, starts = track_tiles(mips, grid, active, window=5)
    after = starts >= 30
    s = shifts[after][:, active]
    q = quality[after][:, active]
    # Every active tile re-locks after the jump (a quarter-tile per-tile search alone could not follow 50 px)
    assert np.nanmedian(q) > 0.8
    np.testing.assert_allclose(np.nanmedian(s[..., 0]), 50, atol=2)
    np.testing.assert_allclose(np.nanmedian(s[..., 1]), 0, atol=2)


def test_track_tiles_no_motion_stays_at_zero():
    mips = _mips_with_jump(jump_y=0)
    grid = TileGrid(shape=(1,) + mips.shape[1:], size=128, stride=64)
    active = active_tiles_2d(mips[:10].mean(0), grid, border=0)
    shifts, quality, _ = track_tiles(mips, grid, active, window=5)
    assert np.nanmax(np.abs(shifts[:, active])) <= 1
    assert np.nanmedian(quality[:, active]) > 0.9
