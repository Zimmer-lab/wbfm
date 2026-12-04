"""Tile tracking of the reference segmentation on synthetic MIPs (no cluster data needed)."""
import numpy as np
from scipy import ndimage

from wbfm.utils.segmentation.util.utils_reference_segmentation import TileGrid, active_tiles_2d, track_tiles, \
    global_offsets_per_volume, estimate_tile_motion, refine_per_volume, twitch_flags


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


def _mips_with_jump_in_window(jump_at=32, jump_y=25, brightness_after=1.5, **kwargs):
    """A whole-field jump in the middle of a window (windows start at multiples of 5), with a brightness step at the
    same time (as in a real recording: the sample moved and got brighter)."""
    mips = _mips_with_jump(jump_at=jump_at, jump_y=jump_y, **kwargs)
    mips[jump_at:] = (mips[jump_at:] - 100) * brightness_after + 100
    return mips


def test_global_offsets_detect_jump_at_the_right_volume():
    mips = _mips_with_jump_in_window()
    g = global_offsets_per_volume(mips)
    np.testing.assert_array_equal(g[:32], 0)
    np.testing.assert_allclose(g[32:, 0], 25, atol=1)
    np.testing.assert_allclose(g[32:, 1], 0, atol=1)


def test_global_offsets_ignore_single_odd_volume_and_no_motion():
    mips = _mips_with_jump(jump_y=0)
    np.testing.assert_array_equal(global_offsets_per_volume(mips), 0)
    # One volume displaced on its own is not a move of the sample
    odd = _mips_with_jump(n_t=60, jump_at=0, jump_y=40)[17]
    mips[17] = odd
    np.testing.assert_array_equal(global_offsets_per_volume(mips), 0)


def test_jump_inside_window_is_followed_per_volume():
    mips = _mips_with_jump_in_window()
    grid = TileGrid(shape=(1,) + mips.shape[1:], size=128, stride=64)
    active = active_tiles_2d(mips[:10].mean(0), grid, border=0)
    ws, wq, starts, vs, vq, vr, offsets, _ = estimate_tile_motion(mips, grid, active, window=5)
    s, q = vs[:, active], vq[:, active]
    # Every volume, including those in the window of the jump, has the right shift and a good match
    np.testing.assert_allclose(np.nanmedian(s[:32, :, 0], axis=1), 0, atol=1)
    np.testing.assert_allclose(np.nanmedian(s[32:, :, 0], axis=1), 25, atol=1)
    assert np.nanmin(np.nanmedian(q, axis=1)) > 0.8
    # ... so no mask is dropped as a twitch around the jump
    cents = grid.centers[active]
    assert not twitch_flags(cents, grid.centers, active, vq, vr).any()


def test_jump_inside_window_without_global_offsets_is_smeared():
    """The failure mode the per-volume offsets fix: window tracking alone spreads the jump over the window."""
    mips = _mips_with_jump_in_window()
    grid = TileGrid(shape=(1,) + mips.shape[1:], size=128, stride=64)
    active = active_tiles_2d(mips[:10].mean(0), grid, border=0)
    ws, wq, starts = track_tiles(mips, grid, active, window=5)
    vs, vq, vr = refine_per_volume(mips, grid, active, ws, starts, window=5)
    s = np.nanmedian(vs[:, active, 0], axis=1)
    assert np.any(np.abs(s[28:36] - np.where(np.arange(28, 36) >= 32, 25, 0)) > 3)


def test_global_offsets_ignore_jump_of_only_part_of_the_field():
    """Two worms in the field, only one of them jumps: not a move of the whole sample."""
    rng = np.random.default_rng(1)
    shape, pad, n_t, jump_at = (384, 384), 80, 40, 22
    big = _blob_image(shape, 400, rng, pad)
    mips = []
    for t in range(n_t):
        frame = big[pad:pad + shape[0], pad:pad + shape[1]].copy()
        if t >= jump_at:
            # the upper ~80% of the field (the larger worm) moves 40 px in x, the rest stays: the whole-image match
            # clearly improves with the shift, but the lower third of the blocks does not move
            frame[:300] = big[pad:pad + 300, pad - 40:pad - 40 + shape[1]]
        mips.append(frame + rng.normal(0, 3, shape))
    mips = np.stack(mips).astype(np.float32)
    np.testing.assert_array_equal(global_offsets_per_volume(mips), 0)


def test_global_offsets_ignore_motion_spread_over_several_volumes():
    """A slide of 10 px per volume over 5 volumes is not one 50 px jump: the motion is not added up over volumes (it is
    left to the tile tracking); at most a single persisting step between two volumes is taken, with its true size."""
    rng = np.random.default_rng(2)
    shape, pad, n_t = (384, 384), 80, 40
    big = _blob_image(shape, 400, rng, pad)
    dys = np.clip(np.arange(n_t) - 19, 0, 5) * 10       # 0 ... 0, 10, 20, 30, 40, 50, 50 ...
    mips = np.stack([big[pad - dy:pad - dy + shape[0], pad:pad + shape[1]] + rng.normal(0, 3, shape)
                     for dy in dys]).astype(np.float32)
    g = global_offsets_per_volume(mips)
    steps = np.diff(g[:, 0])
    changed = np.flatnonzero(steps != 0) + 1
    # every change of the offset is the image's own change between those two volumes (10 px), never the sum
    np.testing.assert_allclose(steps[changed - 1], np.diff(dys)[changed - 1], atol=1)
    assert np.abs(g).max() <= 11


def test_track_tiles_follows_a_large_slide_of_most_of_the_field():
    """A slide of the whole field by more than the per-tile search range, where a part (one block) does not move
    along: the moving tiles follow it (global step searched per tile), the part that stayed keeps its position."""
    rng = np.random.default_rng(3)
    base = ndimage.gaussian_filter(rng.random((256, 512)), 2).astype(np.float32)
    still = ndimage.gaussian_filter(rng.random((256, 512)), 2).astype(np.float32)
    mips = []
    for t in range(20):
        dx = 0 if t < 5 else 60
        img = np.roll(base, dx, axis=1).copy()
        img[:, :128] = still[:, :128]          # a part of the field that does not move
        mips.append(img)
    mips = np.stack(mips)
    grid = TileGrid(shape=(1,) + mips.shape[1:], size=64, stride=64)
    active = np.ones(len(grid.tiles), bool)
    ws, wq, starts = track_tiles(mips, grid, active, window=5)
    cx = grid.centers[:, 1]
    moving = (cx > 150) & (cx < 420)
    assert np.allclose(ws[-1, moving, 1], 60, atol=1.5), ws[-1, moving, 1]
    assert np.allclose(ws[-1, cx < 100, 1], 0, atol=1.5), ws[-1, cx < 100, 1]
    assert np.nanmedian(wq[-1, moving | (cx < 100)]) > 0.8
