"""Optical-flow motion model of the reference segmentation (motion_model='flow') on synthetic, non-rigidly deformed
blob fields (no cluster data needed): a field that bends within the size of a tile, which rigid tiles cannot follow."""
import numpy as np
import pytest
from scipy import ndimage

from wbfm.utils.segmentation.util import utils_reference_segmentation_flow as F
from wbfm.utils.segmentation.util.utils_reference_segmentation import (TileGrid, active_tiles_2d,
                                                                       estimate_tile_motion, interpolate_shift_at)

NY, NX = 256, 384


def _bend(points_yx, amp):
    """True displacement d (n, 2) of reference points: volume(r + d(r)) = reference(r). The x displacement changes
    sign every 96 px in y (an S-bend within one tile), plus a compression in y towards the middle."""
    y, x = points_yx[:, 0], points_yx[:, 1]
    dx = amp * np.sin(2 * np.pi * y / 192.0)
    dy = -0.25 * amp * np.sin(np.pi * (x - NX / 2) / NX)
    return np.stack([dy, dx], -1)


def _render2d(pos, amp_i, shape=(NY, NX), sigma=2.0):
    img = np.zeros(shape, np.float32)
    for (y, x), a in zip(pos, amp_i):
        y0, x0 = int(np.floor(y)), int(np.floor(x))
        fy, fx = y - y0, x - x0
        for dy, dx, w in ((0, 0, (1 - fy) * (1 - fx)), (1, 0, fy * (1 - fx)), (0, 1, (1 - fy) * fx), (1, 1, fy * fx)):
            if 0 <= y0 + dy < shape[0] and 0 <= x0 + dx < shape[1]:
                img[y0 + dy, x0 + dx] += a * w
    return ndimage.gaussian_filter(img, sigma) * 60


def _blobs(n=450, seed=0, margin=12):
    rng = np.random.default_rng(seed)
    pos = np.stack([rng.uniform(margin, NY - margin, n), rng.uniform(margin, NX - margin, n)], -1)
    return pos, rng.uniform(500, 1500, n), rng


def _bent_mips(n_t=60, max_amp=14.0, seed=0):
    pos, amp_i, rng = _blobs(seed=seed)
    mips = []
    for t in range(n_t):
        a = max_amp * t / (n_t - 1)
        frame = _render2d(pos + _bend(pos, a), amp_i * (1 + 0.2 * rng.uniform(-1, 1, len(pos))))
        mips.append(frame + 100 + rng.normal(0, 3, frame.shape))
    return np.stack(mips).astype(np.float32), pos


def test_compose_and_warp_conventions():
    rng = np.random.default_rng(1)
    img = ndimage.gaussian_filter(rng.normal(0, 1, (64, 64)), 3).astype(np.float32)
    f1 = np.zeros((2, 64, 64), np.float32)
    f1[0] = 2.0      # content 2 px further down: img2(r + (2, 0)) = img(r)
    f2 = np.zeros_like(f1)
    f2[1] = -3.0
    c = F.compose_flows(f1, f2)
    np.testing.assert_allclose(c[:, 10:-10, 10:-10], np.broadcast_to(np.array([2.0, -3.0])[:, None, None],
                                                                     (2, 44, 44)))
    moved = ndimage.shift(img, (2, 0), order=1)       # moved(r + 2) = img(r)
    np.testing.assert_allclose(F.warp2d(moved, f1)[5:-5, 5:-5], img[5:-5, 5:-5], atol=1e-4)
    # sample_flow and volume_flow interpolation
    np.testing.assert_allclose(F.sample_flow(c, np.array([[30.5, 20.25]])), [[2.0, -3.0]], atol=1e-5)
    wf = np.stack([np.zeros((2, 4, 4)), np.ones((2, 4, 4)) * 5]).astype(np.float32)
    np.testing.assert_allclose(F.volume_flow(wf, np.array([0, 5]), 5, 4.5)[0, 0, 0], 2.5)
    np.testing.assert_allclose(F.volume_flow(wf, np.array([0, 5]), 5, 0)[0, 0, 0], 0)
    np.testing.assert_allclose(F.volume_flow(wf, np.array([0, 5]), 5, 9)[0, 0, 0], 5)


def test_window_slice_covers_the_interpolation():
    starts = np.arange(0, 100, 5)
    wf = np.arange(len(starts), dtype=np.float32)[:, None, None, None] * np.ones((1, 2, 3, 3), np.float32)
    for a, b in [(0, 10), (13, 37), (50, 100), (97, 100)]:
        sl = F._window_slice(starts, 5, a, b)
        for t in range(a, b):
            np.testing.assert_allclose(F.volume_flow(wf[sl], starts[sl], 5, t), F.volume_flow(wf, starts, 5, t))


def test_flow_follows_a_bend_that_tiles_cannot():
    mips, pos = _bent_mips()
    grid = TileGrid((1, NY, NX), size=128, stride=64)
    active = active_tiles_2d(mips[:10].mean(0), grid, border=0)
    assert active.sum() >= 8
    inner = np.all((pos > 20) & (pos < np.array([NY, NX]) - 20), axis=1)
    pts = pos[inner]
    ws, wq, starts, vs, vq, vr, offsets, mips_c, flows = F.estimate_flow_motion(mips, grid, active, window=5)
    k = len(starts) - 1
    t_mid = starts[k] + 2
    truth = _bend(pts, 14.0 * t_mid / (len(mips) - 1))
    err_flow = np.linalg.norm(F.sample_flow(flows[k], pts) - truth, axis=1)
    # the tile model on the same MIPs
    tws, twq, tstarts, tvs, tvq, *_ = estimate_tile_motion(mips, grid, active, window=5)
    s_k = np.where(active[:, None], tws[k], np.nan)
    pred, _ = interpolate_shift_at(pts, grid.centers, s_k, np.where(active, 1.0, np.nan))
    err_tiles = np.linalg.norm(pred - truth, axis=1)
    assert np.median(np.linalg.norm(truth, axis=1)) > 7        # a large deformation
    assert np.median(err_flow) < 0.7 and np.mean(err_flow < 1.5) > 0.9
    assert np.median(err_tiles) > 2.0 and np.median(err_tiles) > 3 * np.median(err_flow)
    # per-volume quality of a smooth deformation stays high (no twitch)
    assert np.nanmedian(vq[:, active]) > 0.9
    assert ws.shape == (len(starts), len(grid.tiles), 2) and vs.shape == (len(mips), len(grid.tiles), 2)


def test_flow_quality_flags_a_twitch():
    mips, _ = _bent_mips(max_amp=4.0, seed=2)
    mips[23] = np.roll(mips[23], 6, axis=1)            # one volume jumps on its own (not a global move)
    grid = TileGrid((1, NY, NX), size=128, stride=64)
    active = active_tiles_2d(mips[:10].mean(0), grid, border=0)
    _, _, _, _, vq, vr, offsets, _, _ = F.estimate_flow_motion(mips, grid, active, window=5)
    assert np.all(offsets == 0)
    bad = (vq < 0.9) | (np.linalg.norm(vr, axis=2) > 1.5)
    assert bad[23, active].mean() > 0.8
    assert bad[np.r_[0:20, 26:60]][:, active].mean() < 0.05


NZ = 10


def _bent_video(n_t=40, max_amp=12.0, seed=0):
    """3D blobs (neurons on planes 3-6), deformed in xy as _bend; returns (video (n_t, z, y, x), blob positions
    (n, 3) in the first volume, their displacement per volume (n_t, n, 2))."""
    pos2, amp_i, rng = _blobs(n=300, seed=seed, margin=16)
    zs = rng.integers(3, NZ - 3, len(pos2))
    vols, disp = [], []
    for t in range(n_t):
        d = _bend(pos2, max_amp * t / (n_t - 1))
        disp.append(d)
        v = np.zeros((NZ, NY, NX), np.float32)
        for z in range(NZ):
            sel = zs == z
            if sel.any():
                v[z] = _render2d((pos2 + d)[sel], amp_i[sel] * (1 + 0.2 * rng.uniform(-1, 1, sel.sum())))
        v = ndimage.gaussian_filter(v, (0.7, 0, 0)) + 100 + rng.normal(0, 3, v.shape)
        vols.append(v)
    return np.stack(vols), np.column_stack([zs, pos2]), np.stack(disp)


@pytest.fixture
def fake_stardist(monkeypatch):
    from wbfm.utils.segmentation.util import utils_model, utils_pipeline
    monkeypatch.setattr(utils_pipeline, 'initialize_stardist_model', lambda *a, **k: None)
    monkeypatch.setattr(utils_model, 'segment_with_stardist_3d',
                        lambda vol, model: ndimage.label(vol > np.percentile(vol, 99.0))[0])
    monkeypatch.setattr(utils_pipeline, 'perform_post_processing_3d', lambda masks, *a, **k: masks)


def _placement_error(out, pos3, disp, n_t):
    """Per mask: distance of its propagated centroid in the last volume from the blob it covers in the first volume,
    moved by the true displacement."""
    import zarr
    from skimage.measure import regionprops
    ms = np.load(out / 'mask_shifts.npz')
    masks_ref = np.load(out / 'masks_ref.npy')
    last = np.asarray(zarr.open(str(out / 'propagated_masks.zarr'), mode='r')[n_t - 1])
    errs = []
    for p in regionprops(masks_ref):
        c = np.array(p.centroid[1:])
        i = np.argmin(np.linalg.norm(pos3[:, 1:] - c, axis=1))
        if np.linalg.norm(pos3[i, 1:] - c) > 2:      # the mask is not one blob (merged neighbours)
            continue
        where = np.argwhere(last == p.label)
        if len(where) == 0:
            errs.append(np.inf)
            continue
        errs.append(np.linalg.norm(where[:, 1:].mean(0) - (pos3[i, 1:] + disp[-1, i])))
    return np.array(errs), ms


def test_flow_pipeline_keeps_masks_on_bent_blobs(tmp_path, fake_stardist):
    import zarr
    from wbfm.utils.segmentation.util.utils_reference_segmentation import run_reference_segmentation
    n_t = 40
    vols, pos3, disp = _bent_video(n_t=n_t)
    video = str(tmp_path / 'video.zarr')
    z = zarr.open(video, mode='w', shape=vols.shape, chunks=(1,) + vols.shape[1:], dtype=np.uint16)
    z[:] = vols.astype(np.uint16)
    res = {}
    for model in ('flow', 'tiles'):
        out = tmp_path / model
        run_reference_segmentation(video, 0, n_t, out, n_workers=2, motion_model=model, track_z=False,
                                   max_objects=1000)
        res[model] = _placement_error(out, pos3, disp, n_t)
    err_flow, ms = res['flow']
    err_tiles, _ = res['tiles']
    assert len(err_flow) > 50
    assert np.median(err_flow) < 1.0 and np.mean(err_flow < 2) > 0.85
    assert np.median(err_tiles) > 2.0
    # the masks pass the quality gate in (nearly) every volume
    assert ms['ok'].mean() > 0.9
    assert (tmp_path / 'flow' / 'flow.npz').exists()
    assert str(np.load(tmp_path / 'flow' / 'motion.npz')['motion_model']) == 'flow'


def test_flow_with_epochs_is_refused(tmp_path):
    from wbfm.utils.segmentation.util.utils_reference_segmentation import run_reference_segmentation
    with pytest.raises(NotImplementedError):
        run_reference_segmentation('unused', 0, 10, tmp_path, motion_model='flow', epoch_volumes=200)
    with pytest.raises(ValueError):
        run_reference_segmentation('unused', 0, 10, tmp_path, motion_model='affine')
