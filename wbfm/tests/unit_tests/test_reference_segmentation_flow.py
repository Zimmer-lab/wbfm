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
    ws, wq, starts, vs, vq, vr, offsets, mips_c, flows, _ = F.estimate_flow_motion(mips, grid, active, window=5)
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
    _, _, _, _, vq, vr, offsets, _, _, _ = F.estimate_flow_motion(mips, grid, active, window=5)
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


def _placement_error(out, pos3, disp, n_t, ref_volume: int = 0):
    """Per mask: distance of its propagated centroid in the last volume from the blob it covers in the reference
    (the frame of volume ref_volume), moved by the true displacement."""
    import zarr
    from skimage.measure import regionprops
    ms = np.load(out / 'mask_shifts.npz')
    masks_ref = np.load(out / 'masks_ref.npy')
    last = np.asarray(zarr.open(str(out / 'propagated_masks.zarr'), mode='r')[n_t - 1])
    errs = []
    for p in regionprops(masks_ref):
        c = np.array(p.centroid[1:])
        ref_pos = pos3[:, 1:] + disp[ref_volume]
        i = np.argmin(np.linalg.norm(ref_pos - c, axis=1))
        if np.linalg.norm(ref_pos[i] - c) > 2:      # the mask is not one blob (merged neighbours)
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


def test_slab_bounds_and_plane_fields():
    assert F.slab_bounds(24, 6) == [(0, 7), (3, 10), (7, 14), (10, 17), (14, 21), (17, 24)]
    assert F.slab_bounds(12, 1) == [(0, 12)]
    slabs = [(0, 4), (4, 8)]                  # centres 1.5 and 5.5
    sf = np.stack([np.zeros((2, 3, 3)), np.ones((2, 3, 3)) * 4]).astype(np.float32)
    pf = F.plane_fields(sf, slabs, 8)
    np.testing.assert_allclose(pf[:, 0, 0, 0], [0, 0, 0.5, 1.5, 2.5, 3.5, 4, 4])
    # per-plane warp: each plane moved by its own field
    vol = np.zeros((2, 16, 16), np.float32)
    vol[0, 8, 6] = vol[1, 8, 10] = 1
    f = np.zeros((2, 2, 16, 16), np.float32)
    f[0, 1] = -2                                 # plane 0: content 2 px to the left (vol(r - 2) = ref(r))
    f[1, 1] = 2
    w, valid = F.warp_volume(vol, f)
    assert w[0, 8, 8] == 1 and w[1, 8, 8] == 1 and valid.shape == (2, 16, 16)


def _layered_video(n_t=40, amp=6.0, seed=3, nz=12, n=200):
    """Two layers of neurons (planes 1-3 and 8-10), each neuron of the bright top layer right above one of the bottom
    layer (as in the MIP of a dense ganglion), sliding in opposite x directions (a roll of the worm): one MIP flow
    cannot follow both, a flow per slab of planes can."""
    pos_top, amp_top, rng = _blobs(n=n, seed=seed, margin=24)
    pos2 = np.concatenate([pos_top, pos_top + rng.uniform(-1.5, 1.5, pos_top.shape)])
    amp_i = np.concatenate([2 * amp_top, amp_top])
    top = np.arange(2 * n) < n
    zs = np.where(top, rng.integers(1, 4, len(pos2)), rng.integers(8, 11, len(pos2)))
    vols, disp = [], []
    for t in range(n_t):
        d = np.zeros((len(pos2), 2))
        d[:, 1] = np.where(top, 1, -1) * amp * t / (n_t - 1)
        disp.append(d)
        v = np.zeros((nz, NY, NX), np.float32)
        for z in range(nz):
            sel = zs == z
            if sel.any():
                v[z] = _render2d((pos2 + d)[sel], amp_i[sel] * (1 + 0.2 * rng.uniform(-1, 1, sel.sum())))
        vols.append(ndimage.gaussian_filter(v, (0.7, 0, 0)) + 100 + rng.normal(0, 3, v.shape))
    return np.stack(vols), np.column_stack([zs, pos2]), np.stack(disp)


def test_slab_flows_follow_layers_moving_apart(tmp_path, fake_stardist):
    import zarr
    from wbfm.utils.segmentation.util.utils_reference_segmentation import run_reference_segmentation
    n_t = 40
    vols, pos3, disp = _layered_video(n_t=n_t)
    video = str(tmp_path / 'video.zarr')
    z = zarr.open(video, mode='w', shape=vols.shape, chunks=(1,) + vols.shape[1:], dtype=np.uint16)
    z[:] = vols.astype(np.uint16)
    res = {}
    for n_slabs in (4, 0):
        out = tmp_path / f'slabs{n_slabs}'
        run_reference_segmentation(video, 0, n_t, out, n_workers=2, motion_model='flow', flow_slabs=n_slabs,
                                   track_z=False, max_objects=1000)
        res[n_slabs] = _placement_error(out, pos3, disp, n_t)[0]
    # masks that are one neuron and end on it (< 2 px): with one MIP flow the reference is blurred where the layers
    # separate (fewer single-neuron masks), and fewer of those follow their layer
    n_good = {k: int(np.sum(v < 2)) for k, v in res.items()}
    assert n_good[4] > 200 and np.mean(res[4] < 2) > 0.85
    assert n_good[4] > 1.5 * n_good[0]
    assert np.load(tmp_path / 'slabs4' / 'flow.npz')['slab_flows'].shape[1] == 4


def test_anchor_window():
    assert F.anchor_window(20, 'start') == 0 and F.anchor_window(20, 'middle') == 9
    assert F.anchor_window(21, 'middle') == 10 and F.anchor_window(1, 'middle') == 0 and F.anchor_window(5, 3) == 3
    with pytest.raises(ValueError):
        F.anchor_window(5, 7)


def test_middle_anchored_flows_are_relative_to_the_middle_window():
    """Chained forward and backward from the middle window: zero there, the bend relative to the middle elsewhere, and
    the slab flows in the same frame."""
    n_t = 60
    mips, pos = _bent_mips(n_t=n_t)
    inner = np.all((pos > 20) & (pos < np.array([NY, NX]) - 20), axis=1)
    pts = pos[inner]
    flows, starts = F.chained_window_flows(mips, 5, anchor='middle')
    a = F.anchor_window(len(starts), 'middle')
    assert np.abs(flows[a]).max() == 0
    amp = lambda k: 14.0 * (starts[k] + 2) / (n_t - 1)
    # reference frame = window a: the true field of window k is that of the bend at amp(k) seen from the points
    # moved to window a
    pts_a = pts + _bend(pts, amp(a))
    for k in (0, len(starts) - 1):
        truth = _bend(pts, amp(k)) - _bend(pts, amp(a))
        err = np.linalg.norm(F.sample_flow(flows[k], pts_a) - truth, axis=1)
        assert np.median(err) < 0.7 and np.mean(err < 1.5) > 0.9, (k, np.median(err))
    # anchor 0 gives the previous behaviour
    f0, _ = F.chained_window_flows(mips, 5)
    assert np.abs(f0[0]).max() == 0
    sl = F.chained_slab_flows(F.window_means(mips, 5)[0][:, None], anchor='middle')
    np.testing.assert_allclose(sl[:, 0].astype(np.float32), flows, atol=0.05)


def test_tree_chain_skips_a_twitch_window():
    """A window after the anchor is a twitch (blurred beyond recognition, with a few bright spots of its own): chained
    along time, every later window
    inherits its error; along the similarity tree (window_tree) and with the direct match to the anchor
    (refine_to_anchor), the windows after it are as accurate as without the twitch."""
    n_t = 60
    mips, pos = _bent_mips(n_t=n_t)
    inner = np.all((pos > 30) & (pos < np.array([NY, NX]) - 30), axis=1)
    pts = pos[inner]
    starts = np.arange(0, n_t, 5)
    a = F.anchor_window(len(starts), 'middle')
    bad = a + 2
    tw = mips.copy()
    rng = np.random.default_rng(3)
    spots = np.zeros_like(mips[0])
    spots[rng.integers(0, NY, 40), rng.integers(0, NX, 40)] = 3000
    for t in range(starts[bad], starts[bad] + 5):
        tw[t] = ndimage.gaussian_filter(mips[t], 8) + ndimage.gaussian_filter(spots, 2)
    amp = lambda k: 14.0 * (starts[k] + 2) / (n_t - 1)
    pts_a = pts + _bend(pts, amp(a))
    k = len(starts) - 1
    truth = _bend(pts, amp(k)) - _bend(pts, amp(a))
    err = lambda fl: np.median(np.linalg.norm(F.sample_flow(fl[k], pts_a) - truth, axis=1))
    order, parent = F.window_tree([F.flow_input(w) for w in F.window_means(tw, 5)[0]], a)
    assert order[0] == a and bad not in parent[order[1:]], "the twitch window must be a leaf"
    e_time = err(F.chained_window_flows(tw, 5, anchor='middle')[0])
    e_tree = err(F.chained_window_flows(tw, 5, anchor='middle', chain='tree', refine=True)[0])
    assert e_time > 1.0 and e_tree < 0.7, (e_time, e_tree)
    # slab flows follow the same tree
    sl = F.chained_slab_flows(F.window_means(tw, 5)[0][:, None], anchor='middle', chain='tree', refine=True)
    assert err(sl[:, 0].astype(np.float32)) < 0.7


def test_middle_anchor_in_the_pipeline(tmp_path, fake_stardist):
    import zarr
    from wbfm.utils.segmentation.util.utils_reference_segmentation import run_reference_segmentation
    n_t = 40
    vols, pos3, disp = _bent_video(n_t=n_t)
    video = str(tmp_path / 'video.zarr')
    z = zarr.open(video, mode='w', shape=vols.shape, chunks=(1,) + vols.shape[1:], dtype=np.uint16)
    z[:] = vols.astype(np.uint16)
    out = tmp_path / 'middle'
    run_reference_segmentation(video, 0, n_t, out, n_workers=2, motion_model='flow', track_z=False,
                               max_objects=1000, anchor='middle')
    ref_volume = 5 * F.anchor_window(n_t // 5, 'middle') + 2       # the centre of the anchor window
    err, ms = _placement_error(out, pos3, disp, n_t, ref_volume=ref_volume)
    assert len(err) > 50 and np.median(err) < 1.0 and np.mean(err < 2) > 0.85
    assert ms['ok'].mean() > 0.9
    assert str(np.load(out / 'motion.npz')['anchor']) == 'middle'
    # max projection check written by the flow model: the corrected mean as sharp as the middle volumes, the
    # uncorrected one blurred by the bend
    mp = np.load(out / 'maxproj.npz')
    assert mp['corrected_med'] > 0.85 and mp['raw_med'] < mp['corrected_med']
    assert mp['corrected'].shape == vols.shape[2:] and list(mp['middle_range']) == [10, 30]
    assert mp['single_med'] > 0.85 and mp['floor_med'] > 0.9 and mp['ratio_single'].ndim == 2
    # the reference is in the frame of the middle: the masks barely move there, and move both ways from it
    sh = np.linalg.norm(ms['shifts'], axis=2)
    assert np.median(sh[n_t // 2]) < 1.0 and np.median(sh[0]) > 2.0 and np.median(sh[-1]) > 2.0
    with pytest.raises(NotImplementedError):
        run_reference_segmentation(video, 0, n_t, tmp_path / 'x', motion_model='tiles', anchor='middle')
    with pytest.raises(ValueError):
        run_reference_segmentation(video, 0, n_t, tmp_path / 'x', motion_model='flow', anchor='end')


@pytest.mark.parametrize('max_step', [0.3, 100.0])
def test_adaptive_time_resolution_in_the_pipeline(tmp_path, fake_stardist, max_step):
    """flow_adaptive_step: nodes of single volumes where the field moves (low threshold: all of them), windows elsewhere
    (high threshold: all but the anchor block); per-volume fields afterwards (window 1), masks placed as accurately,
    and the reference frame is the middle volume."""
    import zarr
    from wbfm.utils.segmentation.util.utils_reference_segmentation import run_reference_segmentation
    n_t = 40
    vols, pos3, disp = _bent_video(n_t=n_t)
    video = str(tmp_path / 'video.zarr')
    z = zarr.open(video, mode='w', shape=vols.shape, chunks=(1,) + vols.shape[1:], dtype=np.uint16)
    z[:] = vols.astype(np.uint16)
    out = tmp_path / 'adaptive'
    run_reference_segmentation(video, 0, n_t, out, n_workers=2, motion_model='flow', track_z=True, max_objects=1000,
                               anchor='middle', flow_adaptive_step=max_step)
    err, ms = _placement_error(out, pos3, disp, n_t, ref_volume=(n_t - 1) // 2)
    assert len(err) > 50 and np.median(err) < 1.0 and np.mean(err < 2) > 0.85, np.median(err)
    fl = np.load(out / 'flow.npz')
    assert int(fl['window']) == 1 and len(fl['window_starts']) == n_t
    assert np.abs(fl['slab_flows'][(n_t - 1) // 2].astype(np.float32)).max() == 0
    # the z model stays on 5-volume windows (its template and jump penalty are tuned for them)
    mo = np.load(out / 'motion.npz')
    assert mo['z_window_shifts'].shape[0] == -(-n_t // 5) and mo['z_shifts'].shape[0] == n_t
    assert int(mo['z_window']) == 5 and len(mo['z_window_starts']) == mo['z_window_shifts'].shape[0]
    nodes = F.adaptive_nodes(F.window_means(vols.max(1), 1)[0], max_step, block=5)
    assert len(nodes) == (n_t if max_step < 1 else n_t // 5 + 4)


def test_residual_slab_flows_follow_the_common_field():
    """With one slab equal to the MIP, the residual slab field is the common field (the residual ~ 0); a slab whose
    content is shifted by 2 px relative to the MIP gets that 2 px on top of the common field."""
    n_t = 30
    mips, pos = _bent_mips(n_t=n_t)
    flows, starts = F.chained_window_flows(mips, 5, anchor='middle', chain='tree', refine=True)
    wm = F.window_means(mips, 5)[0]
    shifted = np.stack([ndimage.shift(w, (0, 2), order=1, mode='nearest') for w in wm])
    sl = F.residual_slab_flows(np.stack([wm, shifted], 1), flows, anchor='middle').astype(np.float32)
    inner = (slice(30, -30), slice(30, -30))
    assert np.median(np.abs(sl[:, 0][(...,) + inner] - flows[(...,) + inner])) < 0.1
    # the shifted slab: shifted(r + f(r)) ~ shifted_anchor(r) holds for the same f (both shifted alike)
    assert np.median(np.abs(sl[:, 1][(...,) + inner] - flows[(...,) + inner])) < 0.3


@pytest.mark.parametrize('adaptive', [None, 0.3])
def test_residual_slab_mode_in_the_pipeline(tmp_path, fake_stardist, adaptive):
    import zarr
    from wbfm.utils.segmentation.util.utils_reference_segmentation import run_reference_segmentation
    n_t = 40
    vols, pos3, disp = _bent_video(n_t=n_t)
    video = str(tmp_path / 'video.zarr')
    z = zarr.open(video, mode='w', shape=vols.shape, chunks=(1,) + vols.shape[1:], dtype=np.uint16)
    z[:] = vols.astype(np.uint16)
    out = tmp_path / 'res'
    run_reference_segmentation(video, 0, n_t, out, n_workers=2, motion_model='flow', track_z=True, max_objects=1000,
                               anchor='middle', flow_chain='tree', flow_refine=True, flow_adaptive_step=adaptive,
                               flow_slab_mode='residual', flow_z_interp='nearest')
    ref_volume = (n_t - 1) // 2 if adaptive else 5 * F.anchor_window(n_t // 5, 'middle') + 2
    err, ms = _placement_error(out, pos3, disp, n_t, ref_volume=ref_volume)
    assert len(err) > 50 and np.median(err) < 1.0 and np.mean(err < 2) > 0.85, np.median(err)


@pytest.mark.parametrize('adaptive', [None, 0.3])
def test_volume_quality_flags_a_smeared_volume(adaptive):
    """A volume smeared by motion during its acquisition (blurred along x) in a bending worm: lower per-volume
    quality there, high elsewhere; also with per-volume fields (adaptive), where quality was exactly 1 everywhere
    before (the volume was compared with itself). With its own field the smeared volume is partly fitted (0.91 vs
    0.998; the window model: < 0.8)."""
    mips, _ = _bent_mips(n_t=40, max_amp=6.0)
    t_bad = 23
    mips[t_bad] = ndimage.uniform_filter1d(mips[t_bad], 15, axis=1)
    grid = TileGrid((1, NY, NX), size=128, stride=64)
    active = active_tiles_2d(mips[:10].mean(0), grid, border=0)
    _, _, _, _, vq, _, _, _, _, nodes = F.estimate_flow_motion(mips, grid, active, window=5, anchor='middle',
                                                               chain='tree', refine=True, adaptive_step=adaptive)
    assert (nodes is not None) == (adaptive is not None)
    q = np.nanmedian(vq[:, active], axis=1)
    others = np.delete(q, [t_bad])
    assert np.median(others) > 0.95 and np.percentile(others, 5) > q[t_bad] + 0.05, (q[t_bad], others)
    if adaptive is None:
        assert q[t_bad] < 0.8, q[t_bad]


def test_dense_z_field_matches_the_tile_interpolation_at_every_pixel():
    """The dense z field (reference) must equal z_shifts_at (masks) at the pixels, also at the far edge: the coarse
    grid was upsampled with ndimage.zoom, which moved the field by up to ~15 px there."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation_flow import dense_z_field
    from wbfm.utils.segmentation.util.utils_reference_segmentation import z_shifts_at
    for shape in [(512, 512), (650, 900)]:
        cy, cx = np.meshgrid(np.arange(64, shape[0], 64), np.arange(64, shape[1], 64), indexing='ij')
        centers = np.stack([cy.ravel(), cx.ravel()], 1).astype(float)
        z = (0.8 * np.sin(centers[:, 0] / 150) + 0.5 * np.cos(centers[:, 1] / 200)).astype(np.float32)   # smooth, as real
        dense = dense_z_field(z, centers, shape)
        yy, xx = np.meshgrid(np.arange(0, shape[0], 7), np.arange(0, shape[1], 7), indexing='ij')
        pts = np.stack([yy.ravel(), xx.ravel()], 1).astype(float)
        exact = z_shifts_at(pts, z[None], centers)[0]
        err = np.abs(dense[yy, xx].ravel() - exact)
        # bilinear between 16 px grid points: p99 ~0.035 planes; the zoom misplacement gave 0.14 - 0.15
        assert dense.shape == shape
        assert np.percentile(err, 99) < 0.06, np.percentile(err, 99)


def test_dense_shift_field_samples_the_grid_at_the_pixels():
    from wbfm.utils.segmentation.util.utils_reference_segmentation_flow import upsample_grid
    v = np.add.outer(np.arange(10.0), 10 * np.arange(13.0))       # linear: v(i, j) = i + 10 j at pixel (16 i, 16 j)
    up = upsample_grid(v, 16, (130, 180))
    yy, xx = np.mgrid[0:130, 0:180]
    assert np.allclose(up, yy / 16 + 10 * xx / 16, atol=1e-4)


def test_dense_shift_field_matches_the_tile_interpolation_at_every_pixel():
    """dense_shift_field (tile motion model) = interpolate_shift_at at the pixels (old zoom: p99 ~0.31 px; now ~0.09)."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation import dense_shift_field, interpolate_shift_at
    shape = (650, 900)
    cy, cx = np.meshgrid(np.arange(64, shape[0], 64), np.arange(64, shape[1], 64), indexing='ij')
    centers = np.stack([cy.ravel(), cx.ravel()], 1).astype(float)
    s = np.stack([3 * np.sin(centers[:, 0] / 150), 2 * np.cos(centers[:, 1] / 200)], 1)
    active = np.ones(len(centers), bool)
    dense = dense_shift_field(s, centers, active, shape)
    yy, xx = np.meshgrid(np.arange(0, shape[0], 7), np.arange(0, shape[1], 7), indexing='ij')
    pts = np.stack([yy.ravel(), xx.ravel()], 1).astype(float)
    exact, _ = interpolate_shift_at(pts, centers, s, np.ones(len(centers)), power=4.0)
    err = np.abs(np.stack([dense[c][yy, xx].ravel() for c in range(2)], 1) - exact)
    assert np.percentile(err, 99) < 0.15, np.percentile(err, 99)
