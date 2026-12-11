"""
Traces of segment runs measured from the saved shifts (RunPlacement, blend_segment_traces with placement / voxels):
the rounded / per-volume mode reproduces the label videos exactly, sub-pixel placement gives the interpolated sum,
fixed voxels keep the voxel count when neighbours' moved masks overlap, and the offset is subtracted per voxel.
"""
import numpy as np
import pandas as pd
import pytest

from wbfm.utils.segmentation.util.utils_reference_segmentation import place_masks_without_overlap
from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import (
    LABEL_VIDEO_TRACES, RunPlacement, _run_props_one_volume, blend_segment_traces, propagate_shared_masks,
    segment_blend_weights, segment_bounds, stitch_ranges)

SHAPE = (4, 24, 24)


def _blob_masks(rng, n=6):
    """n masks (3 x 3 to 4 x 4 in the plane, 2 planes) at random places, some touching / overlapping each other once
    moved; label i + 1."""
    ref = np.zeros(SHAPE, np.uint16)
    for i in range(n):
        z, y, x = rng.integers(0, 3), rng.integers(1, 19), rng.integers(1, 19)
        h, w = rng.integers(3, 5, 2)
        sl = (slice(z, z + 2), slice(y, y + h), slice(x, x + w))
        ref[sl] = np.where(ref[sl] == 0, i + 1, ref[sl])
    # keep labels 1..k contiguous and present
    labs = np.unique(ref[ref > 0])
    out = np.zeros_like(ref)
    for j, l in enumerate(labs):
        out[ref == l] = j + 1
    return out


def _write_run(d, ref, shifts, shifts_z=None, ok=None, start=0):
    d.mkdir(parents=True, exist_ok=True)
    n_t, n = shifts.shape[:2]
    np.save(d / 'masks_ref_shared.npy', ref)
    np.savez(d / 'mask_shifts.npz', labels=np.arange(1, n + 1), shifts=shifts,
             shifts_z=np.zeros((n_t, n), np.float32) if shifts_z is None else shifts_z,
             ok=np.ones((n_t, n), bool) if ok is None else ok, overlap=np.zeros((n_t, n), bool),
             quality=np.ones((n_t, n), np.float32))
    np.savez(d / 'motion.npz', start=start)


@pytest.mark.parametrize('seed', range(6))
def test_gate_and_voxels_are_the_label_videos(tmp_path, seed):
    """RunPlacement.gate / volume_props('rounded', 'per_volume') == place_masks_without_overlap + its sums."""
    rng = np.random.default_rng(seed)
    ref = _blob_masks(rng)
    n = int(ref.max())
    n_t = 8
    shifts = rng.uniform(-6, 6, (n_t, n, 2))           # large: masks collide and leave the volume
    shifts_z = rng.uniform(-1.4, 1.4, (n_t, n)).astype(np.float32)
    ok = rng.uniform(size=(n_t, n)) > 0.15
    _write_run(tmp_path / 'segment_00', ref, shifts, shifts_z, ok)
    pl = RunPlacement(tmp_path / 'segment_00', 'masks_ref_shared.npy')
    from skimage.measure import regionprops
    coords = [p.coords for p in regionprops(ref)]
    for i in range(n_t):
        vol, dropped, n_vox = place_masks_without_overlap(coords, list(range(1, n + 1)), shifts[i], ok[i], SHAPE,
                                                          shifts_z[i])
        red = rng.uniform(100, 300, SHAPE)
        exp = _run_props_one_volume(vol, red, None, n + 1)
        got = pl.volume_props(i, [red], placement='rounded', voxels='per_volume')
        np.testing.assert_array_equal(got['area'], exp['area'])
        np.testing.assert_allclose(got['red'], exp['red'], rtol=1e-12)
        ok_c = exp['area'] > 0
        np.testing.assert_allclose(got['c'][ok_c], exp['c'][ok_c], rtol=1e-12)
        np.testing.assert_allclose(got['c_red'][ok_c], exp['c_red'][ok_c], rtol=1e-12)
        _, _, kept = pl.gate(i)
        np.testing.assert_array_equal(kept, ok[i] & ~dropped & (n_vox > 0))


def test_subpixel_sum_of_a_known_fractional_shift(tmp_path):
    """On a volume linear in y and x, the sub-pixel sum of a mask moved by (0.3, -0.6) is exactly the sum of the
    values at the moved voxel places; the rounded sum is that of the whole-pixel move."""
    ref = np.zeros(SHAPE, np.uint16)
    ref[1:3, 8:12, 8:11] = 1
    shifts = np.array([[[0.3, -0.6]]])
    _write_run(tmp_path / 's', ref, shifts)
    pl = RunPlacement(tmp_path / 's', 'masks_ref_shared.npy')
    zz, yy, xx = np.meshgrid(*[np.arange(s, dtype=float) for s in SHAPE], indexing='ij')
    vol = 100 + 3 * yy + 7 * xx + 0.5 * zz
    c = np.argwhere(ref == 1).astype(float)
    exp = (100 + 3 * (c[:, 1] + 0.3) + 7 * (c[:, 2] - 0.6) + 0.5 * c[:, 0]).sum()
    got = pl.volume_props(0, [vol], placement='subpixel', voxels='fixed')
    assert got['area'][1] == len(c)
    assert got['red'][1] == pytest.approx(exp, rel=1e-6)
    assert got['c'][1] == pytest.approx(c.mean(0) + [0, 0.3, -0.6])
    r = pl.volume_props(0, [vol], placement='rounded', voxels='fixed')
    assert r['red'][1] == pytest.approx((100 + 3 * c[:, 1] + 7 * (c[:, 2] - 1) + 0.5 * c[:, 0]).sum())


def test_subpixel_sum_is_continuous_where_the_rounding_flips(tmp_path):
    """A blob at a fixed place, the mask's shift crossing 0.5: the rounded sum steps, the sub-pixel one does not."""
    ref = np.zeros(SHAPE, np.uint16)
    ref[1:3, 9:13, 9:13] = 1
    dy = np.linspace(0.40, 0.60, 21)
    shifts = np.stack([dy, np.zeros_like(dy)], 1)[:, None, :]
    _write_run(tmp_path / 's', ref, shifts)
    pl = RunPlacement(tmp_path / 's', 'masks_ref_shared.npy')
    zz, yy, xx = np.meshgrid(*[np.arange(s, dtype=float) for s in SHAPE], indexing='ij')
    vol = 100 + 1000 * np.exp(-((yy - 10.8) ** 2 + (xx - 10.5) ** 2) / 4)
    f = lambda p: np.array([pl.volume_props(i, [vol], placement=p, voxels='fixed')['red'][1] for i in range(21)])
    sub, rnd = f('subpixel'), f('rounded')
    assert np.abs(np.diff(np.log(rnd))).max() > 0.02          # the rounding flip
    assert np.abs(np.diff(np.log(sub))).max() < 0.005         # smooth


def test_fixed_voxels_do_not_flicker_with_neighbours(tmp_path):
    """Two touching masks, the second's shift toggling between 0.4 and 0.6: per volume they overlap in every other
    volume (shared voxels belong to neither), with fixed voxels the counts stay."""
    ref = np.zeros(SHAPE, np.uint16)
    ref[1:3, 8:12, 8:11] = 1
    ref[1:3, 8:12, 11:14] = 2
    n_t = 6
    shifts = np.zeros((n_t, 2, 2))
    shifts[:, 1, 1] = [-0.4, -0.6] * 3
    _write_run(tmp_path / 's', ref, shifts)
    pl = RunPlacement(tmp_path / 's', 'masks_ref_shared.npy')
    vol = np.full(SHAPE, 100.0)
    per = [pl.volume_props(i, [vol], placement='rounded', voxels='per_volume')['area'][1:3] for i in range(n_t)]
    fix = [pl.volume_props(i, [vol], placement='subpixel', voxels='fixed')['area'][1:3] for i in range(n_t)]
    assert len({tuple(a) for a in per}) == 2               # flickers
    assert all(tuple(a) == (24, 24) for a in fix)


def test_edge_voxels_are_left_out_not_replicated(tmp_path):
    ref = np.zeros(SHAPE, np.uint16)
    ref[1:3, 10:14, 0:4] = 1
    _write_run(tmp_path / 's', ref, np.array([[[0.0, -1.5]]]))
    pl = RunPlacement(tmp_path / 's', 'masks_ref_shared.npy')
    vol = np.full(SHAPE, 100.0)
    p = pl.volume_props(0, [vol], placement='subpixel', voxels='fixed')
    assert p['area'][1] == 2 * 4 * 2       # columns at x = 0.5, 1.5 inside; -1.5, -0.5 outside
    assert p['red'][1] == pytest.approx(100 * p['area'][1])


def _two_runs(tmp_path, T=20):
    """Two middle-anchored runs with propagated label videos (propagate_shared_masks), random sub-pixel shifts."""
    rng = np.random.default_rng(3)
    b = segment_bounds(0, T, 10, 10)
    r = stitch_ranges(b, 'middle')
    d = tmp_path / 'refseg'
    names, luts = [], []
    ref = _blob_masks(rng, 5)
    n = int(ref.max())
    for k, (_, _, ra, rb) in enumerate(b):
        sd = d / f'segment_{k:02d}'
        shifts = rng.uniform(-1.5, 1.5, (rb - ra, n, 2)).cumsum(0) * 0.3
        _write_run(sd, ref, shifts, start=ra)
        propagate_shared_masks(sd, ref, ra, rb, T, str(sd / 'masks_shared.zarr'), n_workers=1)
        names.append(f'segment_{k:02d}/masks_shared.zarr')
        luts.append(np.arange(n + 1))
    np.savez(d / 'segments.npz', bounds=np.array(b), ranges=np.array(r), n_total=T, n_global=n,
             **{f'global_of_{k:02d}': l for k, l in enumerate(luts)}, segment_masks=np.array(names),
             blend_traces=True)
    red = rng.uniform(100, 200, (T,) + SHAPE)
    cols = pd.MultiIndex.from_product([[f'neuron_{g:03d}' for g in range(1, n + 1)],
                                       ['area', 'z', 'x', 'y', 'intensity_image', 'label']])
    df = pd.DataFrame(0.0, index=np.arange(T), columns=cols)
    # step 4 measured the stitched label video before blending: each volume from the run of its stitched range
    import zarr
    for k, (ca, cb) in enumerate(r):
        m = zarr.open(str(d / names[k]), mode='r')
        for t in range(ca, cb):
            area = np.bincount(np.asarray(m[t]).ravel(), minlength=n + 1)
            for g in range(1, n + 1):
                df.loc[t, (f'neuron_{g:03d}', 'area')] = float(area[g])
    return d, red, df, b, r, n


def test_rounded_from_shifts_reproduces_the_label_video_blend(tmp_path):
    """blend_segment_traces from the saved shifts (rounded, per volume, all volumes) == the label-video blend in the
    blended volumes, and == the run's label video sums where one run covers the volume."""
    d, red, df, b, r, n = _two_runs(tmp_path)
    old, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=2, **LABEL_VIDEO_TRACES)
    new, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=2, all_volumes=True, **LABEL_VIDEO_TRACES)
    w = segment_blend_weights(b, r, 20)
    both = (w > 0).sum(0) >= 2
    for g in range(1, n + 1):
        for c in ('area', 'intensity_image', 'x', 'y', 'z'):
            np.testing.assert_allclose(new[(f'neuron_{g:03d}', c)].to_numpy()[both],
                                       old[(f'neuron_{g:03d}', c)].to_numpy()[both], rtol=1e-10)
    import zarr
    assert (~both).sum() >= 10
    for t in np.flatnonzero(~both):
        k = int(np.argmax(w[:, t]))     # the one run there
        m = zarr.open(str(d / f'segment_{k:02d}' / 'masks_shared.zarr'), mode='r')
        p = _run_props_one_volume(np.asarray(m[t]), red[t], None, n + 1)
        for g in range(1, n + 1):
            assert new[(f'neuron_{g:03d}', 'intensity_image')].iloc[t] == pytest.approx(p['red'][g] if p['area'][g] else 0)


def test_offset_and_subpixel_options(tmp_path):
    d, red, df, b, r, n = _two_runs(tmp_path)
    a, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=2, placement='subpixel', voxels='fixed')
    o, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=2, placement='subpixel', voxels='fixed',
                                offset=90.0)
    for g in range(1, n + 1):
        f, A = a[(f'neuron_{g:03d}', 'intensity_image')], a[(f'neuron_{g:03d}', 'area')]
        np.testing.assert_allclose(o[(f'neuron_{g:03d}', 'intensity_image')], f - 90.0 * A)
    with pytest.raises(ValueError):
        blend_segment_traces(d, df.copy(), None, red, None, placement='bilinear')


def test_step_4_with_subpixel_traces(tmp_path):
    """Steps 1 and 4 on a synthetic project, then the traces again with the traces config's reference_traces set:
    sub-pixel placement with fixed voxels gives traces close to the rounded ones, with constant voxel counts."""
    from pathlib import Path
    from wbfm.pipeline.traces import full_step_4_make_traces_from_config, extract_traces_using_config
    from wbfm.tests.fixtures.reference_detector import install_synthetic_detector
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.projects.utils_project import safe_cd
    from wbfm.utils.segmentation.util import utils_reference_segmentation as refseg
    mp = pytest.MonkeyPatch()
    install_synthetic_detector(mp)
    try:
        sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=30)
        cfg = ModularProjectConfig(str(sp.project_config_fname))
        prep_cfg = cfg.get_preprocessing_config()
        prep_cfg.config['bounding_boxes_fname'] = None
        prep_cfg.update_self_on_disk()
        seg_cfg = cfg.get_segmentation_config()
        seg_cfg.config['segmentation_type'] = 'reference_propagation'
        seg_cfg.config['reference_segmentation_params'] = dict(segment_volumes=10, segment_overlap=10, anchor='middle',
                                                               motion_model='flow', flow_slabs=0, n_workers=2,
                                                               tile_size=32, tile_stride=16, z_block=4)
        seg_cfg.update_self_on_disk()
        track_cfg = cfg.get_tracking_config()
        Path(track_cfg.resolve_relative_path_from_config('final_3d_tracks_df')).unlink()
        track_cfg.config['final_3d_tracks_df'] = None
        track_cfg.update_self_on_disk()
        cfg = ModularProjectConfig(str(sp.project_config_fname))
        refseg.segment_video_using_reference(cfg.get_preprocessing_config(), cfg.get_segmentation_config(), cfg)
        full_step_4_make_traces_from_config(ModularProjectConfig(str(sp.project_config_fname)))
    finally:
        mp.undo()
    default = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0).red_traces.copy()

    def traces_with(opts):
        p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
        traces_cfg = p.project_config.get_traces_config()
        traces_cfg.config['reference_traces'] = opts
        traces_cfg.update_self_on_disk()
        p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
        with safe_cd(p.project_dir):
            extract_traces_using_config(p)
        return ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0).red_traces.copy()

    old = traces_with(dict(placement='rounded', voxels='per_volume'))
    new = traces_with(dict(placement='subpixel', voxels='fixed'))
    pd.testing.assert_frame_equal(new, default)       # the default (no reference_traces) is sub-pixel / fixed
    F0, F1 = old.xs('intensity_image', axis=1, level=1), new.xs('intensity_image', axis=1, level=1)
    A1 = new.xs('area', axis=1, level=1).round(6)     # crossfaded counts: w a + (1 - w) a = a up to ~1e-15
    both = (F0 > 0) & (F1 > 0)
    assert both.values.mean() > 0.5
    r = (F1[both] / F0[both]).stack()
    assert 0.8 < r.median() < 1.25
    # fixed voxels: the count of a neuron only changes where two runs' shapes (conflicts resolved in each run's
    # reference) are crossfaded, smoothly; never more often than with the per-volume voxels
    A0 = old.xs('area', axis=1, level=1).round(6)
    ch = lambda A: int((A.where(A > 0).diff().abs() > 0).sum().sum())
    assert ch(A1) <= ch(A0)
    cnt = A1.where(A1 > 0).nunique()
    assert (cnt[cnt > 0] == 1).mean() > 0.6
    with pytest.raises(ValueError):
        traces_with(dict(placement='subpixel', bad_option=1))


def test_unsupported_runs_raise_not_implemented(tmp_path):
    """Per-segment shapes or carried masks: NotImplementedError (step 4 then falls back to the label videos unless
    reference_traces was set explicitly)."""
    d, red, df, b, r, n = _two_runs(tmp_path)
    s = dict(np.load(d / 'segments.npz'))
    np.savez(d / 'segments.npz', **dict(s, carried_01=np.zeros((0, 4), np.int64)))
    with pytest.raises(NotImplementedError):
        blend_segment_traces(d, df.copy(), None, red, None, placement='subpixel', voxels='fixed')
    np.savez(d / 'segments.npz', **dict(s, segment_masks=np.array([m.replace('masks_shared', 'masks') for m in s['segment_masks']])))
    with pytest.raises(NotImplementedError):
        blend_segment_traces(d, df.copy(), None, red, None, placement='subpixel', voxels='fixed')


def test_offset_with_the_label_video_mode_has_no_step_at_the_overlap_edges(tmp_path):
    """An offset with rounded / per-volume voxels: every volume is measured (from the saved shifts), so the offset is
    subtracted everywhere, not only in the blended volumes (that stepped the trace at each overlap edge)."""
    d, red, df, b, r, n = _two_runs(tmp_path)
    ref, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=2, all_volumes=True, **LABEL_VIDEO_TRACES)
    o, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=2, offset=90.0, **LABEL_VIDEO_TRACES)
    both = (segment_blend_weights(b, r, 20) > 0).sum(0) >= 2
    assert both.any() and (~both).any()
    for g in range(1, n + 1):
        f, A = ref[(f'neuron_{g:03d}', 'intensity_image')], ref[(f'neuron_{g:03d}', 'area')]
        np.testing.assert_allclose(o[(f'neuron_{g:03d}', 'intensity_image')], f - 90.0 * A)


def test_shared_overlap_volume_runs_raise_not_implemented(tmp_path):
    """Runs with shared_overlap 'volume' (overlaps resolved per moved volume): their voxels are not the reference
    masks', so traces from the shifts raise; 'reference' and old segments.npz without the key work."""
    d, red, df, b, r, n = _two_runs(tmp_path)
    s = dict(np.load(d / 'segments.npz'))
    blend_segment_traces(d, df.copy(), None, red, None, placement='subpixel', voxels='fixed')     # no key
    np.savez(d / 'segments.npz', **dict(s, shared_overlap='reference'))
    blend_segment_traces(d, df.copy(), None, red, None, placement='subpixel', voxels='fixed')
    np.savez(d / 'segments.npz', **dict(s, shared_overlap='volume'))
    with pytest.raises(NotImplementedError):
        blend_segment_traces(d, df.copy(), None, red, None, placement='subpixel', voxels='fixed')
    blend_segment_traces(d, df.copy(), None, red, None, **LABEL_VIDEO_TRACES)   # the label-video blend still works
    np.savez(d / 'segments.npz', **dict(s, shared_overlap='none'))                             # per-segment shapes
    with pytest.raises(NotImplementedError, match='shared mask shapes'):
        blend_segment_traces(d, df.copy(), None, red, None, placement='subpixel', voxels='fixed')


@pytest.mark.parametrize('z0, dz', [(0, -0.3), (2, 0.3)])
def test_subpixel_z_keeps_masks_in_the_first_and_last_plane(tmp_path, z0, dz):
    """subpixel_z with fixed voxels: a continuous z just outside the volume reads the edge plane instead of losing
    the mask's whole plane."""
    ref = np.zeros(SHAPE, np.uint16)
    ref[z0:z0 + 2, 8:12, 8:11] = 1
    _write_run(tmp_path / 's', ref, np.zeros((1, 1, 2)), shifts_z=np.full((1, 1), dz, np.float32))
    pl = RunPlacement(tmp_path / 's', 'masks_ref_shared.npy')
    vol = np.full(SHAPE, 100.0)
    p = pl.volume_props(0, [vol], placement='subpixel', voxels='fixed', subpixel_z=True)
    assert p['area'][1] == 24
    assert p['red'][1] == pytest.approx(2400)


@pytest.mark.parametrize('z0, dz', [(0, -1.4), (2, 1.4)])
def test_subpixel_z_far_outside_drops_the_plane(tmp_path, z0, dz):
    """subpixel_z: a continuous z more than half a plane outside the volume is not clipped (no edge replication):
    the plane drops out, as with the rounded z."""
    ref = np.zeros(SHAPE, np.uint16)
    ref[z0:z0 + 2, 8:12, 8:11] = 1
    _write_run(tmp_path / 's', ref, np.zeros((1, 1, 2)), shifts_z=np.full((1, 1), dz, np.float32))
    pl = RunPlacement(tmp_path / 's', 'masks_ref_shared.npy')
    vol = np.full(SHAPE, 100.0)
    p = pl.volume_props(0, [vol], placement='subpixel', voxels='fixed', subpixel_z=True)
    assert p['area'][1] == 12
    assert p['red'][1] == pytest.approx(1200)


def _fake_project(tmp_path, reference_traces):
    """Just enough of a ProjectData for traces._blend_reference_segment_traces."""
    from types import SimpleNamespace
    import logging
    (tmp_path / 'segments.npz').touch()
    seg = SimpleNamespace(config=dict(segmentation_type='reference_propagation',
                                      reference_segmentation_params=dict(segment_volumes=10)))
    traces = SimpleNamespace(config={} if reference_traces == 'unset' else dict(reference_traces=reference_traces))
    cfg = SimpleNamespace(get_segmentation_config=lambda: seg, get_traces_config=lambda: traces,
                          logger=logging.getLogger('test'))
    return SimpleNamespace(project_config=cfg, is_single_channel=True, red_data=None, green_data=None,
                           final_tracks=None, physical_unit_conversion=SimpleNamespace(z_to_xy_ratio=1.0))


@pytest.fixture
def blend_calls(tmp_path, monkeypatch):
    """traces._blend_reference_segment_traces with blend_segment_traces recorded (and raising NotImplementedError
    for anything but the label-video mode when `fail` is set)."""
    from wbfm.utils.segmentation.util import utils_reference_segmentation as refseg
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segs
    calls, state = [], dict(fail=False)

    def fake(*args, **kw):
        calls.append(kw)
        if state['fail'] and (kw.get('placement', 'rounded') != 'rounded' or kw.get('voxels', 'per_volume') != 'per_volume'):
            raise NotImplementedError('carried masks')
        if 'tables' in state:
            return tuple(df.copy() for df in state['tables'])
        return 'red', 'green'
    monkeypatch.setattr(segs, 'blend_segment_traces', fake)
    monkeypatch.setattr(refseg, 'reference_segmentation_dir', lambda cfg: tmp_path)
    return calls, state


@pytest.mark.parametrize('given, expected', [
    ('unset', dict(placement='subpixel', voxels='fixed', offset='auto')),
    (None, dict(placement='subpixel', voxels='fixed', offset='auto')),
    ({}, dict(placement='subpixel', voxels='fixed', offset='auto')),
    (dict(offset='auto'), dict(placement='subpixel', voxels='fixed', offset='auto')),
    (dict(offset=None), dict(placement='subpixel', voxels='fixed', offset=None)),
    (dict(placement='subpixel'), dict(placement='subpixel', voxels='fixed', offset='auto')),
    (dict(placement='rounded', voxels='per_volume'), dict(placement='rounded', voxels='per_volume', offset='auto')),
])
def test_reference_traces_options_override_the_defaults_one_by_one(tmp_path, blend_calls, given, expected):
    from wbfm.pipeline.traces import _blend_reference_segment_traces
    calls, _ = blend_calls
    assert _blend_reference_segment_traces(_fake_project(tmp_path, given), 'r', 'g', None, 0) == ('red', 'green')
    assert len(calls) == 1
    assert {k: calls[0][k] for k in ('placement', 'voxels', 'subpixel_z', 'offset') if k in calls[0]} == expected


def _stitched_tables():
    cols = pd.MultiIndex.from_product([['neuron_001'], ['area', 'intensity_image']])
    df = pd.DataFrame([[4.0, 1000.0], [0.0, 0.0]], columns=cols)
    return df, df.copy()   # single channel: identical tables


@pytest.mark.parametrize('edge', [True, False], ids=['min_kept', 'max_overlap'])
def test_borrowed_masks_use_recorded_placement_thresholds(tmp_path, edge):
    from wbfm.pipeline.traces import _blend_reference_segment_traces
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import write_run_provenance

    project = _fake_project(tmp_path, dict(offset=None))
    seg = project.project_config.get_segmentation_config()
    seg.project_dir = tmp_path / 'borrower'
    masks = tmp_path / 'owner' / 'masks.zarr'
    seg.config['output_masks'] = str(masks)
    seg.resolve_relative_path = lambda path, **kw: seg.project_dir / path
    seg.resolve_relative_path_from_config = lambda key: seg.config[key]
    d = masks.parent / 'reference_segmentation'
    ref = np.zeros(SHAPE, np.uint16)
    ref[1, 4, :5] = 1
    shifts = [[0., -2.75]]
    if not edge:
        ref[1, 4, 5:10] = 2
        shifts = [[0., 0.], [0., -3.]]
    run = d / 'segment_00'
    _write_run(run, ref, np.array([shifts]))
    write_run_provenance(run, dict(params=dict(min_kept_fraction='0.25', max_overlap_fraction='0.75')))
    np.savez(d / 'segments.npz', bounds=[[0, 1, 0, 1]], ranges=[[0, 1]], n_total=1, n_global=len(shifts),
             global_of_00=np.arange(len(shifts) + 1), segment_masks=['segment_00/masks_shared.zarr'], blend_traces=True)
    # The displayed mask has two voxels. Its rounded sum differs from the edge interpolation / fixed footprint.
    project.red_data = np.broadcast_to(100. + np.arange(SHAPE[-1]), (1,) + SHAPE)
    df = pd.DataFrame({('neuron_001', 'area'): [2.], ('neuron_001', 'intensity_image'): [201.]})

    def trace():
        red, _ = _blend_reference_segment_traces(project, df.copy(), None, ('z', 'x', 'y'), 0)
        return red.loc[0, ('neuron_001', 'intensity_image')]

    expected = 201.5 if edge else 510.
    assert trace() == pytest.approx(expected)
    (run / 'run_params.json').unlink()
    propagate_shared_masks(run, ref, 0, 1, 1, str(run / 'masks_shared.zarr'), n_workers=1,
                           min_kept_fraction=0.25, max_overlap_fraction=0.75)
    assert trace() == pytest.approx(expected)  # no record, and the borrower still has its defaults
    write_run_provenance(run, dict(params={}))
    assert trace() == 201.  # the owner used the step-1 defaults, so only the stitched fallback survives
    (run / 'run_params.json').unlink()
    propagate_shared_masks(run, ref, 0, 1, 1, str(run / 'masks_shared.zarr'), n_workers=1)
    seg.config['reference_segmentation_params'].update(min_kept_fraction=0.25, max_overlap_fraction=0.75)
    assert trace() == 201.  # a permissive borrower cannot revive a mask absent from the saved run



def test_reference_traces_fallback_only_when_nothing_was_set(tmp_path, blend_calls, monkeypatch):
    from wbfm.pipeline.traces import _blend_reference_segment_traces
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segs
    monkeypatch.setattr(segs, 'camera_offset', lambda video: 100.0)
    calls, state = blend_calls
    state['fail'] = True
    state['tables'] = _stitched_tables()
    red, green = _blend_reference_segment_traces(_fake_project(tmp_path, 'unset'), 'r', 'g', None, 0)
    assert len(calls) == 2 and (calls[1]['placement'], calls[1]['voxels']) == ('rounded', 'per_volume')   # label videos
    assert calls[1].get('offset') is None          # the label videos are blended raw ...
    assert red.loc[0, ('neuron_001', 'intensity_image')] == 600.0      # ... and the camera offset subtracted after
    assert red.attrs['subtracted_offset'] == green.attrs['subtracted_offset'] == 100.0
    calls.clear()
    # an explicit offset alone still allows the fallback
    red, _ = _blend_reference_segment_traces(_fake_project(tmp_path, dict(offset=50.0)), 'r', 'g', None, 0)
    assert len(calls) == 2 and red.loc[0, ('neuron_001', 'intensity_image')] == 800.0
    calls.clear()
    with pytest.raises(NotImplementedError):
        _blend_reference_segment_traces(_fake_project(tmp_path, dict(placement='subpixel')), 'r', 'g', None, 0)
    assert len(calls) == 1


@pytest.mark.parametrize('mode', ['crossfade_off', 'single_reference'])
@pytest.mark.parametrize('offset', ['default', None, 75.0])
def test_offset_of_stitched_measurements(tmp_path, blend_calls, monkeypatch, mode, offset):
    """Recordings whose traces are the stitched masks' sums (crossfade: false, a single reference) have the offset
    subtracted too (default: the camera offset), so that all reference recordings are measured alike."""
    from wbfm.pipeline.traces import _blend_reference_segment_traces
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segs
    monkeypatch.setattr(segs, 'camera_offset', lambda video: 100.0)
    calls, _ = blend_calls
    given = dict(placement='rounded', voxels='per_volume', crossfade=False) if mode == 'crossfade_off' else {}
    if offset != 'default':
        given['offset'] = offset
    project = _fake_project(tmp_path, given)
    if mode == 'single_reference':
        project.project_config.get_segmentation_config().config['reference_segmentation_params']['segment_volumes'] = None
    red, green = _blend_reference_segment_traces(project, *_stitched_tables(), None, 0)
    assert not calls
    o = 100.0 if offset == 'default' else offset
    expected = 1000.0 - (o or 0) * 4
    assert red.loc[0, ('neuron_001', 'intensity_image')] == green.loc[0, ('neuron_001', 'intensity_image')] == expected
    assert red.loc[1, ('neuron_001', 'intensity_image')] == 0.0        # absent: area 0
    assert red.attrs.get('subtracted_offset') == green.attrs.get('subtracted_offset') == o


@pytest.mark.parametrize('given', ['subpixel', ['placement'], True])
def test_reference_traces_not_a_mapping_is_a_clear_error(tmp_path, blend_calls, given):
    from wbfm.pipeline.traces import _blend_reference_segment_traces
    with pytest.raises(ValueError, match='mapping'):
        _blend_reference_segment_traces(_fake_project(tmp_path, given), 'r', 'g', None, 0)


@pytest.fixture
def crossfade_gate_runs(tmp_path):
    """The distance gate of a boundary is the median over its crossfade (both weights > 0) in both modes: measured
    from the shifts, the runs also share volumes where one has weight 0 (worm10 neuron_192: 2.83 px over all shared
    volumes, > 3 px over the crossfade). Here: run 1 places the neuron 0 px from run 0 in the shared volumes 10 and 19
    (weight 0 in one run), 2 px in 3 and 4 px in 5 crossfade volumes: median 3 over all shared volumes, 4 over the
    crossfade, so the neuron is gated (one run's value) in both modes."""
    T = 30
    b = segment_bounds(0, T, 10, 10)
    r = stitch_ranges(b, 'middle')
    w = segment_blend_weights(b, r, T)
    xfade = np.flatnonzero((w[0] > 0) & (w[1] > 0))
    assert list(xfade) == list(range(11, 19))
    d = tmp_path / 'refseg'
    ref = np.zeros(SHAPE, np.uint16)
    ref[1:3, 9:13, 6:10] = 1
    names = []
    for k, (_, _, ra, rb) in enumerate(b):
        sd = d / f'segment_{k:02d}'
        shifts = np.zeros((rb - ra, 1, 2))
        if k == 1:
            shifts[1:4, 0, 1] = 2           # volumes 11 - 13
            shifts[4:9, 0, 1] = 4           # volumes 14 - 18
        _write_run(sd, ref, shifts, start=ra)
        propagate_shared_masks(sd, ref, ra, rb, T, str(sd / 'masks_shared.zarr'), n_workers=1)
        names.append(f'segment_{k:02d}/masks_shared.zarr')
    np.savez(d / 'segments.npz', bounds=np.array(b), ranges=np.array(r), n_total=T, n_global=1,
             **{f'global_of_{k:02d}': np.arange(2) for k in range(len(b))}, segment_masks=np.array(names),
             blend_traces=True)
    red = np.random.default_rng(0).uniform(100, 200, (T,) + SHAPE)
    cols = pd.MultiIndex.from_product([['neuron_001'], ['area', 'z', 'x', 'y', 'intensity_image', 'label']])
    df = pd.DataFrame(0.0, index=np.arange(T), columns=cols)
    df[('neuron_001', 'area')] = float((ref > 0).sum())   # displayed in every volume (step 4's stitched measurement)
    return d, red, df, ref, xfade


def test_gate_median_over_the_crossfade_only(crossfade_gate_runs):
    d, red, df, ref, xfade = crossfade_gate_runs
    old, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=1, **LABEL_VIDEO_TRACES)
    new, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=1, all_volumes=True, **LABEL_VIDEO_TRACES)
    F_old, F_new = old[('neuron_001', 'intensity_image')], new[('neuron_001', 'intensity_image')]
    np.testing.assert_allclose(F_new[xfade], F_old[xfade], rtol=1e-10)
    # gated: run 0 (the larger weight) alone in the first half of the crossfade
    run0 = np.array([vol[ref > 0].sum() for vol in red])
    np.testing.assert_allclose(F_new[11:15], run0[11:15], rtol=1e-10)


@pytest.mark.parametrize('options', [{}, LABEL_VIDEO_TRACES], ids=['saved-shifts', 'label-video'])
def test_sparse_distance_gate_uses_full_overlap(crossfade_gate_runs, options):
    d, red, df, _, xfade = crossfade_gate_runs
    green = red[..., ::-1]
    full = blend_segment_traces(d, df.copy(), df.copy(), red, green, n_workers=1, **options)

    class VideoReads:
        def __init__(self, video):
            self.video = video
            self.frames = []

        def __getitem__(self, t):
            self.frames.append(t)
            return self.video[t]

    # The runs are only 2 px apart at rows 11 and 12, but the overlap median is 4 px.
    for rows in ([12], [29, 12, 11, 0]):
        videos = [VideoReads(red), VideoReads(green)]
        sparse = blend_segment_traces(d, df.loc[rows].copy(), df.loc[rows].copy(), *videos, n_workers=1, **options)
        for result, expected in zip(sparse, full):
            pd.testing.assert_frame_equal(result, expected.loc[rows], check_exact=True)
        for video in videos:
            if options == LABEL_VIDEO_TRACES:
                assert set(video.frames) == set(rows).intersection(xfade)
            else:
                assert sorted(video.frames) == sorted(rows)  # one read shared by all runs


def test_sparse_request_outside_the_runs_still_subtracts_the_offset(crossfade_gate_runs):
    """A request with no volume covered by the runs (e.g. a hand-drawn mask past the last run) skips the blending
    but, as in a full request, still has the offset subtracted."""
    d, red, df, _, _ = crossfade_gate_runs
    outside = len(red) + 5
    df = pd.concat([df, pd.DataFrame(0.0, index=[outside], columns=df.columns)])
    df.loc[outside, ('neuron_001', 'area')] = 4.0
    df.loc[outside, ('neuron_001', 'intensity_image')] = 400.0
    full, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=1, offset=75.0)
    sparse, _ = blend_segment_traces(d, df.loc[[outside]].copy(), None, red, None, n_workers=1, offset=75.0)
    assert full.loc[outside, ('neuron_001', 'intensity_image')] == 100.0
    pd.testing.assert_frame_equal(sparse, full.loc[[outside]], check_exact=True)
    assert sparse.attrs['subtracted_offset'] == full.attrs['subtracted_offset'] == 75.0


def test_ownership_history_includes_assignments_past_the_runs(crossfade_gate_runs, monkeypatch):
    """Curated ownership is resolved over the runs' volumes and every saved assignment, including assignments after
    the last run (a later owner can make an unobserved gap ambiguous)."""
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segments
    d, red, df, _, _ = crossfade_gate_runs
    seen, original = {}, segments._blend_source_labels

    def spy(refseg_dir, assigned, index, n_global):
        seen['index'] = list(index)
        return original(refseg_dir, assigned, index, n_global)

    monkeypatch.setattr(segments, '_blend_source_labels', spy)
    assigned = pd.DataFrame({'neuron_001': 1}, index=np.arange(len(red) + 5))
    segments.blend_segment_traces(d, df.loc[[12]].copy(), None, red, None, n_workers=1, assigned_sources=assigned)
    assert seen['index'] == list(range(len(red) + 5))


def test_subpixel_per_volume_excludes_samples_beyond_lateral_edge(tmp_path):
    ref = np.zeros(SHAPE, np.uint16)
    ref[1, 8:10, :3] = 1
    _write_run(tmp_path, ref, np.array([[[0.0, -0.3]]]))
    place = RunPlacement(tmp_path, 'masks_ref_shared.npy')
    props = place.volume_props(0, [np.full(SHAPE, 100.)], placement='subpixel', voxels='per_volume')
    assert props['area'][1] == 4
    assert props['red'][1] == 400


@pytest.mark.parametrize('empty', ['disabled', 'no_overlap'])
def test_unblended_single_channel_has_both_tables(tmp_path, empty):
    d, red, df, _, _, _ = _two_runs(tmp_path)
    if empty == 'disabled':
        np.savez(d / 'segments.npz', **dict(dict(np.load(d / 'segments.npz')), blend_traces=False))
    else:
        df = df.iloc[:1]
    result, green = blend_segment_traces(d, df, None, red, None, **LABEL_VIDEO_TRACES)
    pd.testing.assert_frame_equal(result, green)


@pytest.mark.parametrize('blend_gate', ['xy_median', 'xy_median_and_z', '3d_per_volume'])
def test_axial_disagreement_uses_project_voxel_spacing(tmp_path, blend_gate):
    from wbfm.tests.unit_tests.test_reference_segmentation_segments import _blend_fixture
    import zarr
    d, red, df, bounds, ranges = _blend_fixture(tmp_path / 'axial')
    w = segment_blend_weights(bounds, ranges, len(df))
    for k in range(2):
        m = zarr.open(str(d / f'segment_{k:02d}' / 'masks_shared.zarr'), mode='r+')
        for t in range(m.shape[0]):
            v = np.asarray(m[t])
            v[v == 1] = 0
            v[k, 2:5, 2:5] = 1
            m[t] = v
    out, _ = blend_segment_traces(d, df, None, red, None, z_to_xy_ratio=5., blend_gate=blend_gate,
                                  **LABEL_VIDEO_TRACES)
    common = np.flatnonzero((w > 0).sum(0) == 2)
    for t in common:
        k = int(w[:, t].argmax())
        # the two runs place the neuron one plane apart, at the same xy: gated unless the gate is xy only
        expected = (w[0, t] * red[t, 0, 2:5, 2:5].sum() + w[1, t] * red[t, 1, 2:5, 2:5].sum()
                    if blend_gate == 'xy_median' else red[t, k, 2:5, 2:5].sum())
        assert out.loc[t, ('neuron_001', 'intensity_image')] == pytest.approx(expected)


@pytest.fixture
def edited_reference_project(tmp_path):
    from wbfm.pipeline.traces import (extract_traces_using_config, match_segmentation_and_tracks_using_config,
                                      reindex_segmentation_using_config)
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.projects.utils_project import safe_cd
    from wbfm.utils.segmentation.util.utils_reference_segmentation import reference_segmentation_dir

    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=16, num_neurons=4, shape_xy=(30, 30))
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    seg = cfg.get_segmentation_config()
    seg.config['segmentation_type'] = 'reference_propagation'
    seg.config['reference_segmentation_params'] = dict(segment_volumes=8, segment_overlap=8, n_workers=1)
    seg.update_self_on_disk()
    # These tests compare against raw mask sums: no offset (the default subtracts the camera offset)
    tcfg = cfg.get_traces_config()
    tcfg.config['reference_traces'] = {'offset': None}
    tcfg.update_self_on_disk()
    d = reference_segmentation_dir(seg)
    b = segment_bounds(0, 16, 8, 8)
    r = stitch_ranges(b, 'middle')
    ref = sp.masks[0]
    weights = segment_blend_weights(b, r, 16)
    # Choose a volume whose stitched run is the second but both have positive weight.
    t_extra = next(t for t in range(r[1][0], 16) if weights[0, t] > 0 and weights[1, t] > 0)
    names = []
    for k, (_, _, ra, rb) in enumerate(b):
        sd = d / f'segment_{k:02d}'
        ok = np.ones((rb - ra, 4), dtype=bool)
        ok[:, 3] = False
        if k == 0:
            ok[t_extra - ra, 3] = True
        else:
            ok[t_extra - ra, 0] = False  # a natural gap after neuron 1 changed owner
        _write_run(sd, ref, np.zeros((rb - ra, 4, 2)), ok=ok, start=ra)
        propagate_shared_masks(sd, ref, ra, rb, 16, str(sd / 'masks_shared.zarr'), n_workers=1)
        names.append(f'segment_{k:02d}/masks_shared.zarr')
    np.savez(d / 'segments.npz', bounds=b, ranges=r, n_total=16, n_global=4, global_of_00=np.arange(5),
             global_of_01=np.arange(5), segment_masks=np.array(names), blend_traces=True)
    fname = cfg.get_tracking_config().resolve_relative_path_from_config('final_3d_tracks_df')
    original = pd.read_hdf(fname)
    n1, n2, n3, n4 = sp.neuron_names
    original.loc[:, n4] = np.nan
    original.loc[t_extra, n1] = np.nan
    original.to_hdf(d / 'tracks_stitched.h5', key='df_with_missing')
    edited = original.copy()
    edited.loc[9:, n1] = original.loc[9:, n2].values
    edited.loc[9:, n2] = original.loc[9:, n1].values
    edited.loc[9:, n3] = np.nan
    edited.to_hdf(fname, key='df_with_missing', mode='w')
    with safe_cd(sp.project_dir):
        p = ProjectData.load_final_project_data(cfg, verbose=0)
        match_segmentation_and_tracks_using_config(p, allow_only_global_tracker=True)
        reindex_segmentation_using_config(p)
        extract_traces_using_config(p)
    return sp, ref, t_extra


def _displayed_labels(sp):
    from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore, resolve_zarr_path
    masks = zarr_reader_folder_or_zipstore(resolve_zarr_path(sp.project_dir / '4-traces/reindexed_masks.zarr'))
    return [set(np.unique(np.asarray(masks[t])).tolist()) - {0} for t in range(masks.shape[0])]


def test_saved_traces_follow_time_varying_edits_and_match_the_displayed_masks(edited_reference_project):
    """Curated owners are followed across the edits, and a neuron has a trace exactly where the GUI shows its mask
    (reindexed masks): not where only a secondary run has it (neuron 4 at t_extra, never displayed), nor in a gap of
    its displayed masks (neuron 2 at t_extra, where neuron 1 of the original tracks has a gap)."""
    import zarr
    sp, ref, t_extra = edited_reference_project
    movie = zarr.open(str(sp.project_dir / 'dat/data.zarr'), mode='r')
    red = pd.read_hdf(sp.project_dir / '4-traces/red_traces.h5')
    green = pd.read_hdf(sp.project_dir / '4-traces/green_traces.h5')
    pd.testing.assert_frame_equal(red, green)
    matches = pd.read_pickle(sp.project_dir / '4-traces/all_matches.pickle')
    assert 15 in matches
    n1, n2, n3, n4 = sp.neuron_names
    shown = _displayed_labels(sp)
    for name in red.columns.get_level_values(0).unique():
        label = int(name.split('_')[-1])
        has_trace = red[(name, 'area')].to_numpy() > 0
        np.testing.assert_array_equal(has_trace, [label in s for s in shown], err_msg=name)
    for t in (2, 9, t_extra, 15):
        for name, g in ((n1, 2 if t >= 9 else 1), (n2, 1 if t >= 9 else 2)):
            expected = 0 if (name == n2 and t == t_extra) else movie[t][ref == g].sum()
            assert red.loc[t, (name, 'intensity_image')] == pytest.approx(expected)
        assert red.loc[t, (n3, 'area')] == (0 if t >= 9 else (ref == 3).sum())
    assert n4 not in red.columns.get_level_values(0) or red.loc[t_extra, (n4, 'area')] == 0


@pytest.mark.parametrize('archived_tracklets', ['new', 'cached', 'all_missing'])
def test_unchanged_tracklet_rebuild_preserves_raw_hdf(edited_reference_project, archived_tracklets):
    from wbfm.tests.unit_tests.test_reference_segmentation_tracklets import _run_update_after_manual_annotation
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.segmentation.util.utils_reference_segmentation import write_reference_tracklets_using_config

    sp, _, _ = edited_reference_project
    project = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
    name = 'neuron_003'
    tracks = project.final_tracks.copy()
    tracks[name, 'z'] = np.nan  # archived index-based tracks can lack positions
    if archived_tracklets == 'all_missing':
        tracks.loc[:, pd.IndexSlice[:, 'z']] = np.nan
    tracks.to_hdf(project.final_tracks_fname, key='df_with_missing', mode='w')
    tracklet_input = tracks.copy()
    if archived_tracklets != 'new':
        # Reproduce the old tracklet cache, which omitted every assigned row without z.
        for neuron in sp.neuron_names:
            tracklet_input.loc[tracks[neuron, 'z'].isna(), neuron] = np.nan
    write_reference_tracklets_using_config(project.project_config, df_tracks=tracklet_input)
    files = [sp.project_dir / f'4-traces/{channel}_traces.h5' for channel in ('red', 'green')]
    before = [pd.read_hdf(f) for f in files]
    assert tracks.loc[0, (name, 'raw_segmentation_id')] == 3 and 3 in _displayed_labels(sp)[0]
    assert before[0].loc[0, (name, 'intensity_image')] > 0
    # The second rebuild consumes the consolidated tracklets from the first one.
    for _ in range(2):
        _run_update_after_manual_annotation(sp, make_paper_traces=False)
        for path, original in zip(files, before):
            pd.testing.assert_frame_equal(pd.read_hdf(path), original)


@pytest.mark.parametrize('edit', ['unchanged', 'remove_tracklet', 'assigned_without_voxels'])
def test_curation_preserves_pre_display_gate_measurements(edited_reference_project, edit, monkeypatch):
    from wbfm.tests.unit_tests.test_reference_segmentation_tracklets import _run_update_after_manual_annotation
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.segmentation.util.utils_reference_segmentation import write_reference_tracklets_using_config

    sp, ref, t = edited_reference_project
    project = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
    cfg = project.project_config
    tracks = project.final_tracks.copy()
    if edit == 'remove_tracklet':
        tracks['neuron_003', 'z'] = np.nan  # still editable, since its generated tracklet includes the raw label
    if edit == 'assigned_without_voxels':
        import zarr
        # The cached index assignment exists, but the raw stitched mask has no voxels for it.
        tracks.loc[t, ('neuron_004', 'raw_segmentation_id')] = 4
        raw = zarr.open(str(sp.project_dir / '1-segmentation/masks.zarr'), mode='r+')
        volume = raw[t]
        volume[volume == 4] = 0
        raw[t] = volume
        mapping = sp.project_dir / '4-traces/all_matches.pickle'
        accepted = pd.read_pickle(mapping)
        accepted[t] = np.vstack([accepted[t], [4, 4, 1.]])
        pd.to_pickle(accepted, mapping)
    tracks.to_hdf(project.final_tracks_fname, key='df_with_missing', mode='w')
    _, matches = write_reference_tracklets_using_config(cfg, df_tracks=tracks)
    # Before #1172 the secondary run supplied both missing masks at the switch (raw 1 now belongs to neuron 2).
    # Construct that published HDF from the actual secondary voxels, including its weighted centroids.
    files = [sp.project_dir / f'4-traces/{channel}_traces.h5' for channel in ('red', 'green')]
    old = pd.read_hdf(files[0])
    for raw_id, name in [(1, 'neuron_002'), (4, 'neuron_004')]:
        assert int(name[-1]) not in _displayed_labels(sp)[t]
        pixels = np.where(ref == raw_id)
        values = np.asarray(project.red_data[t])[pixels]
        for prop, value in zip(['area', 'z', 'x', 'y', 'intensity_image', 'label'],
                               [len(values), *np.average(pixels, axis=1, weights=values), values.sum(), int(name[-1])]):
            if (name, prop) not in old:
                old[name, prop] = 0.
            old.loc[t, (name, prop)] = value
        assert old.loc[t, (name, 'intensity_image')] > 0
    for path in files:
        old.to_hdf(path, key='df_with_missing', mode='w')
    # The original default was raw sums. A curation update must not silently switch their offset either.
    traces_cfg = cfg.get_traces_config()
    traces_cfg.config.pop('reference_traces')
    traces_cfg.update_self_on_disk()

    if edit == 'remove_tracklet':
        g2t = pd.read_pickle(matches)
        g2t['neuron_003'] = []
        manual = '3-tracking/manual_matches.pickle'
        pd.to_pickle(g2t, sp.project_dir / manual)
        track_cfg = cfg.get_tracking_config()
        track_cfg.config['manual_correction_global2tracklet_fname'] = manual
        track_cfg.update_self_on_disk()
        # Retry after the new matches were written. The previous green and the new match pickle describe
        # different assignments at this point.
        from wbfm.pipeline import traces
        with monkeypatch.context() as patch:
            def interrupt(*args, **kwargs):
                raise OSError('interrupted reindexing')
            patch.setattr(traces, 'reindex_segmentation_using_config', interrupt)
            with pytest.raises(OSError, match='interrupted reindexing'):
                _run_update_after_manual_annotation(sp, make_paper_traces=False)
    _run_update_after_manual_annotation(sp, make_paper_traces=False)
    for path in files:
        after = pd.read_hdf(path)
        if edit == 'remove_tracklet':
            assert (after.get(('neuron_003', 'area'), pd.Series(dtype=float)) == 0).all()
        names = ['neuron_001', 'neuron_002', 'neuron_004'] if edit == 'remove_tracklet' else list(sp.neuron_names)
        pd.testing.assert_frame_equal(after[names].sort_index(axis=1), old[names].sort_index(axis=1))


@pytest.mark.parametrize('record', ['{', '[]', '{"params": []}', '{"params": {"min_kept_fraction": "nan"}}',
                                    '{"params": {"max_overlap_fraction": 1.1}}'])
def test_bad_run_record_preserves_published_outputs(edited_reference_project, record):
    from wbfm.pipeline.traces import full_step_4_make_traces_from_config
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util.utils_reference_segmentation import reference_segmentation_dir

    sp, _, _ = edited_reference_project
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    path = reference_segmentation_dir(cfg.get_segmentation_config()) / 'segment_01/run_params.json'
    path.write_text(record)
    outputs = [sp.project_dir / f'4-traces/{name}' for name in ('red_traces.h5', 'green_traces.h5', 'all_matches.pickle')]
    before = [f.read_bytes() for f in outputs]
    with pytest.raises(ValueError) as error:
        full_step_4_make_traces_from_config(cfg, make_paper_traces=False)
    assert str(path) in str(error.value)
    assert [f.read_bytes() for f in outputs] == before


@pytest.mark.parametrize('mode', ['displayed', 'label_video', 'carried'])
def test_unused_run_record_does_not_block_extraction(edited_reference_project, mode):
    from wbfm.pipeline.traces import full_step_4_make_traces_from_config
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util.utils_reference_segmentation import reference_segmentation_dir

    sp, _, _ = edited_reference_project
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    refdir = reference_segmentation_dir(cfg.get_segmentation_config())
    (refdir / 'segment_01/run_params.json').write_text('{')
    if mode == 'carried':
        path = refdir / 'segments.npz'
        with np.load(path) as manifest:
            contents = dict(manifest)
        np.savez(path, **contents, carried_00=[1])
    else:
        traces = cfg.get_traces_config()
        traces.config['reference_traces'] = dict(placement='rounded', voxels='per_volume', offset=None,
                                                 crossfade=mode != 'displayed')
        traces.update_self_on_disk()
    full_step_4_make_traces_from_config(cfg, make_paper_traces=False)
    assert pd.read_hdf(sp.project_dir / '4-traces/green_traces.h5')['neuron_001', 'area'].max() > 0


def test_selective_extraction_rejects_unrepresentable_label():
    from wbfm.utils.general.postprocessing.utils_metadata import region_props_all_volumes

    masks = np.full((1, 1, 1, 1), np.uint64(np.iinfo(np.intp).max) + np.uint64(1), dtype=np.uint64)
    with pytest.raises(ValueError, match='label.*index range'):
        region_props_all_volumes(masks, np.ones_like(masks), None, [0], 0, 'neuron', max_workers=1,
                                 from_runs=pd.DataFrame({'neuron_001': [True]}))


def test_selective_extraction_accepts_uint64_cached_masks(edited_reference_project):
    import zarr
    from wbfm.pipeline.traces import extract_traces_using_config
    from wbfm.utils.projects.finished_project_data import ProjectData

    sp, _, _ = edited_reference_project
    project = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
    selected = '4-traces/cached_masks.zarr'
    zarr.save_array(str(sp.project_dir / selected), np.asarray(project.segmentation).astype(np.uint64))
    cfg = project.project_config.get_traces_config()
    cfg.config['reindexed_masks'] = selected
    cfg.update_self_on_disk()
    path = sp.project_dir / '4-traces/red_traces.h5'
    before = pd.read_hdf(path)
    extract_traces_using_config(project)
    pd.testing.assert_frame_equal(pd.read_hdf(path), before)


def test_saved_shifts_measure_only_stitched_fallbacks(edited_reference_project, monkeypatch):
    from wbfm.pipeline.traces import _blend_reference_segment_traces, extract_traces_using_config
    from wbfm.utils.general.postprocessing import utils_metadata
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.segmentation.util.utils_reference_segmentation import reference_segmentation_dir

    sp, _, _ = edited_reference_project
    project = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
    d = reference_segmentation_dir(project.project_config.get_segmentation_config())
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import write_run_provenance
    write_run_provenance(d / 'segment_00', dict(params={}))
    path = d / 'segment_00/mask_shifts.npz'
    with np.load(path) as archive:
        motion = dict(archive)
    motion['ok'][0, 1] = False  # keep the displayed mask of neuron 2, but remove its only run measurement
    motion['shifts'][0, 0, 1] = 0.25
    np.savez(path, **motion)
    # Two channels in memory (the loaded project resolved its channel mode once)
    project.project_config.config['dataset_params']['single_channel'] = False
    project._is_single_channel = False
    project.green_data = np.asarray(project.red_data) * 2. + 10.
    traces_cfg = project.project_config.get_traces_config()
    traces_cfg.config.pop('reference_traces')
    traces_cfg.update_self_on_disk()
    frames, coords = list(range(project.num_frames)), ('z', 'x', 'y')
    full = utils_metadata.region_props_all_volumes(project.segmentation, project.red_data, project.green_data,
                                                  frames, 0, 'neuron', max_workers=1)
    tables = [utils_metadata._convert_nested_dict_to_dataframe(coords, frames, props) for props in full]
    expected = _blend_reference_segment_traces(project, *tables, coords, 0)
    assert expected[0].loc[0, ('neuron_002', 'area')] > 0
    measured = []
    measure = utils_metadata.regionprops_one_volume

    def record(*args, **kwargs):
        result = measure(*args, **kwargs)
        measured.extend(name for name, prop in result if prop == 'intensity_image')
        return result

    monkeypatch.setattr(utils_metadata, 'regionprops_one_volume', record)
    extract_traces_using_config(project)
    for channel, table in zip(('red', 'green'), expected):
        pd.testing.assert_frame_equal(pd.read_hdf(sp.project_dir / f'4-traces/{channel}_traces.h5'), table,
                                      check_exact=True)
    assert measured == ['neuron_002', 'neuron_002']  # one stitched fallback in each channel


def test_displayed_mask_mode_measures_stitched_voxels_through_overlap(edited_reference_project):
    from wbfm.pipeline.traces import extract_traces_using_config
    from wbfm.utils.projects.finished_project_data import ProjectData
    sp, _, t = edited_reference_project
    project = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
    cfg = project.project_config.get_traces_config()
    cfg.config['reference_traces'] = dict(placement='rounded', voxels='per_volume', crossfade=False)
    cfg.update_self_on_disk()
    extract_traces_using_config(project)
    sums = pd.read_hdf(sp.project_dir / '4-traces/red_traces.h5').xs('intensity_image', axis=1, level=1)
    labels = np.asarray(project.segmentation[t])
    image = np.asarray(project.red_data[t])
    # the default camera offset is subtracted from the displayed masks' sums too
    o = project.project_config.get_traces_config().config['traces']['subtracted_offsets']['red']
    for name in sums:
        mask = labels == int(name.split('_')[-1])
        assert sums.loc[t, name] == pytest.approx(image[mask].sum() - o * mask.sum())
    qc = pd.read_csv(sp.project_dir / '4-traces/qc_blend.csv')
    assert not qc.crossfade.any() and (qc.placement == 'rounded').all()


def test_sparse_trace_inherits_curated_owner_across_stitched_gap(edited_reference_project):
    from wbfm.pipeline.traces import _blend_reference_segment_traces
    from wbfm.utils.projects.finished_project_data import ProjectData
    sp, ref, t = edited_reference_project
    project = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
    # as step 4: the measurement of the displayed (reindexed) masks goes in
    stitched = pd.read_hdf(sp.project_dir / '4-traces/red_traces.h5')

    def blend(rows):
        return _blend_reference_segment_traces(project, stitched.loc[rows].copy(), None, ('z', 'x', 'y'), 0)[0]

    full = blend(stitched.index)
    assert full.loc[t, ('neuron_001', 'intensity_image')] == project.red_data[t][ref == 2].sum() > 0
    assert full.loc[t, ('neuron_002', 'area')] == 0     # its displayed masks have a gap there
    for rows in ([t], [15, t, 0]):
        pd.testing.assert_frame_equal(blend(rows), full.loc[rows], check_exact=True)


def test_offset_is_applied_once_in_loaded_integration_traces(edited_reference_project):
    from wbfm.pipeline.traces import extract_traces_using_config
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.utils_project import safe_cd
    sp, ref, _ = edited_reference_project
    with safe_cd(sp.project_dir):
        p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
        cfg = p.project_config.get_traces_config()
        cfg.config['reference_traces'] = {'offset': 75.}
        cfg.update_self_on_disk()
        extract_traces_using_config(p)
        p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
        _, integration = p.calculate_traces(channel_mode='green', calculation_mode='integration',
                                            neuron_name=sp.neuron_names[0], bleach_correct=False)
        expected = p.red_data[1][ref == 1].astype(float).sum() - 75 * (ref == 1).sum()
        assert p.red_traces[(sp.neuron_names[0], 'intensity_image')].iloc[1] == pytest.approx(expected)
        assert np.asarray(integration)[1] == pytest.approx(expected)
        _, mean = p.calculate_traces(channel_mode='green', calculation_mode='mean',
                                     neuron_name=sp.neuron_names[0], bleach_correct=False)
        assert np.asarray(mean)[1] == pytest.approx(expected / (ref == 1).sum())
        # Turning off extraction-time correction restores the configured downstream background.
        cfg.config['reference_traces'] = {'offset': None}
        cfg.update_self_on_disk()
        extract_traces_using_config(p)
        reloaded = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
        assert reloaded.background_per_pixel == 75
        # The default subtracts the camera offset at extraction, so nothing downstream
        cfg.config['reference_traces'] = {}
        cfg.update_self_on_disk()
        extract_traces_using_config(p)
        reloaded = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
        assert reloaded.background_per_pixel == 0
        offsets = reloaded.project_config.get_traces_config().config['traces']['subtracted_offsets']
        assert set(offsets) == {'red', 'green'} and offsets['red'] == offsets['green'] > 0



def test_missing_green_in_dual_channel_cannot_write_duplicate_traces(edited_reference_project):
    from wbfm.pipeline.traces import extract_traces_using_config
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.projects.utils_project import safe_cd
    sp, _, _ = edited_reference_project
    with safe_cd(sp.project_dir):
        # Two-channel on disk (the loaded project resolves its channel mode once), but no green video
        cfg = ModularProjectConfig(str(sp.project_config_fname))
        cfg.config['dataset_params']['single_channel'] = False
        cfg.update_self_on_disk()
        p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
        assert not p.is_single_channel
        p.green_data = None
        with pytest.raises(FileNotFoundError, match='green'):
            extract_traces_using_config(p)

def test_loader_preserves_zero_signal_and_coordinates_when_area_is_positive(edited_reference_project):
    from wbfm.utils.projects.finished_project_data import ProjectData
    sp, _, _ = edited_reference_project
    fname = sp.project_dir / '4-traces/red_traces.h5'
    raw = pd.read_hdf(fname)
    name = sp.neuron_names[0]
    raw.loc[1, (name, 'intensity_image')] = raw.loc[1, (name, 'z')] = 0.
    raw.loc[2, name] = 0.
    raw.to_hdf(fname, key='df_with_missing', mode='w')
    p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
    assert p.red_traces.loc[1, (name, 'intensity_image')] == 0.
    assert p.red_traces.loc[1, (name, 'z')] == 0.
    assert p.red_traces.loc[2, name].isna().all()


def test_blend_high_raw_id_in_saved_assignment_map(edited_reference_project):
    from wbfm.pipeline.traces import extract_traces_using_config
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.utils_project import safe_cd
    from wbfm.utils.segmentation.util.utils_reference_segmentation import reference_segmentation_dir
    sp, ref, t = edited_reference_project
    with safe_cd(sp.project_dir):
        p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
        d = reference_segmentation_dir(p.project_config.get_segmentation_config())
        s = dict(np.load(d / 'segments.npz'))
        s['global_of_00'][4] = s['global_of_01'][4] = 1000
        np.savez(d / 'segments.npz', **dict(s, n_global=1000))
        fname = sp.project_dir / '4-traces/all_matches.pickle'
        matches = pd.read_pickle(fname)
        matches[t] = np.vstack([matches[t], [4, 1000, 1.]])
        pd.to_pickle(matches, fname)
        # the raw mask carries the high ID too, so neuron 4 is displayed at t
        from wbfm.pipeline.traces import reindex_segmentation_using_config
        from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore, resolve_zarr_path
        import zarr
        raw_fname = resolve_zarr_path(p.project_config.get_segmentation_config().resolve_relative_path_from_config('output_masks'))
        raw = zarr.open(str(raw_fname), mode='r+')
        assert raw.dtype.itemsize >= 2
        volume = np.asarray(raw[t])
        volume[volume == 4] = 1000
        raw[t] = volume
        p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
        reindex_segmentation_using_config(p)
        extract_traces_using_config(p)
        red = pd.read_hdf(sp.project_dir / '4-traces/red_traces.h5')
        assert red.loc[t, ('neuron_004', 'intensity_image')] == pytest.approx(p.red_data[t][ref == 4].sum())


def test_empty_stitched_track_table_is_a_valid_completed_run(tmp_path):
    d, red, _, _, _, _ = _two_runs(tmp_path)
    empty = pd.DataFrame(index=np.arange(len(red)))
    empty.to_hdf(d / 'tracks_stitched.h5', key='df_with_missing')
    result, other = blend_segment_traces(d, empty.copy(), None, red, None, assigned_sources=empty)
    pd.testing.assert_frame_equal(result, empty)
    pd.testing.assert_frame_equal(other, empty)


def test_step4_empty_reference_recording(edited_reference_project, monkeypatch):
    from wbfm.pipeline import traces
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.utils_project import safe_cd
    from wbfm.utils.segmentation.util.utils_reference_segmentation import reference_segmentation_dir
    sp, _, _ = edited_reference_project
    empty = pd.DataFrame(index=np.arange(len(sp.masks)))
    with safe_cd(sp.project_dir):
        p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
        cfg = p.project_config
        d = reference_segmentation_dir(cfg.get_segmentation_config())
        empty.to_hdf(d / 'tracks_stitched.h5', key='df_with_missing', mode='w')
        empty.to_hdf(p.final_tracks_fname, key='df_with_missing', mode='w')
        # Reuse an existing project with stale nonempty reindexed masks, as after a rerun of step 1.
        def check_empty_plot(*_):
            pytest.fail("No neurons in this recording to plot")
        monkeypatch.setattr(traces, 'make_default_summary_plots_using_config', check_empty_plot)
        paper_path = sp.project_dir / '4-traces/paper_traces.h5'
        pd.DataFrame({'old_neuron': [10.]}).to_hdf(paper_path, key='df_with_missing', mode='w')
        traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True)
        p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
        paper = pd.read_hdf(paper_path)
        assert paper.shape == (len(sp.masks), 0)
        np.testing.assert_allclose(paper.index, np.arange(len(sp.masks)) / p.physical_unit_conversion.volumes_per_second)
        # Raw row labels can use absolute volume indices. Paper time starts at zero as in a nonempty run.
        p.red_traces.index = p.red_traces.index + 10
        traces.calc_paper_traces_using_config(p)
        pd.testing.assert_index_equal(pd.read_hdf(paper_path).index, paper.index)
        assert not np.asarray(p.segmentation).any()
        for channel in ('red', 'green'):
            df = pd.read_hdf(sp.project_dir / f'4-traces/{channel}_traces.h5')
            assert df.shape == (len(sp.masks), 0)


def test_run_placement_with_no_labels(tmp_path):
    ref = np.zeros(SHAPE, np.uint16)
    _write_run(tmp_path, ref, np.empty((1, 0, 2)))
    pl = RunPlacement(tmp_path, 'masks_ref_shared.npy')
    result = pl.volume_props(0, [np.ones(SHAPE), np.ones(SHAPE)])
    for key in ('area', 'red', 'green'):
        np.testing.assert_array_equal(result[key], [0.])


def test_dark_channel_preserves_undefined_centroid_with_positive_mask_area(tmp_path):
    d, red, df, _, _, _ = _two_runs(tmp_path)
    r, g = blend_segment_traces(d, df.copy(), df.copy(), red, np.zeros_like(red), n_workers=1)
    name = 'neuron_001'
    present = g.loc[:, (name, 'area')] > 0
    assert present.any() and np.isfinite(r.loc[present, (name, 'z')]).all()
    assert (g.loc[present, (name, 'intensity_image')] == 0).all()
    assert g.loc[present, (name, 'z')].isna().all()


def test_centroid_matching_uses_final_ids_with_gaps(edited_reference_project):
    from wbfm.pipeline.traces import match_segmentation_and_tracks_using_config
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.utils_project import safe_cd
    sp, _, _ = edited_reference_project
    with safe_cd(sp.project_dir):
        p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
        renamed = dict(zip(sp.neuron_names, ['neuron_025', 'neuron_040', 'neuron_1000', 'neuron_1500']))
        tracks = p.final_tracks.rename(columns=renamed, level=0)
        tracks.to_hdf(p.final_tracks_fname, key='df_with_missing', mode='w')
        p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
        match_segmentation_and_tracks_using_config(p, allow_only_global_tracker=True, match_using_indices=False)
        matches = pd.read_pickle(sp.project_dir / '4-traces/all_matches.pickle')
        for t in (0, 15):
            actual = {int(source): int(dest) for dest, source, _ in matches[t]}
            assert actual == ({1: 25, 2: 40, 3: 1000} if t == 0 else {1: 40, 2: 25})


@pytest.mark.parametrize('name_mode, expected', [('neuron', 'neuron_025'), ('tracklet', 'tracklet_0000025')])
def test_hand_drawn_raw_mask_beyond_manifest_survives_blending(edited_reference_project, name_mode, expected):
    import zarr
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util.utils_pipeline import zip_mask_folder_and_update_config
    from wbfm.pipeline.traces import (extract_traces_using_config, match_segmentation_and_tracks_using_config,
                                      reindex_segmentation_using_config)
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.utils_project import safe_cd
    sp, _, _ = edited_reference_project
    t, name = 3, 'neuron_025'
    with safe_cd(sp.project_dir):
        # A legacy hand-edited store, migrated before step 4 opens the finished masks read-only.
        cfg = ModularProjectConfig(str(sp.project_config_fname))
        segment = cfg.get_segmentation_config()
        mask_dir = segment.resolve_relative_path_from_config('output_masks')
        zarr.open(mask_dir, mode='r+')[t, 0, :2, :3] = 1001
        zip_mask_folder_and_update_config(segment, mask_dir)
        p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
        tracks = p.final_tracks.copy()
        for prop in tracks[sp.neuron_names[0]].columns:
            tracks[name, prop] = np.nan
        tracks.loc[t, (name, 'raw_segmentation_id')] = 1001.
        tracks.to_hdf(p.final_tracks_fname, key='df_with_missing', mode='w')
        p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
        match_segmentation_and_tracks_using_config(p, allow_only_global_tracker=True)
        reindex_segmentation_using_config(p)
        extract_traces_using_config(p, name_mode=name_mode)
        red = pd.read_hdf(sp.project_dir / '4-traces/red_traces.h5')
        assert all(n.startswith(name_mode + '_') for n in red.columns.get_level_values(0))
        assert red.loc[t, (expected, 'area')] == 6
        assert red.loc[t, (expected, 'intensity_image')] == pytest.approx(p.red_data[t, 0, :2, :3].sum())


def _guide_example(section):
    """Run the guide's calculation with the same inputs as the extraction."""
    from pathlib import Path
    guide = Path(__file__).resolve().parents[3] / 'docs/immobilized_reference_segmentation.md'
    body = guide.read_text().split('### ' + section + '\n', 1)[1].split('\n### ', 1)[0]
    assert '```python\n' in body, f"Missing calculation in the guide section {section!r}"
    return body.split('```python\n', 1)[1].split('```', 1)[0]


def test_documented_display_gate_and_stitched_fallback(tmp_path):
    from wbfm.utils.general.postprocessing.utils_metadata import regionprops_one_volume, PROPS_TO_SAVE

    d, red, _, _, _, _ = _two_runs(tmp_path)
    # A displayed merge uses its stitched voxels. A run-supplied neuron loses its measurement with its last voxel.
    name, t = 'neuron_001', 0
    run = RunPlacement(d / 'segment_00', 'masks_ref_shared')
    image = red[t]
    offset = 10.
    props = run.volume_props(t, [image])
    shared_sum = props['red'][1] - offset * props['area'][1]
    mask = np.zeros_like(image, dtype=bool)
    mask[1, 2, 3:6] = True
    example = _guide_example('Why does a voxel sum over the GUI mask differ from my trace?')
    for count, source in [(3, -1), (2, -1), (1, 1), (0, 1)]:
        mask[1, 2, 3 + count:6] = False
        measured = regionprops_one_volume(mask.astype(np.uint16), image, PROPS_TO_SAVE, 'neuron')
        df = pd.DataFrame({(name, p): [measured.get((name, p), 0.)] for p in ('area', 'intensity_image')}, index=[t])
        result, _ = blend_segment_traces(d, df, None, red, None, offset=offset, n_workers=1,
                                         assigned_sources=pd.DataFrame({name: [source]}, index=[t]))
        inputs = dict(image=image, mask=mask, offset=offset, run_sum=shared_sum if source == 1 else None)
        exec(example, inputs)
        assert inputs['signal'] == pytest.approx(result.loc[t, (name, 'intensity_image')])


def test_documented_camera_offset_reproduces_step4():
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import camera_offset

    video = np.broadcast_to(np.arange(100, 116, dtype=np.float32), (23, 2, 16, 16)).copy()
    video += np.arange(len(video))[:, None, None, None]
    video[0] = np.nan
    inputs = dict(video=video, np=np)
    exec(_guide_example('Offset'), inputs)
    assert inputs['offset'] == camera_offset(video)


def test_camera_offset_ignores_nan_voxels():
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import camera_offset
    video = np.full((5,) + SHAPE, 100.0, np.float32)
    video[:, 0, 0, 0] = np.nan
    assert camera_offset(video) == pytest.approx(100.0)
    with pytest.raises(ValueError, match='No camera offset'):
        camera_offset(np.full((3,) + SHAPE, np.nan, np.float32))
