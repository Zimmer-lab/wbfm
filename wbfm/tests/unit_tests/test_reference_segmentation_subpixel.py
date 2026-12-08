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
    from scipy import ndimage
    from wbfm.pipeline.traces import full_step_4_make_traces_from_config, extract_traces_using_config
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.projects.utils_project import safe_cd
    from wbfm.utils.segmentation.util import utils_reference_segmentation as refseg
    from wbfm.utils.segmentation.util import utils_model, utils_pipeline
    mp = pytest.MonkeyPatch()
    mp.setattr(utils_pipeline, 'initialize_stardist_model', lambda *a, **k: None)
    mp.setattr(utils_model, 'segment_with_stardist_3d', lambda vol, model: ndimage.label(vol > np.percentile(vol, 99.3))[0])
    mp.setattr(utils_pipeline, 'perform_post_processing_3d', lambda masks, *a, **k: masks)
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
        return 'red', 'green'
    monkeypatch.setattr(segs, 'blend_segment_traces', fake)
    monkeypatch.setattr(refseg, 'reference_segmentation_dir', lambda cfg: tmp_path)
    return calls, state


@pytest.mark.parametrize('given, expected', [
    ('unset', dict(placement='subpixel', voxels='fixed')),
    (None, dict(placement='subpixel', voxels='fixed')),
    ({}, dict(placement='subpixel', voxels='fixed')),
    (dict(offset='auto'), dict(placement='subpixel', voxels='fixed', offset='auto')),
    (dict(placement='subpixel'), dict(placement='subpixel', voxels='fixed')),
    (dict(placement='rounded', voxels='per_volume'), dict(placement='rounded', voxels='per_volume')),
])
def test_reference_traces_options_override_the_defaults_one_by_one(tmp_path, blend_calls, given, expected):
    from wbfm.pipeline.traces import _blend_reference_segment_traces
    calls, _ = blend_calls
    assert _blend_reference_segment_traces(_fake_project(tmp_path, given), 'r', 'g', None, 0) == ('red', 'green')
    assert len(calls) == 1
    assert {k: calls[0][k] for k in ('placement', 'voxels', 'subpixel_z', 'offset') if k in calls[0]} == expected


def test_reference_traces_fallback_only_when_nothing_was_set(tmp_path, blend_calls):
    from wbfm.pipeline.traces import _blend_reference_segment_traces
    calls, state = blend_calls
    state['fail'] = True
    assert _blend_reference_segment_traces(_fake_project(tmp_path, 'unset'), 'r', 'g', None, 0) == ('red', 'green')
    assert len(calls) == 2 and (calls[1]['placement'], calls[1]['voxels']) == ('rounded', 'per_volume')   # label videos
    calls.clear()
    with pytest.raises(NotImplementedError):
        _blend_reference_segment_traces(_fake_project(tmp_path, dict(placement='subpixel')), 'r', 'g', None, 0)
    assert len(calls) == 1


@pytest.mark.parametrize('given', ['subpixel', ['placement'], True])
def test_reference_traces_not_a_mapping_is_a_clear_error(tmp_path, blend_calls, given):
    from wbfm.pipeline.traces import _blend_reference_segment_traces
    with pytest.raises(ValueError, match='mapping'):
        _blend_reference_segment_traces(_fake_project(tmp_path, given), 'r', 'g', None, 0)


def test_gate_median_over_the_crossfade_only(tmp_path):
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
    old, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=1, **LABEL_VIDEO_TRACES)
    new, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=1, all_volumes=True, **LABEL_VIDEO_TRACES)
    F_old, F_new = old[('neuron_001', 'intensity_image')], new[('neuron_001', 'intensity_image')]
    np.testing.assert_allclose(F_new[xfade], F_old[xfade], rtol=1e-10)
    # gated: run 0 (the larger weight) alone in the first half of the crossfade
    run0 = np.array([red[t][ref > 0].sum() for t in range(T)])
    np.testing.assert_allclose(F_new[11:15], run0[11:15], rtol=1e-10)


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


def test_saved_traces_follow_time_varying_edits_and_retain_secondary_measurements(edited_reference_project):
    import zarr
    sp, ref, t_extra = edited_reference_project
    movie = zarr.open(str(sp.project_dir / 'dat/data.zarr'), mode='r')
    red = pd.read_hdf(sp.project_dir / '4-traces/red_traces.h5')
    green = pd.read_hdf(sp.project_dir / '4-traces/green_traces.h5')
    pd.testing.assert_frame_equal(red, green)
    matches = pd.read_pickle(sp.project_dir / '4-traces/all_matches.pickle')
    assert 15 in matches
    n1, n2, n3, n4 = sp.neuron_names
    for t in (2, 9, t_extra, 15):
        for name, g in ((n1, 2 if t >= 9 else 1), (n2, 1 if t >= 9 else 2)):
            assert red.loc[t, (name, 'intensity_image')] == pytest.approx(movie[t][ref == g].sum())
        assert red.loc[t, (n3, 'area')] == (0 if t >= 9 else (ref == 3).sum())
    assert red.loc[t_extra, (n4, 'intensity_image')] == pytest.approx(movie[t_extra][ref == 4].sum())
    assert red.loc[t_extra, (n4, 'label')] == 4


@pytest.mark.parametrize('weight', ['plain', 'patch_quality'])
def test_sparse_trace_inherits_curated_owner_across_stitched_gap(edited_reference_project, weight):
    from wbfm.pipeline.traces import _blend_reference_segment_traces
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.segmentation.util.utils_reference_segmentation import reference_segmentation_dir
    sp, ref, t = edited_reference_project
    project = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
    cfg = project.project_config.get_traces_config()
    cfg.config['reference_traces'] = {'blend_weight': weight}
    cfg.update_self_on_disk()
    d = reference_segmentation_dir(project.project_config.get_segmentation_config())
    for run in d.glob('segment_*'):
        np.save(run / 'masks_ref.npy', ref)
        np.save(run / 'ref_mean.npy', np.asarray(project.red_data[0], dtype=np.float32))
    empty = pd.read_hdf(sp.project_dir / '4-traces/red_traces.h5') * 0

    def blend(rows):
        return _blend_reference_segment_traces(project, empty.loc[rows].copy(), None, ('z', 'x', 'y'), 0)[0]

    full = blend(empty.index)
    assert full.loc[t, ('neuron_002', 'intensity_image')] == project.red_data[t][ref == 1].sum() > 0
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
        cfg.config['reference_traces'] = {}
        cfg.update_self_on_disk()
        extract_traces_using_config(p)
        reloaded = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
        assert reloaded.background_per_pixel == 75



def test_missing_green_in_dual_channel_cannot_write_duplicate_traces(edited_reference_project):
    from wbfm.pipeline.traces import extract_traces_using_config
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.utils_project import safe_cd
    sp, _, _ = edited_reference_project
    with safe_cd(sp.project_dir):
        p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
        p.project_config.config['dataset_params']['single_channel'] = False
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
    from wbfm.pipeline.traces import (extract_traces_using_config, match_segmentation_and_tracks_using_config,
                                      reindex_segmentation_using_config)
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.utils_project import safe_cd
    sp, _, _ = edited_reference_project
    t, name = 3, 'neuron_025'
    with safe_cd(sp.project_dir):
        p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
        vol = np.asarray(p.raw_segmentation[t])
        vol[0, :2, :3] = 1001
        p.raw_segmentation[t] = vol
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


# --- quality-weighted crossfade (reference_traces blend_weight) -------------------------------------------------

def test_patch_quality_factor():
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import patch_quality_factor
    q = np.full((30, 4), 0.95)
    q[10, 0] = 0.1                       # one bad volume: removed by the running median
    q[10:20, 1] = 0.7                    # a bad stretch: (0.7 - 0.5) / 0.4
    q[:, 2] = np.nan                     # never measured: no information
    q[5:25, 3] = 0.2                     # far below: the floor
    q[12, 3] = np.nan                    # a gap does not lift the median
    f = patch_quality_factor(q)
    assert f.shape == q.shape
    np.testing.assert_array_equal(f[:, 0], 1.0)
    np.testing.assert_allclose(f[12:18, 1], 0.5)
    assert np.all(f[:6, 1] == 1) and np.all(f[24:, 1] == 1)
    np.testing.assert_array_equal(f[:, 2], 1.0)
    np.testing.assert_allclose(f[10:20, 3], 0.02)
    # without smoothing the single bad volume counts
    assert patch_quality_factor(q, size=1)[10, 0] == pytest.approx(0.02)
    assert patch_quality_factor(np.zeros((0, 3))).shape == (0, 3)
    # A distant stretch of good or bad measurements must not change the weight across a local gap.
    gap = np.array([0.6, np.nan, np.nan, np.nan, np.nan, 0.6, 0.6, 0.6, 0.6])[:, None]
    for distant in (0.1, 0.99):
        extended = np.concatenate([gap, np.full((80, 1), distant)])
        assert patch_quality_factor(extended)[4, 0] == pytest.approx(0.25)


def _quality_runs(tmp_path, T=60, bad=(38, 51), offset=2.5, segment_volumes=30):
    """Two middle-anchored runs of a static textured volume (bounds 0-60 / 30-60; crossfade 30 - 45); the masks of
    run 1 are placed `offset` px off their neurons in the volumes bad[0] .. bad[1] - 1 (its patch correlation drops
    there, its sums change). Step-1 outputs as saved: masks_ref(_shared).npy, ref_mean.npy, mask_shifts.npz."""
    from scipy import ndimage
    rng = np.random.default_rng(11)
    shape = (4, 32, 32)
    image = ndimage.gaussian_filter(rng.uniform(0, 1000, shape), (0, 1.2, 1.2)) * 4 + 200
    ref = np.zeros(shape, np.uint16)
    for i, (y, x) in enumerate([(8, 8), (8, 22), (22, 8), (22, 22), (15, 15)]):
        ref[1:3, y - 2:y + 2, x - 2:x + 2] = i + 1
    n = int(ref.max())
    b = segment_bounds(0, T, segment_volumes, segment_volumes)
    r = stitch_ranges(b, 'middle')
    d = tmp_path / 'refseg'
    names = []
    for k, (_, _, ra, rb) in enumerate(b):
        sd = d / f'segment_{k:02d}'
        shifts = np.zeros((rb - ra, n, 2))
        if k == 1:
            shifts[bad[0] - ra:bad[1] - ra, :, 1] = offset
        _write_run(sd, ref, shifts, start=ra)
        np.save(sd / 'masks_ref.npy', ref)
        np.save(sd / 'ref_mean.npy', image.astype(np.float32))
        names.append(f'segment_{k:02d}/masks_shared.zarr')
    np.savez(d / 'segments.npz', bounds=np.array(b), ranges=np.array(r), n_total=T, n_global=n,
             **{f'global_of_{k:02d}': np.arange(n + 1) for k in range(len(b))}, segment_masks=np.array(names),
             blend_traces=True)
    red = (image[None] + rng.normal(0, 5, (T,) + shape)).astype(np.float32)
    cols = pd.MultiIndex.from_product([[f'neuron_{g:03d}' for g in range(1, n + 1)],
                                       ['area', 'z', 'x', 'y', 'intensity_image', 'label']])
    df = pd.DataFrame(0.0, index=np.arange(T), columns=cols)
    return d, red, df, b, r, n


def test_patch_quality_crossfade_follows_the_run_that_matches(tmp_path):
    d, red, df, b, r, n = _quality_runs(tmp_path)
    plain, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=2)
    quality, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=2, blend_weight='patch_quality')
    run0 = np.stack([RunPlacement(d / 'segment_00', 'masks_ref_shared.npy').volume_props(t, [red[t]])['red'][1:]
                     for t in range(60)])
    I = lambda x: x.xs('intensity_image', axis=1, level=1).to_numpy()
    w = segment_blend_weights(b, r, 60)
    both = (w > 0).sum(0) >= 2
    run1 = np.full_like(run0, np.nan)
    run1[30:] = np.stack([RunPlacement(d / 'segment_01', 'masks_ref_shared.npy').volume_props(t, [red[30 + t]])['red'][1:]
                          for t in range(30)])
    # where run 1 is off its neurons inside the crossfade (after the running median over 9 volumes): its weight is
    # down to the floor (0.02) and the trace close to run 0's
    off = np.zeros(60, bool)
    off[42:45] = True
    assert both[off].all()
    w0, w1 = w[0][off][:, None], 0.02 * w[1][off][:, None]
    np.testing.assert_allclose(I(quality)[off], (w0 * run0[off] + w1 * run1[off]) / (w0 + w1), rtol=1e-9)
    assert np.all(np.abs(I(quality)[off] - run0[off]) < 0.3 * np.abs(I(plain)[off] - run0[off]))
    # elsewhere (both runs on their neurons, or one run alone) the same as 'plain'
    calm = ~both | (np.arange(60) < 34)
    np.testing.assert_allclose(I(quality)[calm], I(plain)[calm], rtol=1e-12)


def test_blend_weight_plain_is_the_default_and_never_measures_the_patches(tmp_path, monkeypatch):
    from wbfm.utils.segmentation.util import utils_reference_segmentation as refseg
    d, red, df, b, r, n = _quality_runs(tmp_path)

    def no_patches(*args, **kwargs):
        raise AssertionError("'plain' must not measure the patches")
    monkeypatch.setattr(refseg, 'patch_correlation_one_volume', no_patches)
    default, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=2)
    plain, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=2, blend_weight='plain')
    pd.testing.assert_frame_equal(default, plain, check_exact=True)
    with pytest.raises(ValueError, match='blend_weight'):
        blend_segment_traces(d, df.copy(), None, red, None, blend_weight='quality')


@pytest.mark.parametrize('metadata', ['config_only', 'manifest', 'run_params', 'archived_run_params'])
def test_patch_quality_uses_step1_segmentation_channel(tmp_path, monkeypatch, metadata):
    import json
    import zarr
    from wbfm.pipeline.traces import _blend_reference_segment_traces
    from wbfm.utils.segmentation.util import utils_reference_segmentation as refseg
    d, green, df, *_ = _quality_runs(tmp_path)
    project = _fake_project(tmp_path, {'blend_weight': 'patch_quality'})
    project.is_single_channel = False
    project.red_data, project.green_data = np.full_like(green, 100.1), green
    project.project_config.config = {'dataset_params': {'segment_and_track_on_green_channel': metadata == 'config_only'}}
    if metadata == 'manifest':
        with np.load(d / 'segments.npz') as s:
            manifest = dict(s, reference_channel='green')
        np.savez(d / 'segments.npz', **manifest)
    elif metadata in ('run_params', 'archived_run_params'):
        from wbfm.utils.external.utils_zarr import zip_raw_data_zarr, zarr_reader_folder_or_zipstore
        for channel in ('red', 'green'):
            path = str(tmp_path / f'{channel}.zarr')
            zarr.save(path, getattr(project, channel + '_data'))
            if metadata == 'archived_run_params':
                path = str(zip_raw_data_zarr(path, delete_original=False, verbose=0))
            setattr(project, channel + '_data', zarr_reader_folder_or_zipstore(path))
        for segment in d.glob('segment_*'):
            (segment / 'run_params.json').write_text(json.dumps({'video': str(tmp_path / 'green.zarr')}))
    monkeypatch.setattr(refseg, 'reference_segmentation_dir', lambda cfg: d)
    _, got = _blend_reference_segment_traces(project, df.copy(), df.copy(), ('z', 'x', 'y'), 0)
    expected, _ = blend_segment_traces(d, df.copy(), None, green, None, blend_weight='patch_quality')
    plain, _ = blend_segment_traces(d, df.copy(), None, green, None)
    assert not expected.equals(plain)
    pd.testing.assert_frame_equal(got, expected, check_exact=True)


@pytest.mark.parametrize('moved', [False, True])
def test_legacy_channel_requires_a_unique_normalized_store(tmp_path, moved):
    from types import SimpleNamespace
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import _NoPatchQuality, _patch_reference_on_green
    def video(path):
        return SimpleNamespace(store=SimpleNamespace(path=str(path)))
    source = tmp_path / 'green.zarr'
    parent = tmp_path / 'moved' if moved else tmp_path
    with pytest.raises(_NoPatchQuality, match='uniquely'):
        _patch_reference_on_green(tmp_path, {'reference_video': str(source)}, video(parent / 'green.zarr'),
                                  video(parent / 'green.zarr.zip'), False)


def test_missing_shifts_leave_the_quality_window_unmeasured(tmp_path):
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segments
    from wbfm.utils.segmentation.util.utils_reference_segmentation import patch_correlation_one_volume
    d, red, df, bounds, _, n = _quality_runs(tmp_path, bad=(42, 43))
    start = bounds[1][2]
    path = d / 'segment_01' / 'mask_shifts.npz'
    saved = dict(np.load(path))
    # Eight unknown positions around one measured, displaced mask. Exercise both XY components and axial shifts.
    for j, t in enumerate([38, 39, 40, 41, 43, 44, 45, 46]):
        if j % 3 == 2:
            saved['shifts_z'][t - start, 0] = np.nan
        else:
            saved['shifts'][t - start, 0, j % 3] = np.nan
    np.savez(path, **saved)
    with np.load(d / 'segments.npz') as manifest:
        runs = segments._run_props_from_shifts(d, manifest, bounds, np.arange(38, 47), ['area'], n,
                                               red, None, patch_quality=True)
    q = runs[1][1]['pncc'][38 - start:47 - start, 1]
    assert np.isfinite(q).tolist() == [False] * 4 + [True] + [False] * 4
    assert q[4] < 0.5 and segments.patch_quality_factor(q[:, None])[4, 0] == 0.02
    # An infinite axial shift must also remain unmeasured, even though finite shifts are clamped to the volume.
    assert np.isnan(patch_correlation_one_volume(red[0], red[0], [[0, 8, 8]], [[0, 0]], [np.inf])[0])


@pytest.mark.parametrize('blend_weight', ['plain', 'patch_quality'])
def test_sparse_rows_use_full_distance_gate_and_local_quality_windows(tmp_path, blend_weight):
    d, red, df, b, ranges, _ = _quality_runs(tmp_path, bad=(42, 43))
    kw = dict(blend_weight=blend_weight, max_dist=2)
    full, _ = blend_segment_traces(d, df.copy(), None, red, None, **kw)

    class VideoReads:
        def __init__(self):
            self.frames = []

        def __getitem__(self, t):
            self.frames.append(t)
            return red[t]

    for rows in ([42], [59, 42, 31, 0]):
        video = VideoReads()
        sparse, _ = blend_segment_traces(d, df.loc[rows].copy(), None, video, None, **kw)
        pd.testing.assert_frame_equal(sparse, full.loc[rows], check_exact=True)
        needed = set(rows)
        w = segment_blend_weights(b, ranges, len(df))
        if blend_weight == 'patch_quality':
            for row in rows:
                if (w[:, row] > 0).sum() == 2:
                    needed.update(range(row - 4, row + 5))
        assert sorted(video.frames) == sorted(needed)


def test_sparse_label_video_distance_gate_uses_full_overlap(tmp_path):
    d, red, df, bounds, _, _ = _quality_runs(tmp_path, bad=(42, 43), offset=3)
    for k, (_, _, start, end) in enumerate(bounds):
        run = d / f'segment_{k:02d}'
        propagate_shared_masks(run, np.load(run / 'masks_ref_shared.npy'), start, end, len(df),
                               str(run / 'masks_shared.zarr'), n_workers=1)
    kw = dict(max_dist=2, **LABEL_VIDEO_TRACES)
    full, _ = blend_segment_traces(d, df.copy(), None, red, None, **kw)
    sparse, _ = blend_segment_traces(d, df.loc[[42]].copy(), None, red, None, **kw)
    pd.testing.assert_frame_equal(sparse, full.loc[[42]], check_exact=True)


@pytest.mark.parametrize('name, damage', [('ref_mean.npy', 'missing'), ('ref_mean.npy', 'truncated'),
                                          ('masks_ref.npy', 'truncated'), ('masks_ref.npy', 'wrong_dtype')])
def test_damaged_third_patch_input_gives_consistent_recording_fallback(tmp_path, caplog, name, damage):
    d, red, df, *_ = _quality_runs(tmp_path, T=90)
    def blend(rows, weight):
        return blend_segment_traces(d, df.loc[rows].copy(), None, red, None, blend_weight=weight)[0]
    plain = blend([42, 70], 'plain')
    assert not blend([42], 'patch_quality').equals(plain.loc[[42]])
    path = d / 'segment_02' / name
    if damage == 'missing':
        path.unlink()
    elif damage == 'truncated':
        header_size = np.load(path, mmap_mode='r').offset
        with path.open('r+b') as stream:
            stream.truncate(header_size)
    else:
        np.save(path, np.load(path).astype(np.float32))
    for rows in ([42], [42, 70]):
        pd.testing.assert_frame_equal(blend(rows, 'patch_quality'), plain.loc[rows], check_exact=True)
    assert any(r.levelname == 'WARNING' and str(path) in r.message and "'plain'" in r.message for r in caplog.records)


def test_single_run_skips_patch_measurements(tmp_path, monkeypatch):
    from wbfm.utils.segmentation.util import utils_reference_segmentation as refseg
    d, red, df, *_ = _quality_runs(tmp_path, T=6)
    monkeypatch.setattr(refseg, 'patch_correlation_one_volume', lambda *args: pytest.fail('one contributing run'))
    plain, _ = blend_segment_traces(d, df.copy(), None, red, None)
    weighted, _ = blend_segment_traces(d, df.copy(), None, red, None, blend_weight='patch_quality')
    pd.testing.assert_frame_equal(weighted, plain, check_exact=True)


def test_six_volume_crossfade_uses_padded_median_and_renormalizes(tmp_path, monkeypatch):
    from wbfm.utils.segmentation.util import utils_reference_segmentation as refseg
    d, red, df, *_ = _quality_runs(tmp_path, T=6, segment_volumes=3, bad=(3, 6), offset=1)
    red[:, 0, 0, 0] = np.arange(6)

    def ncc(reference, volume, centroids, shifts, dz):
        t = int(volume[0, 0, 0])
        q = 1 if shifts[0, 1] == 1 else [1, 1, 1, 1, 0.75, 0][t]
        return np.full(len(centroids), q)

    monkeypatch.setattr(refseg, 'patch_correlation_one_volume', ncc)
    out, _ = blend_segment_traces(d, df.loc[[4]].copy(), None, red, None, blend_weight='patch_quality')
    mask = np.load(d / 'segment_00/masks_ref_shared.npy') == 1
    left = red[4][mask].sum(dtype=float)
    right = red[4][np.roll(mask, 1, axis=2)].sum(dtype=float)
    assert left != right
    # At t=4 the left window is [1,1,1,1,.75,0,0,0,0], so its factor is (.75-.5)/.4 = .625.
    # The right factor is 1. The underlying linear weights are 1/3 and 2/3.
    expected = (0.625 * left + 2 * right) / (0.625 + 2)
    assert out.loc[4, ('neuron_001', 'intensity_image')] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize('weight', ['plain', 'patch_quality'])
def test_missing_segment_manifest_warns_for_requested_quality(tmp_path, monkeypatch, caplog, weight):
    from wbfm.pipeline.traces import _blend_reference_segment_traces
    from wbfm.utils.segmentation.util import utils_reference_segmentation as refseg
    project = _fake_project(tmp_path, {'blend_weight': weight})
    (tmp_path / 'segments.npz').unlink()
    monkeypatch.setattr(refseg, 'reference_segmentation_dir', lambda cfg: tmp_path)
    assert _blend_reference_segment_traces(project, 'red', 'green', None, 0) == ('red', 'green')
    assert any(r.levelname == 'WARNING' and 'segments.npz' in r.message and 'patch_quality' in r.message
               for r in caplog.records) == (weight == 'patch_quality')


def test_legacy_manifest_warns_when_returning_stitched_traces(tmp_path, caplog):
    np.savez(tmp_path / 'segments.npz', n_total=3)
    red = pd.DataFrame({'trace': [11, 12, 13]})
    green = red + 2
    got = blend_segment_traces(tmp_path, red, green, object(), object(), blend_weight='patch_quality')
    assert got[0] is red and got[1] is green
    assert 'patch_quality' in caplog.text and 'stitched traces' in caplog.text


def test_patch_quality_without_its_inputs_is_plain_with_a_warning(tmp_path, caplog, monkeypatch):
    import logging
    d, red, df, b, r, n = _quality_runs(tmp_path)
    plain, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=2)
    (d / 'segment_01' / 'ref_mean.npy').unlink()            # e.g. outputs of an older step 1
    with caplog.at_level(logging.WARNING):
        out, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=2, blend_weight='patch_quality')
    pd.testing.assert_frame_equal(out, plain)
    assert any("'patch_quality'" in rec.getMessage() and 'ref_mean.npy' in rec.getMessage() for rec in caplog.records)
    # the label videos (rounded / per volume): no saved placement to measure, so 'plain' with a warning
    d, red, df, b, r, n = _two_runs(tmp_path / 'labels')
    plain, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=2, **LABEL_VIDEO_TRACES)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        out, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=2, blend_weight='patch_quality',
                                      **LABEL_VIDEO_TRACES)
    pd.testing.assert_frame_equal(out, plain)
    assert any('label videos' in rec.getMessage() for rec in caplog.records)
    # When even the shifts are missing, the config entry point uses those same label videos.
    from wbfm.pipeline.traces import _blend_reference_segment_traces
    from wbfm.utils.segmentation.util import utils_reference_segmentation as refseg
    (d / 'segment_01' / 'mask_shifts.npz').unlink()
    project = _fake_project(tmp_path, {'blend_weight': 'patch_quality'})
    project.red_data = red
    monkeypatch.setattr(refseg, 'reference_segmentation_dir', lambda cfg: d)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        out, _ = _blend_reference_segment_traces(project, df.copy(), None, ('z', 'x', 'y'), 0)
    pd.testing.assert_frame_equal(out, plain, check_exact=True)
    assert any('mask_shifts.npz' in rec.getMessage() for rec in caplog.records)
