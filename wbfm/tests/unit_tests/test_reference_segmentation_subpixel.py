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
    return SimpleNamespace(project_config=cfg, is_single_channel=True, red_data=None, green_data=None)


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
