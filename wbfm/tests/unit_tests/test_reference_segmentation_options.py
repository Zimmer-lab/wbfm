"""Options that keep the behaviour of the final pipeline (d1155635) by default, with the variants of 901122dc as
alternatives: flow_z_edge, z_support_min_quality, mask_depth_min_corr (step 1), reference_traces blend_gate (step 4),
and the warning for a kept curated selection after a step-1 rerun."""
import logging
import os
from types import SimpleNamespace

import numpy as np
import pytest

from wbfm.utils.segmentation.util import utils_reference_segmentation as R
from wbfm.utils.segmentation.util import utils_reference_segmentation_flow as F


def _parent_warp_volume(vol, flow_yx, z_field=None, grid=None, z_interp='linear'):
    """warp_volume of d1155635 (the final pipeline): every plane warped with its own field, then shifted in z, with z
    clamped to the volume and only the xy sampling in the validity mask."""
    nz, ny, nx = vol.shape
    gy, gx = F._grid((ny, nx)) if grid is None else grid
    per_plane = flow_yx.ndim == 4
    fz = (lambda z: flow_yx[z]) if per_plane else (lambda z: flow_yx)
    xy = np.stack([F.warp2d(vol[z], fz(z), cval=0.0, grid=(gy, gx)) for z in range(nz)])
    sy, sx = gy + flow_yx[..., 0, :, :], gx + flow_yx[..., 1, :, :]
    valid = (sy >= 0) & (sy <= ny - 1) & (sx >= 0) & (sx <= nx - 1)
    if z_field is None or not np.any(z_field):
        return xy, valid
    zz = np.clip(np.arange(nz, dtype=np.float32)[:, None, None] + z_field[None], 0, nz - 1)
    if z_interp == 'nearest':
        return np.take_along_axis(xy, np.rint(zz).astype(np.int64), axis=0), valid
    z0 = np.minimum(np.floor(zz).astype(np.int64), nz - 2)
    f = zz - z0
    return (1 - f) * np.take_along_axis(xy, z0, axis=0) + f * np.take_along_axis(xy, z0 + 1, axis=0), valid


@pytest.mark.parametrize('z_interp', ['linear', 'nearest'])
def test_clamped_z_edge_reproduces_the_parent_warp(z_interp):
    """With one field for all planes (where the per-plane re-indexing of 901122dc does not apply), the default
    'clamp' gives the warp of the final pipeline, including the planes whose z samples leave the volume."""
    rng = np.random.default_rng(1)
    vol = rng.uniform(0, 1000, (5, 16, 20)).astype(np.float32)
    flow = np.zeros((2, 16, 20), np.float32)
    flow[0], flow[1] = 1, -2          # integer: no difference between cv2's and scipy's interpolation weights
    z_field = rng.uniform(-0.9, 0.9, (16, 20)).astype(np.float32)
    new, valid_new = F.warp_volume(vol, flow, z_field, z_interp=z_interp)
    old, valid_old = _parent_warp_volume(vol, flow, z_field, z_interp=z_interp)
    inside = np.broadcast_to(valid_old, vol.shape)
    np.testing.assert_allclose(new[inside], old[inside], rtol=1e-5)
    np.testing.assert_equal(valid_new, np.broadcast_to(valid_old, vol.shape))
    # 'drop' (901122dc): same values, but the samples outside the volume in z have no weight
    dropped, valid_drop = F.warp_volume(vol, flow, z_field, z_interp=z_interp, z_edge='drop')
    np.testing.assert_allclose(dropped[inside], old[inside], rtol=1e-5)
    source_z = np.arange(5)[:, None, None] + (np.rint(z_field) if z_interp == 'nearest' else z_field)[None]
    outside = (source_z < 0) | (source_z > 4)
    assert outside[0].any() and outside[-1].any() and not outside[1:-1].any()
    np.testing.assert_equal(valid_drop, valid_new & ~outside)


def test_per_plane_fields_are_indexed_by_the_reference_plane():
    """The fix of 901122dc that stays: with per-plane fields, the field of the output (reference) plane moves the
    sample, not the field of the plane it is taken from (the parent mixed those)."""
    zz, yy, xx = np.indices((4, 8, 12))
    vol = (100 * zz + xx).astype(np.float32)
    f = np.zeros((4, 2, 8, 12), np.float32)
    f[:, 1] = zz                  # plane z moves by z px in x
    v, _ = F.warp_volume(vol, f, np.full((8, 12), 1.0))
    assert v[1, 3, 5] == pytest.approx(200 + 5 + 1)         # source plane 2, field of plane 1
    old, _ = _parent_warp_volume(vol, f, np.full((8, 12), 1.0))
    assert old[1, 3, 5] == pytest.approx(200 + 5 + 2)       # the parent: field of plane 2


def test_unknown_z_edge_is_refused():
    with pytest.raises(ValueError, match='z edge'):
        F.warp_volume(np.zeros((3, 4, 4), np.float32), np.zeros((2, 4, 4), np.float32), np.ones((4, 4)),
                      z_edge='mirror')
    with pytest.raises(ValueError, match='flow_z_edge'):
        R.run_reference_segmentation('unused', 0, 1, 'unused', flow_z_edge='mirror')


def _parent_z_shifts_per_volume(z_window_shifts, window_starts, window, n_t, centers, active):
    """z_shifts_per_volume of d1155635."""
    wc = window_starts + (window - 1) / 2
    tt = np.arange(n_t)
    out = np.full((n_t, len(centers)), np.nan, dtype=np.float32)
    for j in np.flatnonzero(active):
        v = z_window_shifts[:, j]
        g = ~np.isnan(v)
        if g.any():
            out[:, j] = np.interp(tt, wc[g], v[g])
    q = np.where(np.isnan(out), np.nan, 1.0)
    filled, _ = R.fill_tile_shifts(out[..., None], q, centers, active)
    return np.nan_to_num(filled[..., 0]).astype(np.float32)


def test_z_support_gate_off_reproduces_the_parent_z_shifts():
    rng = np.random.default_rng(2)
    n_w, window = 8, 5
    centers = np.array([[y, x] for y in (32., 96.) for x in (32., 96., 160.)])
    active = np.array([True, True, False, True, True, False])
    shifts = rng.uniform(-4, 4, (n_w, len(centers))).astype(np.float32)
    quality = rng.uniform(0, 1, shifts.shape).astype(np.float32)
    shifts[2, 0] = shifts[5, 3] = np.nan
    shifts[3, 1] = 4.0                     # at the bound of the search range
    starts = np.arange(n_w) * window
    old = _parent_z_shifts_per_volume(shifts, starts, window, n_w * window, centers, active)
    new, support = R.z_shifts_per_volume(shifts, quality, starts, window, n_w * window, centers, active,
                                         return_support=True)
    np.testing.assert_allclose(new, old, atol=1e-6)
    assert support.all()
    # the gate of 901122dc: low-quality / out-of-range windows are not interpolated, and they are unsupported
    gated, support = R.z_shifts_per_volume(shifts, quality, starts, window, n_w * window, centers, active,
                                           return_support=True, min_quality=0.8)
    assert not np.allclose(gated, old)
    passes = np.isfinite(shifts) & (quality >= 0.8) & (np.abs(shifts) < 4 - 1e-4)
    np.testing.assert_equal(support[::window], passes & active)


def _depth_video(tmp_path, movie):
    import zarr
    video = str(tmp_path / 'video.zarr')
    zarr.save(video, movie)
    return video


@pytest.mark.parametrize('centroid, shift_yx, dz', [
    ((2, 20, 0.5), (0, -2), 0),        # at the left border, moving further out
    ((2, 0, 20), (-1.5, 0), 0),        # at the top border
    ((2, 39, 39), (1, 2), 0),          # in the far corner, moving out
    ((0, 20, 20), (0, 0), -0.3),       # bottom plane, z shift outwards
    ((4, 20, 20), (0, 0), 0.4),        # top plane, z shift outwards
])
def test_depth_quality_measures_masks_at_the_border(tmp_path, centroid, shift_yx, dz):
    """Masks at the border are measured with a patch moved inside both images (before: no full patch, always
    failed)."""
    from scipy import ndimage
    rng = np.random.default_rng(3)
    ref = ndimage.gaussian_filter(rng.uniform(0, 1000, (5, 40, 40)), (0, 1.5, 1.5)).astype(np.float32)
    # the moved volume: content at r + shift, rounded shifts only (exact)
    vol = np.roll(ref, (int(round(shift_yx[0])), int(round(shift_yx[1]))), axis=(1, 2)) \
        if float(shift_yx[0]).is_integer() else ndimage.shift(ref, (0,) + tuple(shift_yx), order=1, mode='nearest')
    video = _depth_video(tmp_path, np.stack([vol]))
    q = R.mask_depth_quality(video, 0, ref, np.array([centroid], float), np.array([[shift_yx]], float),
                             np.array([[dz]], float), np.ones((1, 1), bool))
    assert np.isfinite(q[0, 0]) and q[0, 0] > 0.95


def test_depth_quality_still_detects_a_wrong_depth_near_the_border(tmp_path):
    from scipy import ndimage
    rng = np.random.default_rng(4)
    ref = ndimage.gaussian_filter(rng.uniform(0, 1000, (5, 40, 40)), (0, 1.5, 1.5)).astype(np.float32)
    vol = ref.copy()
    vol[2] = ref[2, ::-1]          # the mask's plane no longer matches
    video = _depth_video(tmp_path, np.stack([vol]))
    q = R.mask_depth_quality(video, 0, ref, np.array([[2, 20, 1.0]]), np.zeros((1, 1, 2)), np.zeros((1, 1)),
                             np.ones((1, 1), bool))
    assert q[0, 0] < 0.5


def test_new_step1_options_reach_the_runs_and_their_cache_key(tmp_path, monkeypatch):
    """segment_video_using_reference passes the options (defaults: clamp, both gates off) to every run, so they are in
    run_params.json; a run made with other values is not reused."""
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segments
    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=20)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    seg = cfg.get_segmentation_config()
    prep = cfg.get_preprocessing_config()
    prep.config['bounding_boxes_fname'] = None
    captured = []

    class SettingsCaptured(Exception):
        pass

    def inspect(*args, **kwargs):
        captured.append(kwargs)
        raise SettingsCaptured()
    monkeypatch.setattr(segments, 'run_reference_segmentation_in_segments', inspect)
    for params in (dict(segment_volumes=8),
                   dict(segment_volumes=8, flow_z_edge='drop', z_support_min_quality=0.8, mask_depth_min_corr=0.5)):
        seg.config['reference_segmentation_params'] = params
        with pytest.raises(SettingsCaptured):
            R.segment_video_using_reference(prep, seg, cfg)
    default, changed = captured
    assert (default['flow_z_edge'], default['z_support_min_quality'], default['mask_depth_min_corr']) == \
           ('clamp', None, None)
    assert (changed['flow_z_edge'], changed['z_support_min_quality'], changed['mask_depth_min_corr']) == \
           ('drop', 0.8, 0.5)
    # the cache key: run_provenance of the run kwargs (as run_reference_segmentation_in_segments makes it)
    video = tmp_path / 'video_store'
    video.write_bytes(b'0')
    run_kw = lambda kw: {k: v for k, v in kw.items() if k not in ('overlap', 'segment_volumes', 'min_iou',
                                                                   'link_volumes', 'link_reid', 'shared_max_dev',
                                                                   'shared_cut_overlaps', 'shared_centre',
                                                                   'shared_centre_tol', 'carry_runs',
                                                                   'carry_kwargs', 'reid_kwargs', 'n_total', 'n_workers',
                                                                   'masks_out_fname', 'tracks_out_fname')}
    prov = segments.run_provenance(str(video), 0, 8, run_kw(default))
    assert prov['params']['flow_z_edge'] == "'clamp'" and prov['params']['mask_depth_min_corr'] == 'None'
    run = tmp_path / 'segment_00'
    run.mkdir()
    segments.write_run_provenance(run, prov)
    segments.check_cached_run(run, prov)
    for key, value in (('flow_z_edge', 'drop'), ('z_support_min_quality', 0.8), ('mask_depth_min_corr', 0.5)):
        with pytest.raises(ValueError, match=key):
            segments.check_cached_run(run, segments.run_provenance(str(video), 0, 8,
                                                                   {**run_kw(default), key: value}))


def test_motion_records_the_z_options(tmp_path, monkeypatch):
    """The run saves flow_z_edge and the z-support threshold with its motion; the reference builder gets z_edge."""
    import zarr
    from concurrent.futures import ThreadPoolExecutor
    from scipy import ndimage
    monkeypatch.setattr(R, 'process_pool', lambda *args, **kw: ThreadPoolExecutor(1))
    vol = np.zeros((8, 64, 64), np.float32)
    for y, x in [(18, 19), (25, 30), (22, 38), (31, 24)]:
        vol[3, y, x] = 4000
    vol = ndimage.gaussian_filter(vol, (.5, 1, 1))
    video = str(tmp_path / 'video.zarr')
    zarr.save(video, np.stack([vol] * 10))
    seen = {}

    class Checked(Exception):
        pass

    def check(*args, **kw):
        seen.update(kw)
        raise Checked()
    monkeypatch.setattr(F, 'build_registered_reference_flow', check)
    for opts in ({}, dict(flow_z_edge='drop', z_support_min_quality=0.8)):
        with pytest.raises(Checked):
            R.run_reference_segmentation(video, 0, 10, tmp_path / 'run', motion_model='flow', flow_slabs=0,
                                         n_workers=1, **opts)
        m = np.load(tmp_path / 'run' / 'motion.npz')
        assert str(m['flow_z_edge']) == seen['z_edge'] == opts.get('flow_z_edge', 'clamp')
        q = float(m['z_support_min_quality'])
        assert (np.isnan(q) and 'z_support_min_quality' not in opts) or q == opts['z_support_min_quality']
        if not opts:
            assert m['z_support'].all()


def _selection_cfg(tmp_path, selected):
    (tmp_path / 'auto.h5').write_text('new')
    cfg = SimpleNamespace(config=dict(final_3d_tracks_df=selected), logger=logging.getLogger('selection_test'),
                          update_self_on_disk=lambda: None)
    cfg.resolve_relative_path = lambda p: str(tmp_path / p)
    cfg.resolve_relative_path_from_config = lambda key: (str(tmp_path / cfg.config[key]) if cfg.config.get(key)
                                                          else None)
    return cfg


def test_kept_selection_older_than_step1_output_is_a_warning(tmp_path, caplog):
    from wbfm.utils.tracklets.utils_identity_tracklets import select_automatic_output_if_unset
    curated = tmp_path / 'curated.h5'
    curated.write_text('curated')
    cfg = _selection_cfg(tmp_path, 'curated.h5')
    os.utime(curated, (1e9, 1e9))                       # made before the step-1 output just written
    with caplog.at_level(logging.INFO, logger='selection_test'):
        select_automatic_output_if_unset(cfg, 'final_3d_tracks_df', 'auto.h5')
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and str(curated) in warnings[0].getMessage()
    assert 'labels' in warnings[0].getMessage()
    assert cfg.config['final_3d_tracks_df'] == 'curated.h5'        # nothing switched
    assert curated.read_text() == 'curated'


def test_kept_selection_newer_than_step1_output_is_info(tmp_path, caplog):
    """E.g. tracklets rewritten from unchanged step-1 tracks after the curation: no warning."""
    from wbfm.utils.tracklets.utils_identity_tracklets import select_automatic_output_if_unset
    cfg = _selection_cfg(tmp_path, 'curated.h5')
    source = tmp_path / 'step1_tracks.h5'
    source.write_text('tracks')
    os.utime(source, (1e9, 1e9))
    (tmp_path / 'curated.h5').write_text('curated')
    with caplog.at_level(logging.INFO, logger='selection_test'):
        select_automatic_output_if_unset(cfg, 'final_3d_tracks_df', 'auto.h5', labels_source=source)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any('Keeping selected' in r.getMessage() for r in caplog.records)
    # nothing selected (or the selection is gone): the automatic output is selected
    cfg = _selection_cfg(tmp_path, None)
    select_automatic_output_if_unset(cfg, 'final_3d_tracks_df', 'auto.h5')
    assert cfg.config['final_3d_tracks_df'] == 'auto.h5'


@pytest.mark.parametrize('blend_gate', ['xy_median', 'xy_median_and_z', '3d_per_volume'])
def test_blend_gate_reaches_blend_segment_traces(tmp_path, monkeypatch, blend_gate):
    from wbfm.tests.unit_tests.test_reference_segmentation_subpixel import _fake_project
    from wbfm.pipeline.traces import _blend_reference_segment_traces
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segs
    calls, fail = [], {}

    def fake(*args, **kw):
        calls.append(kw)
        if fail and kw['placement'] != 'rounded':
            raise NotImplementedError('carried masks')
        return 'red', 'green'
    monkeypatch.setattr(segs, 'blend_segment_traces', fake)
    monkeypatch.setattr(R, 'reference_segmentation_dir', lambda cfg: tmp_path)
    # (no offset: the fake returns no tables; an offset alone does not make the measurement explicit either)
    given = dict(offset=None) if blend_gate == 'xy_median' else dict(blend_gate=blend_gate, offset=None)
    _blend_reference_segment_traces(_fake_project(tmp_path, given), 'r', 'g', None, 0)
    assert calls[-1]['blend_gate'] == blend_gate and calls[-1]['placement'] == 'subpixel'
    # the label-video fallback keeps the gate (setting only blend_gate does not make the measurement explicit)
    fail['on'] = True
    calls.clear()
    _blend_reference_segment_traces(_fake_project(tmp_path, given), 'r', 'g', None, 0)
    assert len(calls) == 2 and calls[1]['placement'] == 'rounded' and calls[1]['blend_gate'] == blend_gate


def test_unknown_blend_gate_is_refused(tmp_path, monkeypatch):
    from wbfm.tests.unit_tests.test_reference_segmentation_subpixel import _fake_project
    from wbfm.pipeline.traces import _blend_reference_segment_traces
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import blend_segment_traces
    monkeypatch.setattr(R, 'reference_segmentation_dir', lambda cfg: tmp_path)
    with pytest.raises(ValueError, match='Unknown reference_traces options'):
        _blend_reference_segment_traces(_fake_project(tmp_path, dict(gate='3d')), 'r', 'g', None, 0)
    with pytest.raises(ValueError, match='blend_gate'):
        blend_segment_traces(tmp_path, None, None, None, None, blend_gate='3d')


def test_summed_source_reaches_flow_and_stardist(tmp_path, monkeypatch):
    """Check the actual motion projections and the registered volume sent to StarDist on a static movie."""
    from concurrent.futures import ThreadPoolExecutor
    import pandas as pd
    import zarr
    from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util import utils_model, utils_pipeline

    red = np.full((5, 64, 64), 100, np.uint16)
    green = np.full_like(red, 70)
    for z, y, x in [(1, 21, 21), (2, 24, 41), (3, 37, 29)]:
        red[z, y-2:y+2, x-2:x+2] += 2000
        green[z, y-1:y+3, x:x+4] += 1000
    sp = make_synthetic_project(tmp_path, num_frames=10)
    for color, channel in [('red', red), ('green', green)]:
        zarr.save(str(sp.project_dir / 'dat' / f'{color}.zarr'), np.stack([channel] * 10))
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    seg = cfg.get_segmentation_config()
    seg.config.update(segmentation_type='reference_propagation',
                      reference_segmentation_params=dict(segment_volumes=None, track_z=False, flow_slabs=0, n_workers=1))
    seg.config['segmentation_params']['sum_red_and_green_channels'] = True

    expected = red + green
    motion = F.estimate_flow_motion

    def check_motion(mips, *args, **kwargs):
        np.testing.assert_array_equal(mips, np.stack([expected.max(axis=0)] * 10))
        return motion(mips, *args, **kwargs)

    def check_reference(volume, model):
        np.testing.assert_allclose(volume[:, 16:-16, 16:-16], expected[:, 16:-16, 16:-16], atol=0.01)
        labels = np.zeros(red.shape, np.uint16)
        labels[1, 19:23, 19:23] = 1
        return labels

    monkeypatch.setattr(R, 'process_pool', lambda *args, **kwargs: ThreadPoolExecutor(1))
    monkeypatch.setattr(F, 'estimate_flow_motion', check_motion)
    monkeypatch.setattr(utils_pipeline, 'initialize_stardist_model', lambda *args, **kwargs: object())
    monkeypatch.setattr(utils_model, 'segment_with_stardist_3d', check_reference)
    monkeypatch.setattr(utils_pipeline, 'perform_post_processing_3d', lambda labels, *a, **kw: labels)
    R.segment_video_using_reference(cfg.get_preprocessing_config(), seg, cfg)
    masks = zarr_reader_folder_or_zipstore(seg.resolve_relative_path_from_config('output_masks'))
    metadata = pd.read_pickle(seg.resolve_relative_path_from_config('output_metadata'))
    first_mask = masks[0] == 1
    assert first_mask.any()
    assert metadata[0].loc[1, 'total_brightness'] == red[first_mask].sum()


def test_reference_channel_config_and_cache(tmp_path):
    from pathlib import Path
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.external.utils_zarr import SummedZarrVideos
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segments

    sp = make_synthetic_project(tmp_path, num_frames=10)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    seg, prep = cfg.get_segmentation_config(), cfg.get_preprocessing_config()
    prep.config['bounding_boxes_fname'] = None
    red, green = (str(sp.project_dir / 'dat' / f'{ch}.zarr') for ch in ('red', 'green'))
    red += os.sep  # the exact absolute string belongs to the legacy cache key
    prep.config['preprocessed_red_fname'] = red
    prep.update_self_on_disk()

    for summed, green_only, expected in [(False, False, red), (True, False, SummedZarrVideos(red, green)),
                                         (False, True, green)]:
        seg.config['segmentation_params']['sum_red_and_green_channels'] = summed
        cfg.config['dataset_params']['segment_and_track_on_green_channel'] = green_only
        assert R.preflight_reference_segmentation(seg, cfg)[1] == expected

    source = SummedZarrVideos(red, green)
    single = segments.run_provenance(red, 0, 10, {})
    summed = segments.run_provenance(source, 0, 10, {})
    assert single['video'] == red and single['params'] == {}
    assert summed['params']['sum_red_and_green_channels'] == 'True'
    assert summed['video'] == [red, green]
    segments.write_run_provenance(tmp_path, single)
    segments.check_cached_run(tmp_path, single)
    with pytest.raises(ValueError, match='input video'):
        segments.check_cached_run(tmp_path, summed)
    segments.write_run_provenance(tmp_path, summed)
    segments.check_cached_run(tmp_path, summed)
    with pytest.raises(ValueError, match='input video'):
        segments.check_cached_run(tmp_path, single)
    for path in (red, green):
        (Path(path) / '.zarray').touch()
        changed = segments.run_provenance(source, 0, 10, {})
        with pytest.raises(ValueError, match='input video'):
            segments.check_cached_run(tmp_path, changed)
        segments.write_run_provenance(tmp_path, changed)


def test_summed_reader_does_not_wrap_uint16(tmp_path):
    import numpy as np
    import zarr
    from wbfm.utils.external.utils_zarr import SummedZarrVideos, zarr_reader_folder_or_zipstore
    paths = {}
    for color, value in [('red', 40000), ('green', 30000)]:
        paths[color] = str(tmp_path / f'{color}.zarr')
        z = zarr.open(paths[color], mode='w', shape=(2, 2, 3, 3), chunks=(1, 2, 3, 3), dtype='uint16')
        z[:] = value
    summed = zarr_reader_folder_or_zipstore(SummedZarrVideos(**paths))
    volume = summed[0]
    assert summed.dtype == np.uint32 and volume.dtype == np.uint32
    assert int(volume.max()) == 70000
