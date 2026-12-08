"""Options that keep the behaviour of the final pipeline (d1155635) by default, with the variants of 901122dc as
alternatives: flow_z_edge, z_support_min_quality, mask_depth_min_corr (step 1), reference_traces blend_gate (step 4),
and the warning for a kept curated selection after a step-1 rerun; the options of 2026-12-08 (off by default): the
noise-aware depth gate mask_depth_min_expected_corr (step 1) and reference_traces blend_weight (step 4)."""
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
                   dict(segment_volumes=8, flow_z_edge='drop', z_support_min_quality=0.8, mask_depth_min_corr=0.5,
                        mask_depth_min_expected_corr=0.9, mask_depth_noise_coef=[1.6, -3.7]),
                   dict(segment_volumes=8, mask_depth_min_expected_corr=0.9, mask_depth_noise_coef=[1.6, -3.7])):
        seg.config['reference_segmentation_params'] = params
        with pytest.raises(SettingsCaptured):
            R.segment_video_using_reference(prep, seg, cfg)
    default, changed, alone = captured
    assert (default['flow_z_edge'], default['z_support_min_quality'], default['mask_depth_min_corr'],
            default['mask_depth_min_expected_corr']) == ('clamp', None, None, None)
    assert (changed['flow_z_edge'], changed['z_support_min_quality'], changed['mask_depth_min_corr'],
            changed['mask_depth_min_expected_corr']) == ('drop', 0.8, 0.5, 0.9)
    # without mask_depth_min_corr it has no effect, so it does not change the runs' cache key either
    assert alone['mask_depth_min_expected_corr'] is None and alone == default
    assert 'mask_depth_noise_coef' not in default and changed['mask_depth_noise_coef'] == (1.6, -3.7)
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
    # A run cached before mask_depth_min_expected_corr existed is reused when the option has no effect.
    old = dict(prov, params={k: v for k, v in prov['params'].items() if k != 'mask_depth_min_expected_corr'})
    segments.write_run_provenance(run, old)
    segments.check_cached_run(run, prov)
    segments.check_cached_run(run, segments.run_provenance(
        str(video), 0, 8, {**run_kw(default), 'mask_depth_min_expected_corr': 0.9}))


def test_noise_cache_compares_effective_settings_on_both_sides(tmp_path):
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segments
    video = tmp_path / 'video'
    video.touch()

    def provenance(**options):
        return segments.run_provenance(str(video), 0, 8, options)

    active = dict(mask_depth_min_corr=0.5, mask_depth_min_expected_corr=0.9)
    for a, b in [({}, dict(mask_depth_min_expected_corr=0.9, mask_depth_noise_coef=[1, 2])),
                 (dict(mask_depth_min_corr=0.5), dict(mask_depth_min_corr=0.5, mask_depth_noise_coef=[1, 2])),
                 (active, dict(active, mask_depth_noise_coef=None))]:
        for saved, current in ((a, b), (b, a)):
            segments.write_run_provenance(tmp_path, provenance(**saved))
            segments.check_cached_run(tmp_path, provenance(**current))
    for key, value in [('mask_depth_min_expected_corr', 0.8), ('mask_depth_noise_coef', (1.6, -3.7))]:
        with pytest.raises(ValueError, match=key):
            segments.check_cached_run(tmp_path, provenance(**dict(active, **{key: value})))
    old_auto = provenance(**active)
    del old_auto['depth_noise_calibration']
    segments.write_run_provenance(tmp_path, old_auto)
    with pytest.raises(segments._StaleInput, match='calibration'):
        segments.check_cached_run(tmp_path, provenance(**active))


def test_segmented_api_fingerprints_normalized_depth_settings(tmp_path, monkeypatch):
    import json
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segments
    video = tmp_path / 'video'
    video.touch()
    run = tmp_path / 'segment_00'
    run.mkdir()
    for artifact in ('tracks.h5', 'motion.npz', 'mask_shifts.npz', 'masks_ref.npy'):
        (run / artifact).touch()
    check = segments.check_cached_run

    class CacheHit(Exception):
        pass

    def check_and_stop(directory, prov):
        if not (directory / 'run_params.json').exists():
            segments.write_run_provenance(directory, prov)
        check(directory, prov)
        raise CacheHit

    monkeypatch.setattr(segments, 'check_cached_run', check_and_stop)

    def resume(coef, threshold=0.9):
        segments.run_reference_segmentation_in_segments(str(video), 0, 3, tmp_path, mask_depth_min_corr=0.5,
                                                       mask_depth_min_expected_corr=threshold,
                                                       mask_depth_noise_coef=coef)
    slope = 2.000000001
    with pytest.raises(CacheHit):
        resume(np.array([slope, -7.0]))
    with pytest.raises(ValueError, match='mask_depth_noise_coef'):
        resume(np.array([2.000000002, -7.0]))
    for coef in ([slope, -7], (slope, -7)):
        with pytest.raises(CacheHit):
            resume(coef, threshold='0.9')
    with (run / 'run_params.json').open() as stream:
        legacy = json.load(stream)
    del legacy['depth_noise_calibration']
    # Old tuples could lose precision too. This printed value is identical to the new key for a different slope.
    legacy['params']['mask_depth_noise_coef'] = repr((np.float32(2.0000002), -7.0))
    segments.write_run_provenance(run, legacy)
    current = segments.run_provenance(str(video), 0, 3, dict(mask_depth_min_corr=0.5,
                                     mask_depth_min_expected_corr=0.9, mask_depth_noise_coef=(2.0000002, -7.0)))
    assert float(np.float32(2.0000002)) != 2.0000002
    with pytest.raises(segments._StaleInput, match='cache format'):
        check(run, current)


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
    given = {} if blend_gate == 'xy_median' else dict(blend_gate=blend_gate)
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


# --- noise-aware depth gate (mask_depth_min_expected_corr) -------------------------------------------------------

def _parent_mask_depth_quality(video_fname, start, reference, centroids, shifts, shifts_z, ok, half_patch: int = 7):
    """mask_depth_quality of 47e72acf (before patch_correlation_one_volume), verbatim apart from this docstring."""
    from scipy import ndimage
    from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
    quality = np.full(ok.shape, np.nan, np.float32)
    if not ok.any():
        return quality
    nz, ny, nx = reference.shape
    image = zarr_reader_folder_or_zipstore(video_fname)
    hy, hx = min(half_patch, (ny - 1) // 2), min(half_patch, (nx - 1) // 2)
    yy, xx = np.mgrid[-hy:hy + 1, -hx:hx + 1]
    offsets_yx = np.stack([yy.ravel(), xx.ravel()]).astype(np.float32)          # (2, n_px)
    centroids = np.asarray(centroids, np.float64).reshape(-1, 3)
    lim = np.array([[hy, ny - 1 - hy], [hx, nx - 1 - hx]], dtype=np.float64)    # allowed patch centres per axis

    def patch_centres(c_yx, d_yx):
        a, b = lim[:, :1], lim[:, 1:]
        lo, hi = np.maximum(a, a - d_yx), np.minimum(b, b - d_yx)
        return np.where(lo <= hi, np.clip(c_yx, lo, hi), np.clip(c_yx, a, b))

    n_px = offsets_yx.shape[1]
    for i in np.flatnonzero(ok.any(1)):
        masks = np.flatnonzero(ok[i])
        vol, image = R._read_volume(video_fname, image, start + i)
        d_yx = np.asarray(shifts[i, masks], np.float64).T                      # (2, n)
        p_yx = patch_centres(centroids[masks, 1:].T, d_yx)
        ref_pts = np.empty((3, len(masks), n_px), np.float32)
        ref_pts[0] = centroids[masks, 0][:, None]
        ref_pts[1:] = p_yx[:, :, None] + offsets_yx[:, None, :]
        vol_pts = ref_pts.copy()
        vol_pts[0] = np.clip(ref_pts[0] + np.asarray(shifts_z[i, masks], np.float32)[:, None], 0, nz - 1)
        vol_pts[1:] += d_yx[:, :, None].astype(np.float32)
        template = ndimage.map_coordinates(reference, ref_pts, order=1, mode='constant', cval=np.nan,
                                           output=np.float32)
        sampled = ndimage.map_coordinates(vol, vol_pts, order=1, mode='constant', cval=np.nan, output=np.float32)
        valid = np.isfinite(template) & np.isfinite(sampled)
        count = valid.sum(1)
        a = np.where(valid, template, 0)
        b = np.where(valid, sampled, 0)
        a = np.where(valid, a - (a.sum(1) / np.maximum(count, 1))[:, None], 0)
        b = np.where(valid, b - (b.sum(1) / np.maximum(count, 1))[:, None], 0)
        den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
        usable = (count >= min(100, n_px)) & (den > 0)
        quality[i, masks[usable]] = (a[usable] * b[usable]).sum(1) / den[usable]
    return quality


@pytest.mark.parametrize('dtype', [np.uint16, np.float32])
def test_depth_quality_is_the_parents_bit_for_bit(tmp_path, dtype):
    """mask_depth_quality now runs through patch_correlation_one_volume (shared with the step-4 patch quality); its
    output is the one of 47e72acf exactly, including masks at the border, flat patches and masks not ok."""
    from scipy import ndimage
    rng = np.random.default_rng(5)
    ref = ndimage.gaussian_filter(rng.uniform(0, 1000, (6, 40, 48)), (0, 1.5, 1.5)).astype(np.float32)
    ref[4, :20, :20] = 300                                          # a flat patch
    movie = np.stack([np.roll(ref, (t % 3 - 1, t % 2), axis=(1, 2)) + rng.normal(0, 30, ref.shape)
                      for t in range(5)]).clip(0).astype(dtype)
    video = _depth_video(tmp_path, movie)
    n = 30
    cents = np.column_stack([rng.uniform(0, 5.4, n), rng.uniform(-1, 40, n), rng.uniform(-1, 48, n)])
    cents[0] = (4, 8, 8)
    shifts = rng.uniform(-3, 3, (5, n, 2))
    shifts_z = rng.uniform(-1, 1, (5, n))
    ok = rng.random((5, n)) < 0.8
    ok[2] = False
    new = R.mask_depth_quality(video, 0, ref, cents, shifts, shifts_z, ok)
    old = _parent_mask_depth_quality(video, 0, ref, cents, shifts, shifts_z, ok)
    np.testing.assert_array_equal(new, old)
    assert np.isfinite(new).sum() > 50 and np.isnan(new[:, 0]).all() and np.isnan(new[2]).all()


def _noise_masks(rng, n, a=2.0, c=-7.0, n_misplaced=0):
    """Masks with brightness b, contrast ct and the median depth correlation of a correct placement under the
    noise law sigma^2 = exp(a log b + c) (with a little scatter); n_misplaced of them correlate poorly anyway."""
    b = np.exp(rng.uniform(np.log(100), np.log(600), n))
    ct = rng.uniform(5, 60, n)
    sigma2 = np.exp(a * np.log(b) + c + rng.normal(0, 0.3, n))
    r = np.sqrt(ct ** 2 / (ct ** 2 + sigma2))
    r[:n_misplaced] = rng.uniform(0.1, 0.4, n_misplaced)
    return r, b, ct


@pytest.mark.parametrize('flat_reference', [True, False])
def test_constant_float32_valid_patch_has_neutral_weight(flat_reference):
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import patch_quality_factor
    flat = np.full((1, 20, 20), np.float32(100.1))
    texture = np.random.default_rng(42).normal(size=flat.shape).astype(np.float32)
    texture[:, :, :6] = np.nan  # only the paired finite samples enter the constancy check
    a, b = (flat, texture) if flat_reference else (texture, flat)
    q = R.patch_correlation_one_volume(a, b, [[0, 10, 10]], [[0, 0]], [0])
    assert np.isnan(q[0])
    assert patch_quality_factor(q[:, None])[0, 0] == 1


def test_plain_depth_cut_keeps_historical_constant_patch_ncc(tmp_path):
    ref = np.full((2, 20, 20), np.float32(100.1))
    video = _depth_video(tmp_path, ref[None])
    args = (video, 0, ref, [[0, 10, 10]], np.zeros((1, 1, 2)), np.zeros((1, 1)), np.ones((1, 1), bool))
    parent = _parent_mask_depth_quality(*args)
    assert parent.item() == 1.0
    assert R.mask_depth_quality(*args).tobytes() == parent.tobytes()
    assert np.isnan(R.mask_depth_quality(*args, reject_constant=True)).all()


@pytest.mark.parametrize('threshold', [float('nan'), float('inf'), -0.1, 1.1])
def test_invalid_active_noise_threshold_rejected_before_run(tmp_path, threshold):
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segments
    for runner in (R.run_reference_segmentation, segments.run_reference_segmentation_in_segments):
        with pytest.raises(ValueError, match='mask_depth_min_expected_corr'):
            runner('unopened-video', 0, 8, tmp_path / 'out', mask_depth_min_corr=0.5,
                   mask_depth_min_expected_corr=threshold)
    assert not (tmp_path / 'out').exists()


def test_noise_fit_recovers_the_noise_law():
    rng = np.random.default_rng(6)
    r, b, ct = _noise_masks(rng, 200)
    np.testing.assert_allclose(R.fit_depth_noise(r, b, ct, trim=None), [2.0, -7.0], atol=0.25)
    np.testing.assert_allclose(R.fit_depth_noise(r, b, ct), [2.0, -7.0], atol=0.25)
    # plain least squares (trim None) is the prototype's fit: log(c^2 (1 / r^2 - 1)) against log b
    use = (r > .05) & (r < .999)
    expected = np.polyfit(np.log(b[use]), np.log(ct[use] ** 2 * (1 / r[use] ** 2 - 1)), 1)
    np.testing.assert_allclose(R.fit_depth_noise(r, b, ct, trim=None), expected, rtol=1e-8)
    # misplaced masks (low correlation for another reason) pull plain least squares up, not the trimmed fit
    r, b, ct = _noise_masks(rng, 200, n_misplaced=30)
    true_sigma2 = np.exp(2.0 * np.log(b) - 7.0)
    err = lambda coef: np.median(np.abs(coef[0] * np.log(b) + coef[1] - np.log(true_sigma2)))
    assert err(R.fit_depth_noise(r, b, ct)) < 0.2 < err(R.fit_depth_noise(r, b, ct, trim=None))
    # the expected correlation of a correct placement
    coef = R.fit_depth_noise(r, b, ct)
    re = R.expected_depth_corr(coef, b, ct)
    assert np.median(np.abs(re[30:] - r[30:])) < 0.03
    assert np.isnan(R.expected_depth_corr(coef, [0.0, -1.0], [10.0, 10.0])).all()
    # too few usable masks: no fit
    assert R.fit_depth_noise(r[:R.DEPTH_NOISE_MIN_MASKS - 1], b[:19], ct[:19]) is None
    assert R.fit_depth_noise(np.full(50, np.nan), b[:50], ct[:50]) is None


def test_mask_patch_contrast_definitions():
    """b: mean of the 3 x 3 px at the rounded centroid in its plane; c: standard deviation of the 15 x 15 px patch;
    both cut at the image border (the prototype's definitions)."""
    rng = np.random.default_rng(7)
    ref = rng.uniform(0, 100, (4, 30, 30)).astype(np.float32)
    b, c = R.mask_patch_contrast(ref, np.array([[1.4, 10.6, 12.5], [3.0, 0.2, 29.0]]))
    assert b[0] == pytest.approx(ref[1, 10:13, 11:14].mean()) and c[0] == pytest.approx(ref[1, 4:19, 5:20].std())
    assert b[1] == pytest.approx(ref[3, 0:2, 28:30].mean()) and c[1] == pytest.approx(ref[3, 0:8, 22:30].std())


def test_noise_aware_depth_gate_spares_dim_masks_only(tmp_path, caplog):
    """The plain cut leaves out every mask-volume below min_corr; the noise-aware gate only those of masks whose
    expected correlation is high (bright, contrasted), so a dim mask with a low correlation keeps its volumes."""
    rng = np.random.default_rng(8)
    n_m, n_t = 60, 10
    nz, ny, nx = 3, 40, 16 * n_m
    ref = np.full((nz, ny, nx), 100, np.float32)
    cents = np.array([[1, 20, 8 + 16 * m] for m in range(n_m)], float)
    r, b, ct = _noise_masks(rng, n_m)
    for m in range(n_m):        # a patch with the drawn brightness and contrast (a checkerboard)
        patch = np.where((np.indices((15, 15)).sum(0) % 2) == 0, 1.0, -1.0) * ct[m]
        ref[1, 13:28, 16 * m + 1:16 * m + 16] = b[m] + patch
    b_ref, c_ref = R.mask_patch_contrast(ref, cents)
    # depth correlations around the expected ones; mask 0 bright but misplaced, the dimmest mask below 0.5 anyway
    dq = np.clip(np.sqrt(c_ref ** 2 / (c_ref ** 2 + np.exp(2.0 * np.log(b_ref) - 7.0)))[None]
                 + rng.normal(0, 0.03, (n_t, n_m)), -1, 1).astype(np.float32)
    bright = int(np.argmax(c_ref ** 2 / np.exp(2.0 * np.log(b_ref) - 7.0)))
    dim = int(np.argmin(c_ref ** 2 / np.exp(2.0 * np.log(b_ref) - 7.0)))
    dq[:5, bright] = 0.2
    dq[:, dim] = 0.3
    ok = np.ones((n_t, n_m), bool)
    plain, extra = R.depth_gate(dq, ok, 0.5)
    assert extra == {} and not plain[:5, bright].any() and not plain[:, dim].any()
    _, coef = R.mask_depth_expected_corr(ref, cents, dq)
    gated, extra = R.depth_gate(dq, ok, 0.5, 0.9, ref, cents, noise_coef=coef)
    assert not gated[:5, bright].any() and gated[:, dim].all()
    assert np.all(gated >= plain)                                    # it only ever keeps more
    assert extra['depth_expected_corr'].shape == (n_m,) and extra['depth_noise_coef'].shape == (2,)
    np.testing.assert_array_equal(gated, plain | (extra['depth_expected_corr'] < 0.9)[None])
    # no fit possible: the plain cut, with a warning
    with caplog.at_level(logging.WARNING):
        fallback, extra = R.depth_gate(dq[:, :5], ok[:, :5], 0.5, 0.9, ref, cents[:5])
    np.testing.assert_array_equal(fallback, plain[:, :5])
    assert extra == {} and 'insufficient calibration' in caplog.text
    # A recording calibration gives the same decisions on a short crop, including runs too small to fit.
    coef = (2.0, -7.0)
    calibrated, extra = R.depth_gate(dq, ok, 0.5, 0.9, ref, cents, noise_coef=coef)
    np.testing.assert_array_equal(extra['depth_noise_coef'], coef)
    expected = R.expected_depth_corr(coef, b_ref, c_ref)
    np.testing.assert_array_equal(calibrated, plain | (expected < 0.9))
    cropped, _ = R.depth_gate(dq[:2, :5], ok[:2, :5], 0.5, 0.9, ref, cents[:5], noise_coef=coef)
    np.testing.assert_array_equal(cropped, calibrated[:2, :5])
    with pytest.raises(ValueError, match='mask_depth_noise_coef'):
        R.depth_gate(dq, ok, 0.5, 0.9, ref, cents, noise_coef=[np.nan, 0])


def test_noise_aware_depth_gate_in_a_run(tmp_path, monkeypatch, caplog):
    """In a run: off by default (mask_shifts.npz as before, no new keys); with too few calibration patches the plain
    cut, with a warning; on its own (without mask_depth_min_corr) nothing."""
    import zarr
    from concurrent.futures import ThreadPoolExecutor
    from scipy import ndimage
    from wbfm.utils.segmentation.util import utils_model, utils_pipeline
    monkeypatch.setattr(R, 'process_pool', lambda *args, **kw: ThreadPoolExecutor(1))
    monkeypatch.setattr(utils_pipeline, 'initialize_stardist_model', lambda *args, **kwargs: None)
    vol = np.zeros((8, 64, 64), np.float32)
    for y, x in [(18, 19), (28, 27), (32, 32), (41, 47), (48, 41)]:
        vol[1, y, x] = 10000
    vol[6, 32, 32] = 300
    vol = ndimage.gaussian_filter(vol, (.5, 1., 1.))
    masks = np.zeros(vol.shape, np.uint16)
    masks[1, 31:34, 31:34] = 1
    masks[6, 31:34, 31:34] = 2
    monkeypatch.setattr(utils_model, 'segment_with_stardist_3d', lambda v, model: masks.copy())
    movie = np.stack([vol] * 6)
    movie[-1, 5:] = np.roll(movie[-1, 5:], 9, axis=-1)
    video = str(tmp_path / 'movie.zarr')
    zarr.save(video, movie)
    run = lambda name, **kw: (R.run_reference_segmentation(video, 0, 6, tmp_path / name, motion_model='tiles',
                                                           track_z=False, n_workers=1, **kw),
                              dict(np.load(tmp_path / name / 'mask_shifts.npz')))[1]
    default, alone = run('default'), run('alone', mask_depth_min_expected_corr=0.9)
    assert set(default) == set(alone) and 'depth_expected_corr' not in default
    assert all(np.array_equal(default[k], alone[k], equal_nan=True) for k in default)
    plain = run('plain', mask_depth_min_corr=0.5)
    with caplog.at_level(logging.WARNING):
        noisy = run('noisy', mask_depth_min_corr=0.5, mask_depth_min_expected_corr=0.9)
    assert 'insufficient calibration' in caplog.text
    np.testing.assert_array_equal(noisy['ok'], plain['ok'])
    assert not plain['ok'][-1, 1] and 'depth_expected_corr' not in noisy


@pytest.fixture
def noise_gated_recording(tmp_path, monkeypatch):
    """Fixed reference and masks with both trusted and untrusted depth correlations."""
    from concurrent.futures import ThreadPoolExecutor
    from wbfm.utils.segmentation.util import utils_model, utils_pipeline

    rng = np.random.default_rng(42)
    levels = np.geomspace(30, 600, 32).reshape(4, 8)
    mean = np.repeat(np.repeat(levels, 16, axis=0), 16, axis=1)
    raw = rng.normal(mean, np.sqrt(mean), (3, *mean.shape)).astype(np.float32)
    ref = np.broadcast_to(mean, raw.shape).astype(np.float32).copy()
    masks = np.zeros_like(ref, np.uint16)
    for i, (y, x) in enumerate(np.ndindex(levels.shape)):
        y, x = 16 * y + 8, 16 * x + 8
        ref[1, y - 2:y + 3, x - 2:x + 3] += 500 if i % 2 else 1
        masks[1, y - 1:y + 2, x - 1:x + 2] = i + 1
    movie = np.stack([np.full_like(raw, 100)] + [raw] * 9 + [ref] * 2)
    video = _depth_video(tmp_path, movie)
    monkeypatch.setattr(R, 'process_pool', ThreadPoolExecutor)
    monkeypatch.setattr(R, 'build_registered_reference', lambda *args, **kw: (ref, ref))
    monkeypatch.setattr(utils_pipeline, 'initialize_stardist_model', lambda *args, **kw: None)
    monkeypatch.setattr(utils_model, 'segment_with_stardist_3d', lambda *args: masks)
    monkeypatch.setattr(utils_pipeline, 'perform_post_processing_3d', lambda masks, *args, **kw: masks)
    monkeypatch.setattr(R, 'twitch_flags', lambda cents, centers, active, vq, vr: np.zeros((len(vq), 32), bool))
    monkeypatch.setattr(R, 'mask_shifts_per_window', lambda mips, starts, *args:
                        (np.zeros((len(starts), 32, 2)), np.ones((len(starts), 32))))
    correlations = np.full((len(movie), 32), 0.97, np.float32)
    correlations[1:4] = 0.2
    monkeypatch.setattr(R, 'mask_depth_quality', lambda video, start, ref, cents, shifts, dz, ok, **kw:
                        correlations[start:start + len(ok)])
    kwargs = dict(track_z=False, n_workers=1, mask_depth_min_corr=0.5, mask_depth_min_expected_corr=0.9)
    return video, kwargs


def test_automatic_noise_calibration_is_shared_across_runs_and_crops(tmp_path, monkeypatch, noise_gated_recording):
    import json
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import run_reference_segmentation_in_segments
    video, kwargs = noise_gated_recording
    short = tmp_path / 'short'
    R.run_reference_segmentation(video, 1, 4, short, **kwargs)
    saved = dict(np.load(short / 'mask_shifts.npz'))
    assert 0.8 < saved['depth_noise_coef'][0] < 1.2  # synthetic variance equals brightness
    assert saved['ok'].any() and not saved['ok'].all()

    out = tmp_path / 'segmented'
    fitted = []
    fit = R._fit_recording_noise

    def fit_once(samples):
        assert len(samples) == 10 and not len(samples[0][0])  # the first volume was blank
        fitted.append(1)
        return fit(samples)

    monkeypatch.setattr(R, '_fit_recording_noise', fit_once)
    run_reference_segmentation_in_segments(video, 1, 12, out, segment_volumes=6, overlap=4, reference_on_green=True,
                                           **kwargs)
    with np.load(out / 'segments.npz') as manifest:
        assert str(manifest['reference_channel']) == 'green' and str(manifest['reference_video']) == video
    assert fitted == [1]
    np.testing.assert_equal(json.loads((out / 'depth_noise_calibration.json').read_text())['coef'],
                            saved['depth_noise_coef'])
    for k in (0, 1):
        with np.load(out / f'segment_{k:02d}' / 'mask_shifts.npz') as run:
            for key in ('depth_noise_coef', 'depth_expected_corr'):
                np.testing.assert_array_equal(run[key], saved[key])
            if k == 0:
                np.testing.assert_array_equal(run['ok'][:3], saved['ok'])
    # The direct segmented API must reuse those same runs with an explicit null coefficient.
    monkeypatch.setattr(R, 'run_reference_segmentation', lambda *args, **kw: pytest.fail('expected a cached run'))
    run_reference_segmentation_in_segments(video, 1, 12, out, segment_volumes=6, overlap=4,
                                           mask_depth_noise_coef=None, **kwargs)


def test_segment_calibration_retries_and_replaces_stale_runs(tmp_path, monkeypatch, noise_gated_recording):
    import json
    import zarr
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import (
        _StaleInput, check_cached_run, run_reference_segmentation_in_segments)
    video, kwargs = noise_gated_recording
    out = tmp_path / 'segments'
    attempts = []
    getitem = zarr.Array.__getitem__

    def read(array, key):
        if array.store.path == video and key == 0:
            attempts.append(key)
            if len(attempts) <= failures:
                raise OSError('transient calibration read')
        return getitem(array, key)

    monkeypatch.setattr(zarr.Array, '__getitem__', read)
    monkeypatch.setattr(R.time, 'sleep', lambda delay: None)
    runs = [out / f'segment_{k:02d}' for k in range(2)]

    def segment():
        run_reference_segmentation_in_segments(video, 1, 12, out, segment_volumes=6, overlap=4, **kwargs)
        return [json.loads((d / 'run_params.json').read_text())['depth_noise_calibration'] for d in runs]

    failures = 4  # exhaust the three retries; subsequent reads would succeed
    first = segment()
    assert len(attempts) == 4 and first[0] == first[1] and first[0]['coef'] is None
    for d in runs:
        with np.load(d / 'mask_shifts.npz') as run:
            assert 'depth_noise_coef' not in run
    with np.load(runs[0] / 'mask_shifts.npz') as run:
        plain = run['ok']

    attempts.clear()
    failures = 1  # recover on retry and recompute both fallback runs
    second = segment()
    assert len(attempts) == 2 and second[0] == second[1] and second[0]['coef'] is not None
    for d in runs:
        with np.load(d / 'mask_shifts.npz') as run:
            np.testing.assert_array_equal(run['depth_noise_coef'], second[0]['coef'])
    with np.load(runs[0] / 'mask_shifts.npz') as run:
        assert np.any(run['ok'] & ~plain)

    # A changed fitted coefficient also invalidates the run when both calibrations succeeded.
    prov = json.loads((runs[0] / 'run_params.json').read_text())
    coef = prov['depth_noise_calibration']['coef']
    coef[0] = np.nextafter(coef[0], np.inf)
    with pytest.raises(_StaleInput, match='calibration'):
        check_cached_run(runs[0], prov)


def test_recording_calibration_tracks_only_its_absolute_sample(tmp_path):
    rng = np.random.default_rng(16)
    levels = np.repeat(np.geomspace(30, 600, 8), 16)
    first = rng.normal(levels, np.sqrt(levels), (3, 64, len(levels))).astype(np.float32)
    movie = np.stack([first] * 11)
    coef = R._recording_depth_noise('movie', movie[:10], tmp_path)
    assert coef is not None
    movie[10] = 100.1
    assert R._recording_depth_noise('movie', movie, tmp_path) == coef
    (tmp_path / 'depth_noise_calibration.json').write_text('{')
    assert R._recording_depth_noise('movie', movie, tmp_path) == coef
    movie[9] *= 2
    assert R._recording_depth_noise('movie', movie, tmp_path) != coef
    movie[:10] = 100.1
    assert R._recording_depth_noise('movie', movie, tmp_path) is None


def test_noisy_blank_calibration_applies_plain_cut(tmp_path, caplog):
    rng = np.random.default_rng(108)
    movie = np.rint(rng.normal(100, 3, (10, 3, 64, 128))).astype(np.uint16)
    coef = R._recording_depth_noise('movie', movie, tmp_path)
    assert coef is None
    dq = np.array([[0.2, 0.6]])
    ok, extra = R.depth_gate(dq, np.ones_like(dq, bool), 0.5, 0.9, noise_coef=coef)
    np.testing.assert_array_equal(ok, dq >= 0.5)
    assert not extra and any(r.levelno == logging.WARNING and 'plain depth cut' in r.message for r in caplog.records)


def test_drifting_background_requires_two_spatially_supported_volumes(tmp_path):
    rng = np.random.default_rng(108)
    movie = np.rint(rng.normal(103, 3, (10, 3, 64, 128))).astype(np.uint16)
    movie[0] = np.rint(rng.normal(100, 2, movie.shape[1:]))
    assert R._recording_depth_noise('movie', movie, tmp_path) is None

    # One spatially structured volume cannot establish the fit. Two suffice, and the blank volumes have no vote.
    levels = np.repeat(np.geomspace(30, 600, 8), 16)
    movie[1] = np.rint(rng.normal(levels, np.sqrt(levels), movie.shape[1:]))
    assert R._recording_depth_noise('movie', movie, tmp_path) is None
    movie[2] = np.rint(rng.normal(levels, np.sqrt(levels), movie.shape[1:]))
    expected = R._fit_recording_noise([R._volume_noise_patches(v) for v in movie[1:3]])
    assert expected is not None
    np.testing.assert_array_equal(R._recording_depth_noise('movie', movie, tmp_path), expected)


@pytest.mark.parametrize('cached', [False, True])
def test_unreadable_calibration_volume_allows_readable_crop(tmp_path, cached, caplog, monkeypatch):
    import zarr
    from concurrent.futures import ThreadPoolExecutor
    from wbfm.utils.segmentation.util import utils_model, utils_pipeline
    rng = np.random.default_rng(17)
    levels = np.repeat(np.geomspace(30, 600, 4), 16)
    ref = rng.normal(levels, np.sqrt(levels), (3, 64, 64)).astype(np.float32)
    video = str(tmp_path / 'movie.zarr')
    store = zarr.open(video, mode='w', shape=(5, *ref.shape), chunks=(1, *ref.shape), dtype=ref.dtype)
    store[:] = np.stack([ref] * 5)
    if cached:
        assert R._recording_depth_noise(video, store, tmp_path) is not None
    store.store['0.0.0.0'] = b'damaged chunk'
    monkeypatch.setattr(R, 'process_pool', ThreadPoolExecutor)
    monkeypatch.setattr(utils_pipeline, 'initialize_stardist_model', lambda *args, **kw: None)
    masks = np.zeros_like(ref, np.uint16)
    masks[1, 30:35, 30:35] = 1
    monkeypatch.setattr(utils_model, 'segment_with_stardist_3d', lambda *args: masks)
    monkeypatch.setattr(utils_pipeline, 'perform_post_processing_3d', lambda masks, *args, **kw: masks)
    for name, threshold in [('plain', None), ('auto', 0.9)]:
        R.run_reference_segmentation(video, 1, 5, tmp_path / name, n_workers=1, track_z=False, mask_depth_min_corr=0.5,
                                     mask_depth_min_expected_corr=threshold, _depth_noise_calibration_dir=tmp_path)
    with np.load(tmp_path / 'auto/mask_shifts.npz') as auto, np.load(tmp_path / 'plain/mask_shifts.npz') as plain:
        assert 'depth_expected_corr' not in auto
        np.testing.assert_array_equal(auto['ok'], plain['ok'])
        np.testing.assert_array_equal(auto['depth_quality'], plain['depth_quality'])
    assert any(r.levelno == logging.WARNING and 'calibration volume 0' in r.message and 'plain depth cut' in r.message
               for r in caplog.records)


def test_calibration_replacement_uses_run_metadata_permissions(tmp_path):
    import stat
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import write_run_provenance
    path = tmp_path / 'depth_noise_calibration.json'
    path.write_text('{}')
    path.chmod(0o600)
    old_umask = os.umask(0o002)
    try:
        write_run_provenance(tmp_path, {})
        R._recording_depth_noise('movie', np.ones((2, 3, 32, 32)), tmp_path)
    finally:
        os.umask(old_umask)
    mode = stat.S_IMODE(path.stat().st_mode)
    assert mode == stat.S_IMODE((tmp_path / 'run_params.json').stat().st_mode) and mode & stat.S_IRGRP


@pytest.mark.parametrize('blend_weight', ['plain', 'patch_quality'])
def test_blend_weight_reaches_blend_segment_traces(tmp_path, monkeypatch, blend_weight):
    """reference_traces blend_weight (default 'plain') is passed on, also to the label-video fallback; setting only it
    does not make the measurement explicit."""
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
    given = {} if blend_weight == 'plain' else dict(blend_weight=blend_weight)
    _blend_reference_segment_traces(_fake_project(tmp_path, given), 'r', 'g', None, 0)
    assert calls[-1]['blend_weight'] == blend_weight and calls[-1]['blend_gate'] == 'xy_median'
    fail['on'] = True
    calls.clear()
    _blend_reference_segment_traces(_fake_project(tmp_path, given), 'r', 'g', None, 0)
    assert len(calls) == 2 and calls[1]['placement'] == 'rounded' and calls[1]['blend_weight'] == blend_weight
