"""Small regressions at the interface between the registration, reference and mask placement."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage

from wbfm.utils.segmentation.util import utils_reference_segmentation as R
from wbfm.utils.segmentation.util import utils_reference_segmentation_flow as F


@pytest.mark.parametrize('z_edge', ['clamp', 'drop'])
@pytest.mark.parametrize('z_interp, dz', [('linear', .75), ('nearest', 1.)])
def test_z_motion_uses_reference_plane_flow_and_validity(z_interp, dz, z_edge):
    zz, yy, xx = np.indices((4, 8, 12))
    vol = (100 * zz + xx).astype(np.float32)
    f = np.zeros((4, 2, 8, 12), np.float32)
    f[:, 1] = zz
    v, valid = F.warp_volume(vol, f, np.full((8, 12), dz), z_interp=z_interp, z_edge=z_edge)
    assert v[1, 3, 5] == pytest.approx((1 + dz) * 100 + 6)
    # the last plane samples beyond the volume: the edge plane, valid with 'clamp' (the default), invalid with 'drop'
    assert v[-1, 3, 4] == pytest.approx(300 + 4 + 3)
    assert valid[1, 3, 4] and valid[-1, 3, 4] == (z_edge == 'clamp')
    assert not valid[1, 3, -1]


def test_registration_without_removed_skimage_keyword(monkeypatch):
    def phase(a, b, *, upsample_factor, normalization):
        return np.array([3, -4]), 0, 0
    monkeypatch.setattr(R, 'phase_cross_correlation', phase)
    np.testing.assert_equal(R._residual_shift(None, None), [-3, 4])


def test_small_cropped_field_is_covered_without_oversize_tiles():
    grid = R.TileGrid((7, 45, 193))
    covered = np.zeros(grid.shape[1:], bool)
    for y0, y1, x0, x1 in grid.tiles:
        assert y1 <= 45 and x1 <= 193
        covered[y0:y1, x0:x1] = True
    assert covered.all()


def test_match_patch_fits_narrow_image():
    boxes, applied = R._mask_boxes([[7, 37]], (15, 48), 32, offsets=[[4, 3]])
    assert boxes == [(0, 15, 16, 48)]
    np.testing.assert_equal(applied, [[0, 0]])


def test_z_shift_grid_keeps_the_stationary_candidate():
    profile = np.array([3, 5, 1, 1, 8, 2, 4], dtype=float)
    shifts, corr = R.profile_z_correlations(profile, profile)
    assert 0. in shifts
    assert corr[shifts == 0].item() == pytest.approx(1.)


def test_unobserved_z_windows_close_the_gate():
    active = np.array([True])
    centers = np.array([[32., 32.]])
    shifts = np.array([[0.], [1.], [2.], [4.], [0.]])
    quality = np.array([[1.], [.1], [np.nan], [.99], [1.]])
    _, supported = R.z_shifts_per_volume(shifts, quality, np.arange(5), 1, 5, centers, active,
                                          return_support=True, min_quality=.8)
    np.testing.assert_equal(supported[:, 0], [True, False, False, False, True])
    # the gate is off by default: everything is supported
    _, supported = R.z_shifts_per_volume(shifts, quality, np.arange(5), 1, 5, centers, active, return_support=True)
    assert supported.all()


def test_deep_mask_rejected_while_bright_mip_is_still(tmp_path):
    import zarr
    yy, xx = np.indices((32, 32))
    spot = np.exp(-((yy - 16)**2 + (xx - 16)**2) / 8).astype(np.float32)
    ref = np.zeros((9, 32, 32), np.float32)
    ref[1] = 100 * spot
    ref[7] = 3 * spot
    movie = np.stack([ref, ref])
    movie[1, 7] = np.roll(ref[7], 8, axis=1)
    video = str(tmp_path / 'video.zarr')
    zarr.save(video, movie)
    q = R.mask_depth_quality(video, 0, ref, np.array([[1, 16, 16], [7, 16, 16]]),
                             np.zeros((2, 2, 2)), np.zeros((2, 2)), np.ones((2, 2), bool))
    assert np.all(q[0] > .99) and q[1, 0] > .99 and q[1, 1] < .5


def test_tile_motion_checks_placement_at_the_depth_of_each_mask(tmp_path, monkeypatch):
    import zarr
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
    video, out = str(tmp_path / 'movie.zarr'), tmp_path / 'run'
    zarr.save(video, movie)
    R.run_reference_segmentation(video, 0, 6, out, motion_model='tiles', track_z=False, n_workers=1,
                                 mask_depth_min_corr=0.5)
    ok = np.load(out / 'mask_shifts.npz')['ok']
    assert ok[0].all() and ok[-1, 0] and not ok[-1, 1]
    # the depth gate is off by default
    R.run_reference_segmentation(video, 0, 6, tmp_path / 'default', motion_model='tiles', track_z=False, n_workers=1)
    ms = np.load(tmp_path / 'default' / 'mask_shifts.npz')
    assert ms['ok'][-1, 1] and np.isnan(ms['depth_quality']).all()


@pytest.mark.parametrize('blank', [True, False])
def test_no_reference_detections_keep_the_recording_timeline(tmp_path, monkeypatch, blank):
    import zarr
    from wbfm.utils.segmentation.util import utils_model, utils_pipeline
    monkeypatch.setattr(R, 'process_pool', lambda *args, **kw: ThreadPoolExecutor(1))
    monkeypatch.setattr(utils_pipeline, 'initialize_stardist_model', lambda *args, **kwargs: None)
    monkeypatch.setattr(utils_model, 'segment_with_stardist_3d', lambda v, model: np.zeros(v.shape, np.uint16))
    vol = np.zeros((6, 48, 64), np.float32)
    if not blank:
        for y, x in [(18, 19), (25, 30), (22, 38), (31, 24)]:
            vol[3, y, x] = 4000
        vol = ndimage.gaussian_filter(vol, (.5, 1, 1))
    video = str(tmp_path / 'video.zarr')
    zarr.save(video, np.stack([vol] * 6))
    out = tmp_path / 'run'
    R.run_reference_segmentation(video, 0, 6, out, motion_model='flow', flow_adaptive_step=2,
                                 flow_slabs=2, tile_size=32, tile_stride=16, n_workers=1)
    assert pd.read_hdf(out / 'tracks_propagated.h5').shape == (6, 0)
    assert np.load(out / 'mask_shifts.npz')['ok'].shape == (6, 0)
    assert not np.asarray(zarr.open(str(out / 'propagated_masks.zarr'))).any()


@pytest.mark.parametrize('summed', [False, True])
def test_project_diagnostics_use_manifest_runs_and_registration_channel(tmp_path, monkeypatch, summed):
    from wbfm.utils.external.utils_zarr import SummedZarrVideos
    from wbfm.utils.segmentation.util import reference_segmentation_diagnostics as diag
    from wbfm.utils.projects import project_config_classes as pc
    out = tmp_path / 'reference_segmentation'
    out.mkdir()
    paths = []
    for k in range(2):
        d = out / f'segment_{k:02d}'
        d.mkdir()
        paths.append(str(d.relative_to(out) / 'masks_shared.zarr'))
    np.savez(out / 'segments.npz', segment_masks=paths)
    segment = SimpleNamespace(config={'output_masks': 'masks', 'output_folder': '.'},
                              resolve_relative_path=lambda key, **kw: str(tmp_path / key))
    segment.config['segmentation_params'] = {'sum_red_and_green_channels': summed}
    cfg = SimpleNamespace(project_dir=tmp_path, is_single_channel=False,
                          config={'dataset_params': {'segment_and_track_on_green_channel': not summed}},
                          get_segmentation_config=lambda: segment,
                          get_preprocessing_class=lambda: SimpleNamespace(get_path_to_preprocessed_data=
                              lambda red_not_green: 'red' if red_not_green else 'green'))
    monkeypatch.setattr(pc, 'ModularProjectConfig', lambda _: cfg)
    def check(run, video, masks, **kw):
        green = str(tmp_path / 'green')
        expected = SummedZarrVideos(str(tmp_path / 'red'), green) if summed else green
        assert run.name.startswith('segment_') and video == expected
        assert str(masks).endswith('masks_shared.zarr')
        return pd.DataFrame({'epoch': [0]})
    monkeypatch.setattr(diag, 'save_reference_diagnostics', check)
    result = diag.save_reference_diagnostics_of_project(tmp_path)
    assert result['run'].tolist() == [1, 2]
    assert result['segment_index'].tolist() == [0, 1]


def test_empty_tracklets_and_metadata_keep_the_timeline():
    from wbfm.utils.tracklets.utils_identity_tracklets import tracklets_from_identity_tracks, tracks_from_tracklets_and_matches
    from wbfm.utils.segmentation.util.utils_metadata import calc_metadata_full_video
    movie = np.zeros((3, 5, 6, 8), np.uint16)
    metadata = calc_metadata_full_video(list(range(3)), movie, movie)
    assert all(md.empty for md in metadata.values()) and len(metadata) == 3
    tracks = pd.DataFrame(index=np.arange(3), columns=pd.MultiIndex.from_tuples([], names=[None, 'coords']))
    tracklets, matches = tracklets_from_identity_tracks(tracks, metadata)
    assert matches == {} and tracklets.shape == (3, 0)
    assert tracks_from_tracklets_and_matches(tracklets, matches).shape == tracks.shape


def test_saved_dense_flow_used_for_epoch_diagnostic(tmp_path):
    import zarr
    from wbfm.utils.segmentation.util import reference_segmentation_diagnostics as diag
    directory = tmp_path / 'run'
    directory.mkdir()
    yy, xx = np.indices((24, 24))
    ref = np.broadcast_to(np.exp(-((yy-12)**2 + (xx-11)**2)/5), (4, 24, 24)).astype(np.float32)
    raw = np.roll(ref, 3, axis=2)
    video = str(tmp_path / 'v.zarr')
    zarr.save(video, np.stack([raw]*4))
    f = np.zeros((1, 2, 6, 6), np.float32)
    f[:, 1] = 3
    np.savez(directory / 'flow.npz', window_flows=f, slab_flows=np.array([]), slabs=np.array([]),
             step=4, window=4, window_starts=[0])
    np.savez(directory / 'motion.npz', start=0, end=4, motion_model='flow', active=[True], centers=[[12, 12]],
             tiles=[[0, 24, 0, 24]], shifts=np.zeros((4, 1, 2)), quality=np.ones((4, 1)), z_shifts=np.zeros((4, 1)),
             global_offsets=np.zeros((4, 2)))
    np.save(directory / 'ref_mean.npy', ref)
    np.save(directory / 'masks_ref.npy', np.zeros(ref.shape, np.uint16))
    out = directory / 'diagnostics'
    out.mkdir()
    old = [out / name for name in ('mask_placement.csv', 'mask_placement.png')]
    for path in old:
        path.write_text('old')
    diag.save_reference_diagnostics(directory, video, n_epochs=2, short_window=1, n_workers=1)
    assert not any(path.exists() for path in old)
    r = np.load(directory / 'diagnostics' / 'references.npz')
    np.testing.assert_allclose(r['refs'][0, :, 3:-3, 3:-3], ref[:, 3:-3, 3:-3], atol=1e-5)


def test_tile_diagnostic_drops_previous_flow_figure(tmp_path):
    from wbfm.utils.segmentation.util import reference_segmentation_diagnostics as diag
    out = tmp_path / 'diagnostics'
    out.mkdir()
    old = [out / name for name in ('maxproj.png', 'maxproj_summary.csv')]
    for path in old:
        path.write_text('old')
    np.savez(tmp_path / 'motion.npz', motion_model='tiles')
    assert diag.save_maxproj_diagnostic(tmp_path) is None
    assert not any(path.exists() for path in old)


def test_single_run_replaces_obsolete_outputs_before_tracklet_rebuild(tmp_path, monkeypatch):
    import zarr
    from wbfm.utils.segmentation.util import utils_model, utils_pipeline
    monkeypatch.setattr(R, 'process_pool', lambda *args, **kw: ThreadPoolExecutor(1))
    monkeypatch.setattr(utils_pipeline, 'initialize_stardist_model', lambda *args, **kwargs: None)
    masks = np.zeros((6, 96, 96), np.uint16)
    masks[2:4, 39:45, 37:44] = 1
    masks[2:4, 39:45, 44:51] = 2
    monkeypatch.setattr(utils_model, 'segment_with_stardist_3d', lambda v, model: masks.copy())
    v = masks.astype(np.float32) * 50
    for y, x in [(25,25), (37,31), (42,49), (65,66)]:
        v[3,y,x] += 4000
    v = ndimage.gaussian_filter(v, (.5, 1, 1))
    video, out = str(tmp_path / 'video.zarr'), tmp_path / 'run'
    zarr.save(video, np.stack([v] * 6))
    kw = dict(tile_size=64, tile_stride=32, n_workers=1, track_z=False, min_mask_quality=0.)
    R.run_reference_segmentation(video, 0, 6, out, contact_gap=True, motion_model='flow', flow_slabs=0, **kw)
    assert (out / 'masks_ref_propagated.npz').is_file()
    np.save(out / 'masks_ref_propagated.npy', masks)  # legacy copy from a previous run
    np.savez(out / 'segments.npz', ranges=[[0, 6]])
    pd.DataFrame({'old': [1]}).to_hdf(out / 'tracks_stitched.h5', 'old')
    R.run_reference_segmentation(video, 0, 6, out, contact_gap=False, motion_model='tiles', **kw)
    assert not any((out / f).exists() for f in ('segments.npz', 'masks_ref_propagated.npy',
                                               'masks_ref_propagated.npz', 'flow.npz', 'maxproj.npz'))
    pd.testing.assert_frame_equal(R.identity_tracks_from_saved_outputs(out), pd.read_hdf(out / 'tracks_propagated.h5'))


def test_unsupported_axial_window_does_not_blur_reference(tmp_path, monkeypatch):
    import zarr
    vol = np.zeros((8, 64, 64), np.float32)
    for y, x in [(18, 19), (25, 30), (22, 38), (31, 24)]:
        vol[3, y, x] = 4000
    vol = ndimage.gaussian_filter(vol, (.5, 1, 1))
    video = str(tmp_path / 'video.zarr')
    zarr.save(video, np.stack([vol] * 10))
    monkeypatch.setattr(R, 'process_pool', lambda *args, **kw: ThreadPoolExecutor(1))
    def uncertain_z(blocks, grid, *args, **kwargs):
        n = len(grid.tiles)
        z = np.zeros((2, n), dtype=np.float32)
        q = np.ones_like(z)
        q[1] = .05
        return z, q, np.empty((2, n, 8)), np.empty((n, 8))
    monkeypatch.setattr(R, 'track_tiles_z', uncertain_z)
    class Checked(Exception):
        pass
    gate = {}
    def check(video, start, end, flow, starts, window, offsets, grid, use, **kw):
        if gate:
            assert use[:5].any() and not use[5:].any()
        else:      # the z-support gate is off by default
            assert use.all()
        raise Checked()
    monkeypatch.setattr(F, 'build_registered_reference_flow', check)
    with pytest.raises(Checked):
        R.run_reference_segmentation(video, 0, 10, tmp_path / 'run', motion_model='flow', flow_slabs=0,
                                     n_workers=1, min_tile_quality=0.)
    gate['z_support_min_quality'] = .8
    with pytest.raises(Checked):
        R.run_reference_segmentation(video, 0, 10, tmp_path / 'run', motion_model='flow', flow_slabs=0,
                                     n_workers=1, min_tile_quality=0., **gate)


@pytest.mark.parametrize('nz, model_params, exclude_axial_edge', [
    (1, {}, False), (2, {}, False), (3, {}, False), (4, {}, False), (5, {}, True),
    (6, {'grid': (2, 2, 2)}, False),       # four padded score planes on a subsampled z grid
    (2, {'unet_n_depth': 3}, False),       # eight padded scores, but only the first two are real
    (3, {'unet_n_depth': 3}, True),        # same padding, now the normal margin leaves plane 2
])
def test_shallow_fields_keep_observable_xy_motion(tmp_path, monkeypatch, nz, model_params, exclude_axial_edge):
    import zarr
    from stardist.models import Config3D, StarDist3D
    from wbfm.utils.segmentation.util import utils_pipeline
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import stardist_candidates

    config = Config3D(**{'grid': (1, 2, 2), **model_params})
    grid_z = config.grid[0]
    z = ((nz - 1) // grid_z) * grid_z

    def network_scores(batch, **kwargs):
        prob = np.zeros_like(batch[:, ::grid_z, ::2, ::2])
        prob[0, z // grid_z, 9, 10, 0] = .99
        prob[0, z // grid_z, 1, 16, 0] = .99  # lateral border
        if exclude_axial_edge:
            prob[0, 0, 16, 12, 0] = .99
        return prob, np.full(prob.shape[:-1] + (config.n_rays,), 2., np.float32)

    monkeypatch.setattr(StarDist3D, '_build', lambda self: SimpleNamespace(predict=network_scores))
    model = StarDist3D(config, basedir=None)
    monkeypatch.setattr(R, 'process_pool', lambda *args, **kw: ThreadPoolExecutor(1))
    monkeypatch.setattr(utils_pipeline, 'initialize_stardist_model', lambda *args, **kwargs: model)
    vol = np.zeros((nz, 64, 64), np.float32)
    for y, x in [(18, 20), (25, 30), (22, 38), (31, 24)]:
        vol[z, y, x] = 4000
    vol = ndimage.gaussian_filter(vol, (.5, 1, 1))
    movie = np.stack([vol] * 20)
    movie[10:] = np.roll(movie[10:], 4, axis=-1)
    video, out = str(tmp_path / 'video.zarr'), tmp_path / 'run'
    zarr.save(video, movie)
    R.run_reference_segmentation(video, 0, len(movie), out, motion_model='flow', flow_slabs=0, n_workers=1)
    labels = R.load_reference_labels(out / 'masks_ref')
    assert labels[z, 18, 20] == 1
    np.testing.assert_allclose(stardist_candidates(out, model=model)['prob'], [.99])
    with np.load(out / 'mask_shifts.npz') as shifts:
        assert shifts['ok'].shape == (len(movie), 1) and shifts['ok'][[0, -1]].all()
        if nz <= 3:
            np.testing.assert_array_equal(shifts['shifts_z'], 0)
    propagated = zarr.open(str(out / 'propagated_masks.zarr'), mode='r')
    np.testing.assert_array_equal(propagated[-1], np.roll(labels, 4, axis=-1))


def test_stardist_forwards_progress_override():
    from wbfm.utils.segmentation.util.utils_model import segment_with_stardist_3d

    volume = np.zeros((6, 16, 16), np.float32)
    def predict(img, *, show_tile_progress):
        assert show_tile_progress is True
        return np.ones(img.shape, np.uint16), {}
    labels = segment_with_stardist_3d(volume, SimpleNamespace(predict_instances=predict), show_tile_progress=True)
    np.testing.assert_array_equal(labels, 1)


@pytest.mark.parametrize('model, z_interp', [('flow', 'nearest'), ('flow', 'linear'), ('tiles', 'linear')])
def test_depth_gate_samples_the_registered_plane(tmp_path, monkeypatch, model, z_interp):
    import zarr
    from wbfm.utils.segmentation.util import utils_model, utils_pipeline
    from wbfm.utils.traces.cnmf_demixing import registered_run_volumes

    vol = np.zeros((6, 64, 64), np.float32)
    for y, x in [(18, 19), (25, 30), (38, 38), (44, 46)]:
        vol[1, y, x] = 500
    vol[2, 25, 34] = 5000   # a brighter neighbour one plane above the mask
    vol = ndimage.gaussian_filter(vol, (0, 1.3, 1.3))
    mask = np.zeros(vol.shape, np.uint16)
    mask[1, 24:27, 29:32] = 1
    movie = np.stack([vol] * 5)
    video, out = str(tmp_path / 'video.zarr'), tmp_path / 'run'
    zarr.save(video, movie)
    wz = np.array([[.5]], np.float32)
    monkeypatch.setattr(R, 'track_tiles_z', lambda *args, **kw: (wz, np.ones_like(wz), np.zeros(0), np.zeros(0)))
    monkeypatch.setattr(R, 'process_pool', lambda *args, **kw: ThreadPoolExecutor(1))
    monkeypatch.setattr(utils_pipeline, 'initialize_stardist_model', lambda *args, **kw: None)
    monkeypatch.setattr(utils_model, 'segment_with_stardist_3d', lambda *args: mask.copy())
    R.run_reference_segmentation(video, 0, 5, out, motion_model=model, flow_slabs=0, flow_z_interp=z_interp,
                                 mask_depth_min_corr=.5, n_workers=1)
    with np.load(out / 'mask_shifts.npz') as shifts:
        np.testing.assert_allclose(shifts['shifts_z'], .5)
        np.testing.assert_allclose(shifts['depth_quality'], 1, atol=1e-5)
        assert shifts['ok'].all()
    if model == 'flow':
        registered = next(registered_run_volumes(out, movie))
        np.testing.assert_allclose(registered[:, 25, 30], np.load(out / 'ref_mean.npy')[:, 25, 30], atol=1e-5)


@pytest.mark.parametrize('adaptive_step', [None, 2.0])
def test_middle_anchor_recovers_active_tile_after_dim_opening(tmp_path, monkeypatch, adaptive_step):
    import zarr
    from wbfm.tests.fixtures.reference_detector import install_synthetic_detector
    install_synthetic_detector(monkeypatch)
    image = np.zeros((64, 192), np.float32)
    image[23:41:15, 20:34:11] = 4000
    spots = ndimage.gaussian_filter(image, 1).astype(np.uint16)
    movie = np.full((72, 1, *spots.shape), 100, np.uint16)
    movie[20:25, 0] += spots
    # The stage moves the spots into tile 1. They fade again before the final window.
    movie[25:50, 0] += np.roll(spots, 50, axis=1)
    video, out = str(tmp_path / 'video.zarr'), tmp_path / 'run'
    zarr.save(video, movie)
    R.run_reference_segmentation(video, 0, len(movie), out, motion_model='flow', anchor='middle', window=5,
                                 tile_size=64, tile_stride=64, flow_slabs=0, flow_adaptive_step=adaptive_step,
                                 masks_out_fname=False, n_workers=1)
    with np.load(out / 'motion.npz') as motion:
        np.testing.assert_allclose(motion['global_offsets'][35], [0, 50], atol=1)
        assert motion['active'].tolist() == [True, False, False]
    with np.load(out / 'mask_shifts.npz') as shifts:
        assert len(shifts['labels']) == 4 and shifts['ok'][35].all()


def test_dense_cropped_somata_yield_a_nonempty_reference(tmp_path, monkeypatch):
    import zarr
    from wbfm.utils.segmentation.util import utils_model, utils_pipeline
    monkeypatch.setattr(R, 'process_pool', lambda *args, **kw: ThreadPoolExecutor(1))
    monkeypatch.setattr(utils_pipeline, 'initialize_stardist_model', lambda *args, **kwargs: None)
    yy, xx = np.indices((96, 96))
    pattern = 600 + 200*np.cos(xx/21) + 80*np.cos(yy/19)
    for y in range(8, 92, 12):
        for x in range(8, 92, 12):
            pattern += 600*np.exp(-((yy-y)**2 + (xx-x)**2)/14)
    vol = np.array([pattern*np.exp(-((z-3)/2)**2) + 100 for z in range(7)], dtype=np.float32)
    def star(ref, model):
        assert ref.max() > 800
        return ndimage.label(ref > np.percentile(ref, 99))[0]
    monkeypatch.setattr(utils_model, 'segment_with_stardist_3d', star)
    video, out = str(tmp_path / 'video.zarr'), tmp_path / 'run'
    zarr.save(video, np.stack([vol]*6))
    R.run_reference_segmentation(video, 0, 6, out, motion_model='flow', flow_slabs=2, n_workers=1)
    assert np.load(out / 'mask_shifts.npz')['ok'].any()


def test_narrow_xy_crop_has_enough_blocks_to_estimate_z(tmp_path, monkeypatch):
    import zarr
    from wbfm.utils.segmentation.util import utils_model, utils_pipeline
    monkeypatch.setattr(R, 'process_pool', lambda *args, **kw: ThreadPoolExecutor(1))
    monkeypatch.setattr(utils_pipeline, 'initialize_stardist_model', lambda *args, **kwargs: None)
    vol = np.zeros((7, 28, 28), np.float32)
    for y, x in [(6, 6), (11, 6), (17, 7), (22, 7)]:
        vol[3, y, x] = 10000
    vol = ndimage.gaussian_filter(vol, (.8, .8, .8))
    monkeypatch.setattr(utils_model, 'segment_with_stardist_3d', lambda ref, model: ndimage.label(ref > 400)[0])
    video, out = str(tmp_path / 'video.zarr'), tmp_path / 'run'
    zarr.save(video, np.stack([vol] * 5))
    R.run_reference_segmentation(video, 0, 5, out, motion_model='flow', flow_slabs=2, n_workers=1)
    assert np.load(out / 'motion.npz')['active'].any()
    assert np.load(out / 'mask_shifts.npz')['ok'].any()
