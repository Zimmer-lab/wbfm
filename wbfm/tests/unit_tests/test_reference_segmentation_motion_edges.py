"""Step 1 motion at axial, temporal and patch boundaries."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import zarr

from wbfm.utils.segmentation.util import utils_reference_segmentation as R
from wbfm.utils.segmentation.util import utils_reference_segmentation_flow as F


def test_stationary_three_plane_profile_needs_three_overlapping_planes():
    template = np.array([1., 2., 4.])
    profiles = np.tile(template, (4, 1, 1))  # four windows of identical volumes
    shifts, quality = R.z_shifts_from_profiles(profiles, template[None], np.array([True]))
    np.testing.assert_array_equal(shifts, 0)
    np.testing.assert_allclose(quality, 1)
    candidates, corr = R.profile_z_correlations(template, profiles)
    assert np.isnan(corr[..., candidates != 0]).all()


def test_tied_axial_matches_prefer_zero_shift():
    template = np.arange(8, dtype=float)
    shifts, _ = R.profile_z_shift(template, template[None], max_shift=2, step=1)
    np.testing.assert_array_equal(shifts, 0)
    candidates, corr = R.profile_z_correlations(template, template[None], max_shift=2, step=1)
    for penalty in (0., .15):
        np.testing.assert_array_equal(R.continuous_shift_path(np.repeat(corr, 4, axis=0), candidates, penalty), 0)


def test_final_single_volume_window_uses_its_measured_flow(tmp_path, monkeypatch):
    from wbfm.utils.segmentation.util import utils_model, utils_pipeline
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import RunFlow
    from wbfm.utils.traces.cnmf_demixing import registered_run_volumes

    start, n_t, window = 2, 11, 5
    video = np.zeros((start + n_t, 4, 64, 64), np.float32)
    for y, x in [(18, 19), (25, 30), (37, 38), (31, 24)]:
        video[:, 1, y-1:y+2, x-1:x+2] = 100
    video[-1] = np.roll(video[-1], 5, axis=2)
    video[-1, 2, 40, 45] = 220  # a landmark visible only in the short window
    source, out = str(tmp_path / 'video.zarr'), tmp_path / 'run'
    zarr.save(source, video)
    fields = np.zeros((3, 2, 64, 64), np.float32)
    fields[-1, 1] = 5
    monkeypatch.setattr(F, 'chained_window_flows', lambda *args, **kw: (fields, np.arange(0, n_t, window)))
    masks = np.zeros(video.shape[1:], np.uint16)
    masks[1, 24:27, 29:32] = 1
    monkeypatch.setattr(utils_model, 'segment_with_stardist_3d', lambda *args: masks.copy())
    monkeypatch.setattr(utils_pipeline, 'initialize_stardist_model', lambda *args, **kw: None)
    monkeypatch.setattr(R, 'process_pool', lambda *args, **kw: ThreadPoolExecutor(1))
    R.run_reference_segmentation(source, start, start + n_t, out, window=window, motion_model='flow',
                                 flow_slabs=0, flow_adaptive_step=None, track_z=False, min_tile_quality=-1, n_workers=1)

    with np.load(out / 'mask_shifts.npz') as ms, np.load(out / 'motion.npz') as motion:
        assert ms['window_shifts'][-1, 0, 1] == 5
        expected = [0, 5 / 3, 10 / 3, 5]  # window centres at frames 7 and 10
        np.testing.assert_allclose(ms['shifts'][7:, 0, 1], expected)
        np.testing.assert_allclose(motion['shifts'][7:, 0, 1], expected)
        assert ms['ok'][-1, 0]
    assert np.load(out / 'ref_mean.npy')[2, 40, 40] == pytest.approx(220 / n_t)
    last = next(registered_run_volumes(out, video, start=start + n_t - 1))
    assert last[2, 40, 40] == 220
    carry_xy, _ = RunFlow(out).shifts([np.argwhere(masks)], start + np.arange(7, n_t))
    np.testing.assert_allclose(carry_xy[:, 0, 1], expected)


@pytest.mark.parametrize('dz', [.5, -.5, 1.5, -1.5])
def test_nearest_registration_uses_the_propagated_plane(dz):
    shape = (6, 2, 2)
    coords = [np.array([[z, 0, 0]]) for z in range(shape[0])]
    labels = np.arange(1, shape[0] + 1)
    placed, dropped, _ = R.place_masks_without_overlap(coords, labels, np.zeros((6, 2)),
                                                        np.ones(6, bool), shape, np.full(6, dz))
    warped, valid = F.warp_volume(placed.astype(np.float32), np.zeros((2, 2, 2), np.float32),
                                  np.full((2, 2), dz), z_interp='nearest', z_edge='drop')
    np.testing.assert_array_equal(valid[:, 0, 0], ~dropped)
    np.testing.assert_array_equal(warped[~dropped, 0, 0], labels[~dropped])


def test_eight_pixel_flow_patch_recognizes_an_aligned_mask():
    image = np.random.default_rng(42).normal(size=(32, 32)).astype(np.float32)
    center = np.array([[16, 16]])
    flow = np.zeros((1, 2, 32, 32), np.float32)
    for ref, expected in [(image, 1.), (np.zeros_like(image), np.nan)]:
        _, quality = F.mask_shifts_from_flow(image[None], [0], 1, ref, center, [center], flow, patch=8, n_threads=1)
        np.testing.assert_allclose(quality[0, 0], expected, atol=1e-6)


@pytest.mark.parametrize('reader', ['carry', 'cnmf'])
def test_unversioned_first_pass_replays_in_its_reference_frame(tmp_path, reader):
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import RunFlow
    from wbfm.utils.traces.cnmf_demixing import registered_run_volumes

    # origin/dev stored decimated fields, nominal five-frame windows and per-frame tile dz.
    start, n_t = 2, 11
    shape = (6, 16, 24)
    fields = np.zeros((3, 2, 4, 6), np.float16)
    fields[-1, 1] = 5
    np.savez_compressed(tmp_path / 'flow.npz', window_flows=fields, step=4, window=5,
                        window_starts=[0, 5, 10], slabs=np.array([]), slab_flows=np.zeros(0, np.float16))
    np.savez(tmp_path / 'motion.npz', start=start, end=start + n_t, centers=[[8, 12]], active=[True],
             global_offsets=np.zeros((n_t, 2)), z_shifts=np.full((n_t, 1), .5, np.float32),
             quality=np.ones((n_t, 1)), residual=np.zeros((n_t, 1, 2)), flow_z_interp='nearest', flow_z_edge='clamp')
    mask = np.zeros(shape, np.uint16)
    mask[1, 8, 12] = 1
    np.savez_compressed(tmp_path / 'masks_ref.npz', labels=mask)

    # Window centres 2, 7, 12 gave final dx=3. Nearest rounded the absolute source plane.
    dx = np.interp(np.arange(n_t), [2, 7, 12], [0, 0, 5])
    z, _, x = np.indices(shape)
    raw = (100 * z + x).astype(np.float32)
    movie = np.stack([np.roll(raw, int(d), axis=2) for d in np.r_[np.zeros(start), dx]])
    np.save(tmp_path / 'ref_mean.npy', raw[[0, 2, 2, 4, 4, 5]])
    shifts = np.zeros((n_t, 1, 2))
    shifts[:, 0, 1] = dx
    np.savez(tmp_path / 'mask_shifts.npz', shifts=shifts)
    if reader == 'carry':
        xy, _ = RunFlow(tmp_path).shifts([np.argwhere(mask)])
        np.testing.assert_allclose(xy, np.load(tmp_path / 'mask_shifts.npz')['shifts'])
    else:
        last = next(registered_run_volumes(tmp_path, movie, start=start + n_t - 1))
        np.testing.assert_array_equal(last[:, :, 4:-5], np.load(tmp_path / 'ref_mean.npy')[:, :, 4:-5])


@pytest.mark.parametrize('continuous', [False, True])
def test_brightness_change_in_repeating_layers_keeps_axial_position(continuous):
    layers = np.tile([1, 5, 2], 3).astype(np.float32)
    profiles = np.stack([6 * layers + 2, 2 * layers])[:, None, :]
    template = profiles.mean(axis=0)
    if continuous:
        shifts, quality = R.z_shifts_from_profiles(profiles, template, np.array([True]))
    else:
        shifts, quality = R.profile_z_shift(template, profiles)
    np.testing.assert_array_equal(shifts, 0)
    np.testing.assert_allclose(quality, 1)


@pytest.mark.parametrize('model', ['flow', 'tiles'])
def test_singleton_window_checks_registered_neighbours(model):
    from scipy.ndimage import uniform_filter1d

    image = np.random.default_rng(42).normal(100, 25, (64, 64)).astype(np.float32)
    grid = R.TileGrid((1, 64, 64), size=32, stride=32)
    active = np.ones(4, bool)
    starts = np.array([0, 5, 10])
    # The last three frames translate by 3 px per frame to reach the final measured dx=9.
    dx = np.interp(np.arange(11), [2, 7, 10], [0, 0, 9]).astype(int)
    movie = np.stack([np.roll(image, d, axis=1) for d in dx])
    for smeared in (False, True):
        if smeared:
            movie[-1] = uniform_filter1d(movie[-1], 17, axis=1)
        if model == 'flow':
            fields = np.zeros((3, 2, 64, 64), np.float32)
            fields[-1, 1] = 9
            quality, residual = F.flow_volume_quality(movie, fields, starts, 5, grid, active)
        else:
            fields = np.zeros((3, 4, 2), np.float32)
            fields[-1, :, 1] = 9
            shifts, quality, residual = R.refine_per_volume(movie, grid, active, fields, starts, 5)
            np.testing.assert_array_equal(shifts[-1, 0], [0, 9])
        flagged = R.twitch_flags(grid.centers, grid.centers, active, quality, residual)
        assert np.isfinite(quality[-1, 0]) and (quality[-1, 0] < .9) == smeared
        assert bool(flagged[-1, 0]) == smeared


@pytest.mark.parametrize('model', ['flow', 'tiles'])
def test_complete_eight_pixel_motion_tiles_pass_quality(model):
    from scipy.ndimage import gaussian_filter

    image = np.zeros((64, 64), np.float32)
    for y, x in [(25, 25), (30, 30), (41, 41), (46, 46)]:
        image[y, x] = 10000
    image = gaussian_filter(image, 1)
    movie = np.stack([image] * 5)
    grid = R.TileGrid((4, 64, 64), size=8, stride=8)
    active = R.active_tiles_2d(image, grid)
    assert active.any()
    if model == 'flow':
        quality = F.estimate_flow_motion(movie, grid, active, window=5, n_threads=1)[4]
    else:
        quality = R.estimate_tile_motion(movie, grid, active, window=5)[4]
    np.testing.assert_allclose(quality[:, active], 1, atol=1e-6)


def test_constant_search_patch_keeps_flow_displacement():
    ref = np.zeros((32, 32), np.float32)
    center = np.array([[16, 16]])
    fields = np.zeros((1, 2, 32, 32), np.float32)
    fields[:, 1] = 3
    shifts, q = F.mask_shifts_from_flow(ref[None], [0], 1, ref, center, [center], fields, patch=8,
                                        search_radius=2, n_threads=1)
    np.testing.assert_array_equal(shifts[0, 0], [0, 3])
    assert np.isnan(q[0, 0])
