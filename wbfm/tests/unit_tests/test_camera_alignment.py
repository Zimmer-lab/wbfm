"""Red / green camera alignment from the data (estimate_camera_alignment_tiles, PreprocessingSettings 'data' method)"""
import cv2
import numpy as np
import pytest

from wbfm.utils.external.utils_rigid_alignment import estimate_camera_alignment_tiles, check_camera_alignment, \
    apply_alignment_matrix_to_stack, tile_shifts, cumulative_alignment_of_stack, CameraAlignmentFitError


def _blobs(shape=(400, 560), n=260, sigma=2.0, seed=0, region=None, intensities=None):
    """A worm-like image: Gaussian blobs in a band (region: slice pair), dark elsewhere"""
    rng = np.random.default_rng(seed)
    ny, nx = shape
    ys = rng.uniform(60, ny - 60, n)
    xs = rng.uniform(60, nx - 60, n)
    if region is not None:
        ys = rng.uniform(region[0][0], region[0][1], n)
        xs = rng.uniform(region[1][0], region[1][1], n)
    amp = rng.uniform(200, 1000, n) if intensities is None else intensities
    yy, xx = np.mgrid[0:ny, 0:nx]
    img = np.zeros(shape, np.float32)
    for y, x, a in zip(ys, xs, amp):
        r = 4 * sigma
        y0, y1, x0, x1 = int(max(y - r, 0)), int(min(y + r + 1, ny)), int(max(x - r, 0)), int(min(x + r + 1, nx))
        img[y0:y1, x0:x1] += a * np.exp(-((yy[y0:y1, x0:x1] - y) ** 2 + (xx[y0:y1, x0:x1] - x) ** 2) / (2 * sigma ** 2))
    return img + 100, (ys, xs, amp)


def _similarity(rot_deg, scale, tx, ty, centre):
    """2x3 matrix (template coords -> moving coords) of a rotation / scale about centre plus a translation"""
    M = cv2.getRotationMatrix2D(centre, rot_deg, scale)
    M[:, 2] += (tx, ty)
    return M.astype(np.float32)


def _moving_from_template(template, M):
    """moving(M p) = template(p): what the second camera sees if M maps template coords to moving coords"""
    return cv2.warpAffine(template, M, (template.shape[1], template.shape[0]), flags=cv2.INTER_LINEAR,
                          borderValue=float(np.median(template)))


def _max_displacement(M1, M2, shape):
    ny, nx = shape
    pts = np.array([[x, y] for y in (0, ny - 1) for x in (0, nx - 1)] + [[nx / 2, ny / 2]], np.float32)
    return float(np.max(np.hypot(*((pts @ M1[:, :2].T + M1[:, 2]) - (pts @ M2[:, :2].T + M2[:, 2])).T)))


@pytest.mark.parametrize('rot, scale, tx, ty', [(0., 1., 0., 0.), (1.5, 1.0, 6.0, -4.0), (-0.7, 1.008, -9.5, 12.3)])
def test_tiles_recover_a_known_similarity(rot, scale, tx, ty):
    red, _ = _blobs()
    M_true = _similarity(rot, scale, tx, ty, (red.shape[1] / 2, red.shape[0] / 2))
    green = _moving_from_template(red, M_true)
    M, qc = estimate_camera_alignment_tiles(red, green)
    assert _max_displacement(M, M_true, red.shape) < 0.3
    assert qc['rotation_deg'] == pytest.approx(rot, abs=0.05)
    assert qc['scale'] == pytest.approx(scale, abs=0.002)
    assert qc['residual_p90_px'] < 0.5
    assert qc['converged']
    assert (check_camera_alignment(qc) != []) == (abs(rot) > 1)       # 1.5 deg is flagged as implausible
    # the matrix aligns green onto red in the convention of preprocessing
    aligned = apply_alignment_matrix_to_stack(green[None], M)[0]
    inner = (slice(80, -80), slice(80, -80))
    assert np.corrcoef(aligned[inner].ravel(), red[inner].ravel())[0, 1] > 0.98


def test_different_content_and_background_do_not_bias_the_fit():
    """Green: the same neurons, but broader, with other brightness, plus noise and some green-only spots (gut
    autofluorescence); the worm covers only part of the field (background tiles must be ignored)"""
    region = ((120, 280), (80, 480))
    red, (ys, xs, amp) = _blobs(region=region, n=180, sigma=1.8, seed=1)
    rng = np.random.default_rng(2)
    green_obj, _ = _blobs(region=region, n=180, sigma=2.6, seed=1, intensities=amp * rng.uniform(0.2, 1.5, len(amp)))
    extra, _ = _blobs(region=region, n=25, sigma=3.0, seed=7)
    M_true = _similarity(0.3, 0.997, 3.2, -1.7, (red.shape[1] / 2, red.shape[0] / 2))
    green = _moving_from_template(green_obj + extra - 100, M_true) + rng.normal(0, 15, red.shape).astype(np.float32)
    M, qc = estimate_camera_alignment_tiles(red, green)
    # within the worm (where it matters) the alignment is sub-pixel
    yy, xx = np.mgrid[region[0][0]:region[0][1]:10, region[1][0]:region[1][1]:10]
    pts = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)
    err = np.hypot(*((pts @ M[:, :2].T + M[:, 2]) - (pts @ M_true[:, :2].T + M_true[:, 2])).T)
    assert err.max() < 0.5
    assert qc['n_tiles'] < qc['n_tiles_total']          # background tiles were left out


def test_too_little_common_structure_raises():
    red, _ = _blobs(region=((10, 40), (10, 40)), n=3)
    green = np.random.default_rng(0).normal(100, 5, red.shape).astype(np.float32)
    with pytest.raises(CameraAlignmentFitError):
        estimate_camera_alignment_tiles(red, green)


def test_check_flags_implausible_alignments():
    good = dict(rotation_deg=0.1, scale=1.002, residual_p90_px=0.4, inlier_fraction=0.9)
    assert check_camera_alignment(good) == []
    assert len(check_camera_alignment(dict(good, rotation_deg=1.75))) == 1
    assert len(check_camera_alignment(dict(good, scale=0.97))) == 1
    assert len(check_camera_alignment(dict(good, residual_p90_px=3.0, inlier_fraction=0.3))) == 2
    assert len(check_camera_alignment(dict(good, converged=False, n_iterations=5))) == 1


def test_tile_shift_sign_convention():
    """tile_shifts gives the shift to apply to the moving image (moving content at p - shift matches template at p)"""
    red, _ = _blobs()
    green = np.roll(red, (3, -5), axis=(0, 1))           # green content sits at p + (3, -5)
    ts = [t for t in tile_shifts(red, green) if t['corr'] > 0.9]
    assert np.median([t['dy'] for t in ts]) == pytest.approx(-3, abs=0.1)
    assert np.median([t['dx'] for t in ts]) == pytest.approx(5, abs=0.1)


def _settings_with_raw(red4d, green4d):
    from wbfm.utils.general.preprocessing.utils_preprocessing import PreprocessingSettings
    s = PreprocessingSettings(do_background_subtraction=False)
    s._raw_red_data = red4d
    s._raw_green_data = green4d
    return s


@pytest.mark.parametrize('mirrored', [False, True])
def test_data_method_end_to_end_with_and_without_mirroring(mirrored):
    """calculate_warp_mat('data') on raw 4d data; preprocessing the green channel (mirrored if the dataset is) then
    lands on red"""
    from types import SimpleNamespace
    red2d, _ = _blobs(seed=3)
    M_true = _similarity(0.4, 1.003, -4.0, 2.5, (red2d.shape[1] / 2, red2d.shape[0] / 2))
    green2d = _moving_from_template(red2d, M_true)
    if mirrored:
        green2d = np.flip(green2d, axis=-1).copy()      # what the green camera records
    T, Z = 12, 3
    red = np.repeat(np.repeat(red2d[None, None], Z, 1), T, 0).astype(np.uint16)
    green = np.repeat(np.repeat(green2d[None, None], Z, 1), T, 0).astype(np.uint16)
    s = _settings_with_raw(red, green)
    cfg = SimpleNamespace(config=dict(dataset_params=dict(red_and_green_mirrored=mirrored)))
    s.calculate_warp_mat(cfg)
    assert s.camera_alignment_qc['problems'] == []
    from wbfm.utils.general.preprocessing.utils_preprocessing import perform_preprocessing
    s.do_mirroring = mirrored                             # as preprocessing sets it for the green channel
    out = perform_preprocessing(green[0].astype(np.float32), s, which_frame=0, which_channel='green')
    inner = (slice(None), slice(80, -80), slice(80, -80))
    assert np.corrcoef(out[inner].ravel(), red[0][inner].ravel().astype(float))[0, 1] > 0.98


def test_camera_alignment_is_applied_before_the_rigid_per_plane_alignment():
    """Green: camera matrix first (raw green camera -> red camera), then red's per-plane matrices"""
    from wbfm.utils.general.preprocessing.utils_preprocessing import PreprocessingSettings, perform_preprocessing
    rng = np.random.default_rng(0)
    vol = rng.uniform(0, 1000, (3, 64, 80)).astype(np.float32)
    cam = _similarity(2.0, 1.0, 3.0, -2.0, (40, 32))
    plane = {(1, 0): _similarity(0, 1.0, 1.5, 0.0, (40, 32)), (1, 2): _similarity(-1.0, 1.0, 0.0, 2.0, (40, 32))}
    s = PreprocessingSettings(do_background_subtraction=False, do_rigid_alignment=True, to_use_previous_warp_matrices=True)
    s.all_warp_matrices = {0: plane}
    s._camera_alignment_matrix = cam
    out = perform_preprocessing(vol.copy(), s, which_frame=0, which_channel='green')
    expected = cumulative_alignment_of_stack(apply_alignment_matrix_to_stack(vol.copy(), cam), plane)
    np.testing.assert_allclose(out, expected)


def test_partly_wrong_fit_is_flagged():
    """Left half of green related to red by one shift, right half by another (5 px apart): the check must say so"""
    red, _ = _blobs(seed=4)
    M_a = _similarity(0, 1.0, 1.0, 0.0, (280, 200))
    M_b = _similarity(0, 1.0, 6.0, 0.0, (280, 200))
    green = _moving_from_template(red, M_a)
    green[:, 280:] = _moving_from_template(red, M_b)[:, 280:]
    M, qc = estimate_camera_alignment_tiles(red, green)
    assert check_camera_alignment(qc) != []
    assert qc['residual_p90_px'] > 1.5                  # over all tiles, not bounded by the RANSAC threshold


def test_camera_fit_skipped_when_alignment_is_off():
    s = _settings_with_raw(None, None)                   # no data: would fail if it tried to fit
    s.align_green_red_cameras = False
    s.calculate_warp_mat(None)
    assert s.camera_alignment_matrix is None and s.camera_alignment_qc == {}


def test_structureless_green_falls_back_to_ecc_with_a_warning(caplog):
    red2d, _ = _blobs(seed=5)
    rng = np.random.default_rng(1)
    T, Z = 12, 2
    red = np.repeat(np.repeat(red2d[None, None], Z, 1), T, 0).astype(np.uint16)
    green = rng.normal(100, 3, red.shape).astype(np.uint16)
    s = _settings_with_raw(red, green)
    import logging
    with caplog.at_level(logging.WARNING):
        s.calculate_warp_mat(None)
    assert s.camera_alignment_matrix is not None
    assert 'tile-based fit failed' in s.camera_alignment_qc['problems'][0]
    assert 'CHECK THE CAMERA ALIGNMENT' in caplog.text


@pytest.mark.parametrize('num_frames', [1, 2, 8, 10])
def test_short_crop_ecc_fallback_samples_the_last_volume(num_frames):
    # A single tile cannot constrain the similarity fit. Only the last volume has texture for ECC.
    red = np.zeros((num_frames, 2, 64, 64), dtype=np.uint16)
    red[-1] = np.random.default_rng(42).integers(0, 1000, red.shape[1:])
    settings = _settings_with_raw(red, red.copy())
    settings.calculate_warp_mat(None)
    assert 'tile-based fit failed' in settings.camera_alignment_qc['problems'][0]
    np.testing.assert_allclose(settings.camera_alignment_matrix, np.eye(2, 3), atol=0.01)


def test_ecc_method_mirrors_green_too():
    """'data_ecc' on a mirrored dataset: the matrix is for the mirrored green, as preprocessing applies it"""
    from types import SimpleNamespace
    from wbfm.utils.general.preprocessing.utils_preprocessing import perform_preprocessing
    red2d, _ = _blobs(seed=6)
    M_true = _similarity(0, 1.0, -3.0, 2.0, (red2d.shape[1] / 2, red2d.shape[0] / 2))
    green2d = np.flip(_moving_from_template(red2d, M_true), axis=-1).copy()
    T, Z = 12, 2
    red = np.repeat(np.repeat(red2d[None, None], Z, 1), T, 0).astype(np.uint16)
    green = np.repeat(np.repeat(green2d[None, None], Z, 1), T, 0).astype(np.uint16)
    s = _settings_with_raw(red, green)
    s.camera_alignment_method = 'data_ecc'
    s.calculate_warp_mat(SimpleNamespace(config=dict(dataset_params=dict(red_and_green_mirrored=True))))
    s.do_mirroring = True
    out = perform_preprocessing(green[0].astype(np.float32), s, which_frame=0, which_channel='green')
    inner = (slice(None), slice(80, -80), slice(80, -80))
    assert np.corrcoef(out[inner].ravel(), red[0][inner].ravel().astype(float))[0, 1] > 0.95
