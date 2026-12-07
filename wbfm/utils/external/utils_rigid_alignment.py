# Based off code by Lukas Hille
# See originals in: Y:\shared_projects\notebooks\LukasNotebooks
import cv2
import numpy as np
from tqdm.auto import tqdm

##
## Utilities
##


def merge_matrices(mat1, mat2):
    # this function calculates the overall transformation of two given warp matrix
    # the warp matrix which combines both given warp matrix is given back

    # creaty identity matrix of size 3x3
    firstMul = np.identity(3)
    secondMul = np.identity(3)
    # copy the given matrix into the 3x3 matrix
    # it is necessary to distinguishe by size
    (x, y) = mat1.shape
    affine = True
    if x < 3:
        firstMul[0:2, :] = mat1
    else:
        affine = False
        firstMul = mat1
    (x, y) = mat2.shape
    if x < 3:
        secondMul[0:2, :] = mat2
    else:
        affine = False
        firstMul = mat2
    # calculate the dot product of mat1 and mat2
    mat_combine = secondMul.dot(firstMul)
    # return the affine matrix
    if affine:
        return mat_combine[0:2, :]
    # return the homography matrix
    return mat_combine


def get_warp_mat(im_prev, im_next, warp_mat):
    warp_new = calc_warp_ECC(im_prev, im_next)
    # if warp_new is None:
    #     print(f"Skipping plane {i}, error {error_mode}")
    #     warp_new = np.identity(3)[0:2,:]

    return merge_matrices(warp_mat, warp_new)


##
## Alignment
##

def calc_warp_ECC(im1_gray, im2_gray, warp_mode=cv2.MOTION_EUCLIDEAN,
                  termination_eps=2e-2,
                  number_of_iterations=10000,
                  gauss_filt_sigma=None):
    # prefilter Images, helps to correlate
    # for best performance a filter which keeps good features to align should be used.
    # for example: with strong differences in brightnes but identical edges an edge dector can be used to filter.

    # Find size of image1
    sz = im1_gray.shape

    # Define the motion model (more freedom needs more computational time)
    # Translation, Euclidean, Affine, Homography
    # given by Parameter
    # warp_mode = cv2.MOTION_EUCLIDEAN
    # (as function parameter)

    # Define 2x3 or 3x3 matrices and initialize the matrix to identity
    if warp_mode == cv2.MOTION_HOMOGRAPHY:
        warp_matrix = np.eye(3, 3, dtype=np.float32)
    else:
        warp_matrix = np.eye(2, 3, dtype=np.float32)

    # Specify the number of iterations.
    # number_of_iterations = 10000

    # Specify the threshold of the increment
    # in the correlation coefficient between two iterations
    # (precision vs computational time)
    # termination_eps = 1e-4;
    # (as function parameter)

    # Define termination criteria
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, number_of_iterations, termination_eps)

    # Run the ECC algorithm. The results are stored in warp_matrix.
    # Depends on version of cv2
    if gauss_filt_sigma is not None:
        # Both images: smoothing only the template biases the fit toward matching blur instead of position
        kernel_sz = (5, 5)
        im1_gray = cv2.GaussianBlur(im1_gray.astype('float32'), kernel_sz, gauss_filt_sigma)
        im2_gray = cv2.GaussianBlur(im2_gray.astype('float32'), kernel_sz, gauss_filt_sigma)
    try:
        (cc, warp_matrix) = cv2.findTransformECC(im1_gray.astype('float32'), im2_gray.astype('float32'), warp_matrix,
                                                 warp_mode, criteria, None)
    except TypeError:
        (cc, warp_matrix) = cv2.findTransformECC(im1_gray.astype('float32'), im2_gray.astype('float32'), warp_matrix,
                                                 warp_mode, criteria, inputMask=None, gaussFiltSize=1)

    # example to execute the transformation
    # if warp_mode == cv2.MOTION_HOMOGRAPHY :
    # Use warpPerspective for Homography
    # im2_aligned = cv2.warpPerspective (im2_gray, warp_matrix, (sz[1],sz[0]), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    # else :
    # Use warpAffine for Translation, Euclidean and Affine
    # im2_aligned = cv2.warpAffine(im2_gray, warp_matrix, (sz[1],sz[0]), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)

    return warp_matrix


def align_stack_to_middle_slice(stack_to_align, hide_progress=True):
    """
    Takes a z stack (format: ZXY) and rigidly aligns planes sequentially
    """
    # Settings for the actual warping
    sz = stack_to_align[0].shape
    sz = (sz[1], sz[0])
    flags = cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
    # align volumes, starting from the center
    i_center_plane = int(stack_to_align.shape[0] / 2)
    stack_aligned = np.empty_like(stack_to_align)
    stack_aligned[i_center_plane] = stack_to_align[i_center_plane]
    warp_matrices = {}  # (i_prev, i_next) -> matrix

    # From i_center_plane to 0
    # Calculates the matrix per plane, and cumulatively multiplies them
    warp_mat = np.identity(3)[0:2, :]
    for i in tqdm(range(i_center_plane, 0, -1), disable=hide_progress):
        im_next, im_prev = stack_to_align[i - 1], stack_to_align[i]
        warp_mat = get_warp_mat(im_prev, im_next, warp_mat)
        warp_matrices[(i, i - 1)] = warp_mat.copy()
        stack_aligned[i - 1] = cv2.warpAffine(im_next, warp_mat, sz, flags=flags)

    # From i_center_plane to end (usually 33)
    warp_mat = np.identity(3)[0:2, :]
    for i in tqdm(range(i_center_plane, (stack_to_align.shape[0] - 1)), disable=hide_progress):
        im_prev, im_next = stack_to_align[i], stack_to_align[i + 1]
        warp_mat = get_warp_mat(im_prev, im_next, warp_mat)
        warp_matrices[(i, i + 1)] = warp_mat.copy()
        stack_aligned[i + 1] = cv2.warpAffine(im_next, warp_mat, sz, flags=flags)

    return stack_aligned, warp_matrices


def calculate_alignment_matrix_two_stacks(stack_template: np.ndarray, stack_rotated: np.ndarray, hide_progress=True,
                                          use_only_first_pair=True, gauss_filt_sigma=2.5) -> np.ndarray:
    """
    Takes two z stacks (format: ZXY) and rigidly aligns plane, returning only the warp matrices

    Parameters
    ----------
    stack_template: stack to align to
    stack_rotated: stack to align
    hide_progress
    use_only_first_pair: flag for using the first pair only (stacks might be full videos)
    gauss_filt_sigma: sigma for gaussian filter to apply to images before alignment

    Returns
    -------

    """
    warp_matrices = []

    warp_mat = np.identity(3)[0:2, :]
    for i, (im0, im1) in enumerate(tqdm(zip(stack_template, stack_rotated), disable=hide_progress)):
        warp_mat = calc_warp_ECC(im0, im1, termination_eps=1e-6, warp_mode=cv2.MOTION_AFFINE,
                                 gauss_filt_sigma=gauss_filt_sigma)
        if use_only_first_pair:
            break
        else:
            warp_matrices.append(warp_mat)

    if use_only_first_pair:
        final_warp_mat = warp_mat
    else:
        final_warp_mat = np.mean(np.array(warp_matrices), axis=0)

    return final_warp_mat


class CameraAlignmentFitError(ValueError):
    """The camera alignment cannot be fit from the data (too little common structure in the two channels)"""


def _dog(img, sigmas=(1., 4.)):
    img = np.asarray(img, dtype=np.float32)
    return cv2.GaussianBlur(img, (0, 0), sigmas[0]) - cv2.GaussianBlur(img, (0, 0), sigmas[1])


def tile_shifts(template: np.ndarray, moving: np.ndarray, tile: int = 128, step: int = 64,
                upsample_factor: int = 20, origins: list = None) -> list:
    """
    Local shifts between two 2d images, per square tile, by phase correlation of their difference-of-Gaussians

    Returns a list of dicts: tile centre (x, y), shift (dx, dy) to apply to `moving` to match `template` (skimage
    convention), and the correlation of the two tiles after that shift (low: the tile has no common structure, e.g.
    background, and its shift is meaningless), and the tile's origin (y0, x0)

    origins: only these tiles (list of (y0, x0)); default: all tiles on the grid
    """
    from skimage.registration import phase_cross_correlation
    from scipy import ndimage
    a_full, b_full = _dog(template), _dog(moving)
    ny, nx = a_full.shape
    if origins is None:
        origins = [(y0, x0) for y0 in range(0, max(ny - tile, 0) + 1, step)
                   for x0 in range(0, max(nx - tile, 0) + 1, step)]
    out = []
    for y0, x0 in origins:
        a = a_full[y0:y0 + tile, x0:x0 + tile]
        b = b_full[y0:y0 + tile, x0:x0 + tile]
        if a.std() == 0 or b.std() == 0:
            continue
        s, _, _ = phase_cross_correlation(a, b, upsample_factor=upsample_factor, normalization=None)
        b_shifted = ndimage.shift(b, s, order=1)
        r = float(np.corrcoef(a.ravel(), b_shifted.ravel())[0, 1])
        out.append(dict(x=x0 + a.shape[1] / 2 - 0.5, y=y0 + a.shape[0] / 2 - 0.5, dx=float(s[1]), dy=float(s[0]),
                        corr=r, y0=y0, x0=x0))
    return out


def estimate_camera_alignment_tiles(templates, movings, tile: int = 128, step: int = 64, min_corr: float = 0.5,
                                    model: str = 'similarity', ransac_threshold: float = 1.0,
                                    max_iterations: int = 5, converged_px: float = 0.25):
    """
    Robust alignment of one camera to another from (pairs of) 2d images, e.g. max projections of a few volumes

    Per tile, the local shift is measured by phase correlation (tile_shifts); tiles without common structure
    (correlation < min_corr after the shift) are left out. The tile shifts of all image pairs together are fit by one
    transformation with RANSAC: 'similarity' (rotation, uniform scale, translation; the default) or 'affine'. Unlike a
    single ECC fit of a full affine model to whole images, this is not pulled by background, and a few tiles with
    different content in the two channels (e.g. GCaMP vs a nuclear marker) are outliers rather than bias.

    Returns
    -------
    warp_mat: 2x3 matrix in the convention of apply_alignment_matrix_to_stack (cv2.warpAffine with WARP_INVERSE_MAP:
        it maps template coordinates to moving coordinates)
    qc: dict with the number of tiles used, the inlier fraction (tiles within ransac_threshold px after the alignment),
        whether the iterations converged, rotation (deg), scale, translation, and the median / p90 of the tile shifts
        left after the alignment (px; over all tiles used, and the p90 over the inliers only)
    """
    if np.ndim(templates) == 2:
        templates, movings = [templates], [movings]
    templates = [np.asarray(a, dtype=np.float32) for a in templates]
    movings = [np.asarray(b, dtype=np.float32) for b in movings]
    if model == 'similarity':
        fit = cv2.estimateAffinePartial2D
    elif model == 'affine':
        fit = cv2.estimateAffine2D
    else:
        raise ValueError(f"model must be 'similarity' or 'affine', not {model}")
    opt = dict(method=cv2.RANSAC, ransacReprojThreshold=ransac_threshold, maxIters=5000, confidence=0.999)

    selected = [None] * len(templates)     # per image pair: the tiles with common structure, from the first pass
    n_total = 0

    def points(M):
        """Tile correspondences between the template and the moving images aligned with M (template coords)"""
        nonlocal n_total
        src, dst = [], []
        for i, (a, b) in enumerate(zip(templates, movings)):
            aligned = cv2.warpAffine(b, M, (b.shape[1], b.shape[0]), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_REPLICATE)
            ts = tile_shifts(a, aligned, tile=tile, step=step, origins=selected[i])
            if selected[i] is None:
                n_total += len(ts)
                ts = [s for s in ts if s['corr'] >= min_corr]
                selected[i] = [(s['y0'], s['x0']) for s in ts]
            for s in ts:
                # template point p lies at p - shift in the aligned image
                src.append((s['x'], s['y']))
                dst.append((s['x'] - s['dx'], s['y'] - s['dy']))
        return np.array(src, np.float32).reshape(-1, 2), np.array(dst, np.float32).reshape(-1, 2), n_total

    # Iterative: a tile's phase-correlation shift averages the displacement over the tile, weighted by its content,
    # so a rotation / scale is underestimated in one pass; after warping with the current estimate the remaining
    # shifts are small and nearly uniform per tile, and the correction converges (until it moves no point of the
    # image by more than converged_px). If it does not, the two channels are not related by one such transformation
    # (or the tiles are ambiguous), and the qc says so. The correction is measured at the tiles used (where the
    # sample is), not at the image corners, which a tiny rotation moves a lot
    M3 = np.eye(3)
    converged, n_done, corrections = False, 0, []
    for n_done in range(1, max_iterations + 1):
        src, dst, n_total = points(M3[:2].astype(np.float32))
        if len(src) < 6:
            raise CameraAlignmentFitError(f"Camera alignment: only {len(src)} of {n_total} tiles have common structure in both "
                             f"channels (correlation >= {min_corr}); cannot fit")
        R, inliers = fit(src, dst, **opt)      # OpenCV's RANSAC uses a fixed seed: same data, same matrix
        if R is None:
            raise CameraAlignmentFitError("Camera alignment: the fit of the tile shifts failed")
        R3 = np.eye(3)
        R3[:2] = R
        # template p -> aligned coords R p -> moving coords M (R p)
        M3 = M3 @ R3
        corrections.append(float(np.max(np.hypot(*(src @ R[:, :2].T + R[:, 2] - src).T))))
        if corrections[-1] < converged_px:
            converged = True
            break
    warp_mat = M3[:2].astype(np.float32)
    # Quality: the tile shifts that remain after the final alignment
    src, dst, n_total = points(warp_mat)
    resid = np.hypot(*(dst - src).T)
    inliers = resid <= ransac_threshold
    A = warp_mat[:, :2].astype(np.float64)
    qc = dict(n_tiles=int(len(src)), n_tiles_total=int(n_total), inlier_fraction=float(inliers.mean()),
              converged=bool(converged), n_iterations=int(n_done), corrections_px=[round(c, 3) for c in corrections],
              # OpenCV's convention (cv2.getRotationMatrix2D): positive = counterclockwise as displayed
              rotation_deg=float(np.degrees(np.arctan2(A[0, 1] - A[1, 0], A[0, 0] + A[1, 1]))),
              scale=float(np.sqrt(abs(np.linalg.det(A)))),
              translation_x=float(warp_mat[0, 2]), translation_y=float(warp_mat[1, 2]),
              # over ALL tiles used (inliers only would be bounded by ransac_threshold, hiding a partly wrong fit)
              residual_median_px=float(np.median(resid)), residual_p90_px=float(np.percentile(resid, 90)),
              residual_inlier_p90_px=float(np.percentile(resid[inliers], 90)) if inliers.any() else float('nan'))
    return warp_mat, qc


def check_camera_alignment(qc: dict, max_rotation_deg: float = 1.0, max_scale_change: float = 0.02,
                           max_residual_p90_px: float = 1.5, min_inlier_fraction: float = 0.75) -> list:
    """Problems with a camera alignment (estimate_camera_alignment_tiles qc), as a list of strings (empty: fine)"""
    problems = []
    if abs(qc['rotation_deg']) > max_rotation_deg:
        problems.append(f"rotation {qc['rotation_deg']:.2f} deg > {max_rotation_deg}")
    if abs(qc['scale'] - 1) > max_scale_change:
        problems.append(f"scale {qc['scale']:.4f} differs from 1 by > {max_scale_change}")
    if qc['residual_p90_px'] > max_residual_p90_px:
        problems.append(f"residual p90 {qc['residual_p90_px']:.2f} px > {max_residual_p90_px}")
    if qc['inlier_fraction'] < min_inlier_fraction:
        problems.append(f"only {100 * qc['inlier_fraction']:.0f}% of the tiles agree with the fit")
    if qc.get('converged') is False:
        problems.append(f"the fit did not converge in {qc.get('n_iterations')} iterations")
    return problems


def apply_alignment_matrix_to_stack(stack_to_align: np.ndarray, warp_mat: np.ndarray, hide_progress=True):
    """
    Takes a z stack (zxy) and a single previous alignment matrix, and performs the same alignment

    Parameters
    ----------
    stack_to_align
    warp_mat
    hide_progress

    Returns
    -------

    """
    # Settings for the actual warping
    sz = stack_to_align[0].shape
    sz = (sz[1], sz[0])
    flags = cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
    stack_aligned = np.empty_like(stack_to_align)

    for i_final, i_initial in enumerate(tqdm(range(stack_to_align.shape[0]), disable=hide_progress, leave=False)):
        img = stack_to_align[i_initial, ...]
        stack_aligned[i_final, ...] = cv2.warpAffine(img, warp_mat, sz, flags=flags)

    return stack_aligned


def cumulative_alignment_of_stack(stack_to_align: np.ndarray, previous_warp_matrices: dict, hide_progress=True):
    """
    Takes a z stack (zxy) and a dictionary of previous alignment matrices (indexed by z slice), and performs the same
    alignment

    Cumulative version of apply_alignment_matrix_to_stack, counting out from the center plane

    Parameters
    ----------
    stack_to_align
    previous_warp_matrices
    hide_progress

    Returns
    -------

    """
    # Settings for the actual warping
    sz = stack_to_align[0].shape
    sz = (sz[1], sz[0])
    flags = cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
    # align volumes, starting from the center
    i_center_plane = int(stack_to_align.shape[0] / 2)
    stack_aligned = np.empty_like(stack_to_align)
    stack_aligned[i_center_plane] = stack_to_align[i_center_plane]

    # From i_center_plane to 0
    # Calculates the matrix per plane, and cumulatively multiplies them
    for i in tqdm(range(i_center_plane, 0, -1), disable=hide_progress):
        im_next = stack_to_align[i - 1]
        warp_mat = previous_warp_matrices[(i, i - 1)]
        stack_aligned[i - 1] = cv2.warpAffine(im_next, warp_mat, sz, flags=flags)

    # From i_center_plane to end (usually 33)
    for i in tqdm(range(i_center_plane, (stack_to_align.shape[0] - 1)), disable=hide_progress):
        im_next = stack_to_align[i + 1]
        warp_mat = previous_warp_matrices[(i, i + 1)]
        stack_aligned[i + 1] = cv2.warpAffine(im_next, warp_mat, sz, flags=flags)

    return stack_aligned
