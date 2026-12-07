"""New camera alignment (estimate_camera_alignment_tiles, branch fix-camera-alignment) vs the old ECC fit, both on the
PREPROCESSED red / green of a project (green already aligned with the old matrix, so the result is the residual
correction). Judge: green/red correlation (DoG, max over z) of the tiles with structure, after applying each matrix, on
volumes NOT used for the fit.
    PYTHONPATH=<fix-camera-alignment worktree> python -I camera_new_vs_ecc.py PROJECT ..."""
import sys
from pathlib import Path
import numpy as np, yaml, cv2
from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
from wbfm.utils.external import utils_rigid_alignment as U
assert 'dlc_for_wbfm_camera' in U.__file__, U.__file__


def score(R, G, M, ts):
    rs = []
    for t in ts:
        r = np.asarray(R[t]).max(0).astype(np.float32)
        g = np.asarray(G[t]).max(0).astype(np.float32)
        if M is not None:
            g = cv2.warpAffine(g, M, (g.shape[1], g.shape[0]), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
        a, b = U._dog(r), U._dog(g)
        for y0 in range(0, a.shape[0] - 127, 64):
            for x0 in range(0, a.shape[1] - 127, 64):
                ta, tb = a[y0:y0 + 128, x0:x0 + 128], b[y0:y0 + 128, x0:x0 + 128]
                if ta.std() > 0 and tb.std() > 0:
                    rs.append((ta.std(), np.corrcoef(ta.ravel(), tb.ravel())[0, 1]))
    rs = np.array(rs)
    keep = rs[:, 0] >= np.percentile(rs[:, 0], 70)            # the tiles with the most structure (the worm)
    return float(np.median(rs[keep, 1]))


for p in sys.argv[1:]:
    P = Path(p)
    c = yaml.safe_load(open(P / 'dat/preprocessing_config.yaml'))
    R, G = (zarr_reader_folder_or_zipstore(c[k]) for k in ('preprocessed_red_fname', 'preprocessed_green_fname'))
    T = R.shape[0]
    fit_ts = np.arange(10, T, 50)[:20]
    test_ts = np.arange(35, T, 100)[:10]
    rm = [np.asarray(R[t]).max(0).astype(np.float32) for t in fit_ts]
    gm = [np.asarray(G[t]).max(0).astype(np.float32) for t in fit_ts]
    M_new, qc = U.estimate_camera_alignment_tiles(rm, gm)
    M_ecc = U.calculate_alignment_matrix_two_stacks([np.max(rm, 0)], [np.max(gm, 0)], use_only_first_pair=False)
    A = M_ecc[:, :2]
    ecc_rot = np.degrees(np.arctan2(A[0, 1] - A[1, 0], A[0, 0] + A[1, 1]))
    print(f"{P.name[-32:]}: as preprocessed r={score(R, G, None, test_ts):.3f} | new: r={score(R, G, M_new, test_ts):.3f} "
          f"(rot {qc['rotation_deg']:+.2f} deg, scale {qc['scale']:.4f}, t ({qc['translation_x']:+.1f}, "
          f"{qc['translation_y']:+.1f}), resid p90 {qc['residual_p90_px']:.2f} px, inliers {qc['inlier_fraction']:.2f}, "
          f"problems {U.check_camera_alignment(qc)}) | old ECC: r={score(R, G, M_ecc, test_ts):.3f} (rot {ecc_rot:+.2f} "
          f"deg, scale {np.sqrt(abs(np.linalg.det(A))):.4f})", flush=True)
