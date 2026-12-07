"""Rerun the pipeline's camera-alignment fit (calculate_alignment_matrix_two_stacks, ECC affine, settings as in the
projects: max over z and over time of every 50th volume, gauss_filt_sigma None) on the PREPROCESSED red / green videos
(green already camera-aligned): a correct fit returns ~identity where the residual is ~0. Also: the same ECC on the
mean of 60 middle volumes (max over z), and per time point (every 100th volume) to see how stable the fit is.
    python -I camera_ecc_test.py PROJECT ..."""
import sys
from pathlib import Path
import numpy as np, yaml
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
from wbfm.utils.external.utils_rigid_alignment import calculate_alignment_matrix_two_stacks


def summary(M, ny, nx):
    M = np.asarray(M, float)
    A, t = M[:, :2], M[:, 2]
    rot = np.degrees(np.arctan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1]))
    # displacement of the image centre and corners under the matrix (px)
    pts = np.array([[nx / 2, ny / 2], [0, 0], [nx, 0], [0, ny], [nx, ny]], float)
    d = pts @ A.T + t - pts
    return f'rot {rot:+.2f} deg, scale {np.sqrt(abs(np.linalg.det(A))):.4f}, centre shift {np.round(d[0], 1)}, ' \
           f'max corner shift {np.hypot(*d[1:].T).max():.1f} px'


for p in sys.argv[1:]:
    P = Path(p)
    c = yaml.safe_load(open(P / 'dat/preprocessing_config.yaml'))
    R, G = (zarr_reader_folder_or_zipstore(c[k]) for k in ('preprocessed_red_fname', 'preprocessed_green_fname'))
    T = R.shape[0]
    ny, nx = R.shape[2:]
    ts = np.arange(10, T, 50)
    rz = np.array([np.asarray(R[t]).max(0) for t in ts], np.float32)
    gz = np.array([np.asarray(G[t]).max(0) for t in ts], np.float32)
    print(P.name[-32:])
    M = calculate_alignment_matrix_two_stacks([rz.max(0)], [gz.max(0)], use_only_first_pair=False, gauss_filt_sigma=None)
    print('   pipeline method (max over time):', summary(M, ny, nx))
    mid = range(T // 2 - 30, T // 2 + 30)
    rm = np.mean([np.asarray(R[t], np.float32) for t in mid], 0).max(0)
    gm = np.mean([np.asarray(G[t], np.float32) for t in mid], 0).max(0)
    M = calculate_alignment_matrix_two_stacks([rm], [gm], use_only_first_pair=False, gauss_filt_sigma=None)
    print('   mean of 60 middle volumes        :', summary(M, ny, nx))
    for i in range(0, len(ts), 2):
        try:
            M = calculate_alignment_matrix_two_stacks([rz[i]], [gz[i]], use_only_first_pair=False, gauss_filt_sigma=None)
            print(f'   volume {ts[i]:5d}                     :', summary(M, ny, nx))
        except Exception as e:
            print(f'   volume {ts[i]:5d}: ECC failed {type(e).__name__}')
