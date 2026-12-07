"""Do the 3D residuals after the 2D flow depend on depth (a tilt / roll that a MIP flow cannot represent)?"""
import sys, numpy as np
import flow3d as X
import wbfm.utils.segmentation.util.utils_reference_segmentation as R
from skimage.feature import peak_local_max
X.NAME = sys.argv[1]
flows = np.load(sys.argv[2], mmap_mode='r'); c = X.CFG[X.NAME]['crop']
ref = X.load_wm(0); ref_d = R.dog_filter(ref)
noise = 1.4826 * np.median(np.abs(ref_d - np.median(ref_d)))
pk = peak_local_max(ref_d, min_distance=4, threshold_abs=8 * noise, exclude_border=(4, 16, 16))
for k in [int(v) for v in sys.argv[3].split(',')]:
    f = np.asarray(flows[k], np.float32)[:, c[0]:c[1], c[2]:c[3]]
    fl = np.stack([np.zeros(ref.shape, np.float32), np.broadcast_to(f[0], ref.shape), np.broadcast_to(f[1], ref.shape)])
    res = X.residuals(ref_d, R.dog_filter(X.warp3(X.load_wm(k), fl)), pk)
    z = pk[:len(res), 0]
    print(f'window {k}: n {len(res)}')
    for lo, hi in [(4, 8), (8, 12), (12, 16), (16, 20)]:
        s = (z >= lo) & (z < hi)
        if s.sum() < 5: continue
        r = res[s]
        print(f'  planes {lo}-{hi}: n {s.sum():3d}  median residual dz {np.median(r[:, 0]):+.2f} dy {np.median(r[:, 1]):+.2f} dx {np.median(r[:, 2]):+.2f}  |xy| {np.median(np.hypot(r[:, 1], r[:, 2])):.1f}')
    # local: regress residual dy, dx on z within neighbourhoods? global linear fit:
    A = np.column_stack([np.ones(len(z)), z - 12, pk[:len(res), 1] / 100, pk[:len(res), 2] / 100])
    for i, nm in [(1, 'dy'), (2, 'dx')]:
        coef, *_ = np.linalg.lstsq(A, res[:, i], rcond=None)
        print(f'  {nm} ~ {coef[0]:+.2f} {coef[1]:+.3f}*(z-12) + {coef[2]:+.2f}*y/100 + {coef[3]:+.2f}*x/100')
