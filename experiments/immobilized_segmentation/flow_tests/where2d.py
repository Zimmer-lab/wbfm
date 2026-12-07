"""Where does the chained 2D flow lose accuracy? 2D residual at the MIP peaks of window 0 per window."""
import sys, numpy as np
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow')
import wbfm.utils.segmentation.util.utils_reference_segmentation as R
import wbfm.utils.segmentation.util.utils_reference_segmentation_flow as F
from skimage.feature import peak_local_max
from skimage.registration import phase_cross_correlation
mips = np.load(sys.argv[1]).astype(np.float32)
flows, starts, steps = F.chained_window_flows(mips, 5, return_steps=True)
np.save(sys.argv[2], flows.astype(np.float16))
wm, _ = F.window_means(mips, 5)
dref = R.dog2d(wm[0]); noise = 1.4826 * np.median(np.abs(dref - np.median(dref)))
pk = peak_local_max(dref, min_distance=5, threshold_abs=8 * noise, exclude_border=20)
def acc(k):
    wd = R.dog2d(F.warp2d(wm[k], flows[k])); res = []
    for y, x in pk:
        a, b = dref[y - 12:y + 12, x - 12:x + 12], wd[y - 12:y + 12, x - 12:x + 12]
        if a.std() == 0 or b.std() == 0: continue
        s = phase_cross_correlation(a, b, upsample_factor=4, normalization=None, return_error=False); res.append(np.hypot(*s))
    return np.median(res), np.mean(np.array(res) <= 2)
for k in list(range(0, len(starts), 10)):
    m, f = acc(k); st = np.abs(steps[k]).max(0)
    print(k, starts[k], f'{m:.1f} ({f:.2f})  step max {st.max():.1f} p99 {np.percentile(st, 99):.1f}', flush=True)
