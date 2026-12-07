"""Sanity: frac_test's 'round' sums of run 0 vs the step-4 trace where only run 0 covers the volumes (t < 150)."""
import sys, numpy as np, pandas as pd
from pathlib import Path
P = Path(sys.argv[1]); J = Path(__file__).parent
fz = np.load(J / 'frac' / f'{P.name}_run00.npz'); s = np.load(P / '1-segmentation/reference_segmentation/segments.npz')
lut = s['global_of_00']; d = pd.read_hdf(P / '4-traces/red_traces.h5')
names = {int(c.split('_')[-1]): c for c in d.columns.get_level_values(0).unique()}
r = []
for j, lab in enumerate(fz['labels']):
    n = names.get(int(lut[lab]))
    if n is None: continue
    a = d[n]['intensity_image'].where(d[n]['area'] > 0).values[:150]; b = fz['round'][:150, j]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() > 100: r.append((np.median(np.abs(a[ok] / b[ok] - 1)), np.mean(np.abs(a[ok] / b[ok] - 1) < 1e-6)))
r = np.array(r); print(P.name[11:40], 'masks', len(r), 'median |ratio-1|', np.median(r[:, 0]).round(5), 'share of masks identical in >90% of volumes', np.mean(r[:, 1] > .9).round(3))
