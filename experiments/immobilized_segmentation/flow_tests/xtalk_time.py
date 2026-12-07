"""Near-pair (8-12 px, <= 1 plane) crosstalk of matched neurons per time range (150 volumes), baseline vs variant.
    python -I xtalk_time.py BASE VARIANT"""
import sys, warnings
from pathlib import Path
import numpy as np
warnings.simplefilter('ignore')
sys.path.insert(0, str(Path(__file__).parent))
from compare_methods import highpass
from scipy.spatial.distance import cdist
import importlib.util
src = open(Path(__file__).parent / 'compare_variants.py').read().split("out = sys.argv[1]")[0]
ns = {"__file__": str(Path(__file__).parent / "compare_variants.py")}; exec(src, ns)
Fb, pb = ns['load'](ns['files'](sys.argv[1])[0]); Fv, pv = ns['load'](ns['files'](sys.argv[2])[0])
kb = list(Fb.columns[Fb.notna().mean() >= .5]); kv = list(Fv.columns[Fv.notna().mean() >= .5])
d = cdist(pv.loc[kv, ['x', 'y']].values, pb.loc[kb, ['x', 'y']].values)
d[np.abs(pv.loc[kv, 'z'].values[:, None] - pb.loc[kb, 'z'].values[None]) > 1] = np.inf
j = d.argmin(1); ok = d[np.arange(len(kv)), j] < 2
a = [kb[jj] for jj, o in zip(j, ok) if o]; b = [k for k, o in zip(kv, ok) if o]
p = pb.loc[a]; dxy = cdist(p[['x', 'y']].values, p[['x', 'y']].values); dz = np.abs(p.z.values[:, None] - p.z.values[None])
iu = np.triu_indices(len(p), 1); sel = (dxy[iu] >= 8) & (dxy[iu] < 12) & (dz[iu] <= 1)
I, J = iu[0][sel], iu[1][sel]
Hb, Hv = highpass(Fb[a]), highpass(Fv[b])
T = len(Fb)
print('pairs', len(I))
for t0 in range(0, T, 150):
    cb = Hb.iloc[t0:t0 + 150].corr(min_periods=50).values; cv = Hv.iloc[t0:t0 + 150].corr(min_periods=50).values
    x, y = cb[I, J], cv[I, J]; o = np.isfinite(x) & np.isfinite(y)
    nb = Fb[a].iloc[t0:t0 + 150].isna().mean().mean(); nv = Fv[b].iloc[t0:t0 + 150].isna().mean().mean()
    print(f'{t0:4d}-{t0 + 150:4d}: base {np.median(x[o]):.3f}  variant {np.median(y[o]):.3f}  (n {o.sum()}; NaN frac base {nb:.2f} variant {nv:.2f})')
