"""Crosstalk of two saved versions (versions/A, versions/B) of one project on the SAME neuron pairs: neurons present
>= 50% in both, matched by name (global label; checked by position), pairs chosen on A's positions.
    python -I xtalk_versions.py PROJECT A B"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from compare_methods import highpass
from scipy.spatial.distance import cdist

def load(f):
    d = pd.read_hdf(f)
    A = d.xs('area', axis=1, level=1)
    F = d.xs('intensity_image', axis=1, level=1).astype(float).where(A > 0)
    pos = pd.DataFrame({c: d.xs(c, axis=1, level=1).where(A > 0).median() for c in ('z', 'x', 'y')})
    return F, pos

P, a, b = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
Fa, pa = load(P / 'versions' / a / 'red_traces.h5'); Fb, pb = load(P / 'versions' / b / 'red_traces.h5')
common = Fa.columns.intersection(Fb.columns)
keep = [c for c in common if Fa[c].notna().mean() >= .5 and Fb[c].notna().mean() >= .5]
dpos = np.hypot(pa.loc[keep, 'x'] - pb.loc[keep, 'x'], pa.loc[keep, 'y'] - pb.loc[keep, 'y'])
keep = [c for c, d in zip(keep, dpos) if d < 2]
print(P.name[:40], a, b, 'neurons', len(keep), 'of', len(Fa.columns), len(Fb.columns))
p = pa.loc[keep]
dxy = cdist(p[['x', 'y']].values, p[['x', 'y']].values); dz = np.abs(p.z.values[:, None] - p.z.values[None, :])
iu = np.triu_indices(len(p), 1)
Ca = highpass(Fa[keep]).corr(min_periods=100).values; Cb = highpass(Fb[keep]).corr(min_periods=100).values
for lo, hi in ((4, 8), (8, 12), (15, 30)):
    sel = (dxy[iu] >= lo) & (dxy[iu] < hi) & (dz[iu] <= 1)
    x, y = Ca[iu[0][sel], iu[1][sel]], Cb[iu[0][sel], iu[1][sel]]
    ok = np.isfinite(x) & np.isfinite(y)
    dd = y[ok] - x[ok]
    print(f'  {lo}-{hi} px: n {ok.sum()}, median {a} {np.median(x[ok]):.3f} {b} {np.median(y[ok]):.3f}, '
          f'median diff {np.median(dd):+.3f}, frac diff>0.1 {(dd > .1).mean():.3f}, <-0.1 {(dd < -.1).mean():.3f}')
