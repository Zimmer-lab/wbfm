"""Big steps and crosstalk of two saved versions on the SAME neurons (present >= 50% in both, same name, < 2 px apart).
    python -I paired_versions.py OUT_CSV PROJECT:A:B ..."""
import sys, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
warnings.simplefilter('ignore')
from compare_methods import highpass, big_steps
from scipy.spatial.distance import cdist

def load(f):
    d = pd.read_hdf(f)
    A = d.xs('area', axis=1, level=1)
    F = d.xs('intensity_image', axis=1, level=1).astype(float).where(A > 0)
    pos = pd.DataFrame({c: d.xs(c, axis=1, level=1).where(A > 0).median() for c in ('z', 'x', 'y')})
    return F, pos

rows = []
for arg in sys.argv[2:]:
    P, a, b = arg.split(':'); P = Path(P)
    Fa, pa = load(P / 'versions' / a / 'red_traces.h5'); Fb, pb = load(P / 'versions' / b / 'red_traces.h5')
    keep = [c for c in Fa.columns.intersection(Fb.columns) if Fa[c].notna().mean() >= .5 and Fb[c].notna().mean() >= .5]
    d = np.hypot(pa.loc[keep, 'x'] - pb.loc[keep, 'x'], pa.loc[keep, 'y'] - pb.loc[keep, 'y'])
    keep = [c for c, x in zip(keep, d) if x < 2]
    r = dict(rec=P.name[11:45], a=a, b=b, n=len(keep), steps_a=round(big_steps(Fa[keep]), 3), steps_b=round(big_steps(Fb[keep]), 3))
    p = pa.loc[keep]
    dxy = cdist(p[['x', 'y']].values, p[['x', 'y']].values); dz = np.abs(p.z.values[:, None] - p.z.values[None, :])
    iu = np.triu_indices(len(p), 1)
    Ca = highpass(Fa[keep]).corr(min_periods=100).values; Cb = highpass(Fb[keep]).corr(min_periods=100).values
    for lo, hi, nm in ((8, 12, 'near'), (15, 30, 'far')):
        sel = (dxy[iu] >= lo) & (dxy[iu] < hi) & (dz[iu] <= 1)
        x, y = Ca[iu[0][sel], iu[1][sel]], Cb[iu[0][sel], iu[1][sel]]; ok = np.isfinite(x) & np.isfinite(y)
        r.update({f'n_{nm}': int(ok.sum()), f'x{nm}_a': round(float(np.median(x[ok])), 3) if ok.any() else np.nan,
                  f'x{nm}_diff': round(float(np.median(y[ok] - x[ok])), 3) if ok.any() else np.nan})
    rows.append(r); print(r, flush=True)
pd.DataFrame(rows).to_csv(sys.argv[1], mode='a', header=not os.path.exists(sys.argv[1]), index=False)
