"""Is the higher near-pair correlation of the sub-pixel traces added shared signal (mixing) or unmasking (less
independent noise)? For the near (8-12 px) and far (15-30 px) pairs of step4_xtalk.py: median over pairs of the
covariance of the high-passed relative traces (H / median F) of each variant, divided by the OLD variances
(sqrt(var_old_i var_old_j)): if this stays while the correlation rises, the shared part is unchanged and only the
independent part (rounding noise) shrank. Also the median per-neuron variance ratio new / old.
    python -I step4_xtalk_cov.py PROJECT"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial.distance import cdist
warnings.simplefilter('ignore')
J = Path(__file__).resolve().parent
sys.path.insert(0, str(J.parent))
from compare_methods import highpass
P = Path(sys.argv[1])
def rel(f, keep=None):
    d = pd.read_hdf(f); A = d.xs('area', axis=1, level=1); F = d.xs('intensity_image', axis=1, level=1).astype(float).where(A > 0)
    return F, d, A
F0, d0, A0 = rel(P / '4-traces/red_traces.h5')
keep = F0.columns[F0.notna().mean() >= .5]
pos = pd.DataFrame({c: d0.xs(c, axis=1, level=1).where(A0 > 0)[keep].median() for c in ('z', 'x', 'y')})
dxy = cdist(pos[['x', 'y']].values, pos[['x', 'y']].values); dz = np.abs(pos.z.values[:, None] - pos.z.values[None])
iu = np.triu_indices(len(keep), 1)
sel = {nm: (dxy[iu] >= lo) & (dxy[iu] < hi) & (dz[iu] <= 1) for nm, lo, hi in (('near', 8, 12), ('far', 15, 30))}
H0 = (highpass(F0[keep]) / F0[keep].median())
v0 = H0.var().values
for v in ['old', 'sub_fixed', 'rnd_fixed', 'blur_fixed', 'sub_pervol']:
    f = P / '4-traces/red_traces.h5' if v == 'old' else J / 'step4_variants' / P.name / v / 'red_traces.h5'
    F, _, _ = rel(f); H = highpass(F[keep]) / F[keep].median()
    C = H.cov(min_periods=100).values / np.sqrt(v0[:, None] * v0[None])
    out = {nm: round(float(np.nanmedian(C[iu][s])), 4) for nm, s in sel.items()}
    print(f'{P.name[11:40]} {v:10s} cov/old-var near {out["near"]:.4f} far {out["far"]:.4f}; variance new/old median {np.nanmedian(H.var().values / v0):.3f}')
