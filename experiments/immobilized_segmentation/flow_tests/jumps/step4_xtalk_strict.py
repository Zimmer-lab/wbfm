"""cnmf_pool-style neighbour excess (no_common(hp(F)), near 8-12 minus far 15-30, <=1 plane) on step-4 variants;
plus covariance of the de-commoned residual (raw units) divided by the OLD residual variances."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial.distance import cdist
warnings.simplefilter('ignore')
J = Path('/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests/jumps')
FT = J.parent
P = Path(sys.argv[1])
def hp(X):
    Df = pd.DataFrame(X); return (Df - Df.rolling(31, center=True, min_periods=5).median()).values
def no_common(H, unscale=False):
    s = np.maximum(np.nanstd(H, 0), 1e-9)
    Hn = H / s
    g = np.nanmean(Hn, 1); g = g - np.nanmean(g)
    fin = np.isfinite(Hn)
    beta = np.nansum(Hn * g[:, None], 0) / np.maximum(np.sum(np.where(fin, (g * g)[:, None], 0), 0), 1e-12)
    R = Hn - g[:, None] * beta[None]
    return R * s if unscale else R
def load(f):
    d = pd.read_hdf(f); A = d.xs('area', axis=1, level=1)
    return d.xs('intensity_image', axis=1, level=1).astype(float).where(A > 0), d, A
F0, d0, A0 = load(P / '4-traces/red_traces.h5')
keep = F0.columns[F0.notna().mean() >= .5]
pos = pd.DataFrame({c: d0.xs(c, axis=1, level=1).where(A0 > 0)[keep].median() for c in ('z', 'x', 'y')})
dxy = cdist(pos[['x', 'y']].values, pos[['x', 'y']].values); dz = np.abs(pos.z.values[:, None] - pos.z.values[None])
iu = np.triu_indices(len(keep), 1)
sel = {nm: (dxy[iu] >= lo) & (dxy[iu] < hi) & (dz[iu] <= 1) for nm, lo, hi in (('near', 8, 12), ('far', 15, 30))}
def rel(F): return F[keep] / F[keep].median()
R0 = no_common(hp(rel(F0)), unscale=True); v0 = np.nanvar(R0, 0)
for v in ['old', 'rnd_fixed', 'blur_fixed', 'sub_pervol', 'sub_fixed']:
    f = P / '4-traces/red_traces.h5' if v == 'old' else J / 'step4_variants' / P.name / v / 'red_traces.h5'
    if not f.exists(): continue
    F, _, _ = load(f)
    H = hp(rel(F))
    C = pd.DataFrame(no_common(H)).corr(min_periods=100).values[iu]
    R = no_common(H, unscale=True)
    K = pd.DataFrame(R).cov(min_periods=100).values / np.sqrt(v0[:, None] * v0[None]); K = K[iu]
    o = {nm: (np.nanmedian(C[s]), np.nanmedian(K[s])) for nm, s in sel.items()}
    print(f'{P.name[11:42]:32s} {v:10s} corr near {o["near"][0]:.4f} far {o["far"][0]:.4f} excess {o["near"][0]-o["far"][0]:+.4f} | '
          f'cov/oldvar near {o["near"][1]:.4f} far {o["far"][1]:.4f} excess {o["near"][1]-o["far"][1]:+.4f} | resid var/old {np.nanmedian(np.nanvar(R,0)/v0):.3f}', flush=True)
