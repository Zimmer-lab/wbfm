"""Neighbour crosstalk of the step-4 variants, on the same pairs for all (neurons present >= 50% in the old traces,
positions = their median in the old traces): median correlation of the high-passed traces (compare_methods.highpass,
as compare_variants) for near (8-12 px) and far (15-30 px) pairs <= 1 plane apart; also after removing the common mode
(per volume, the median over neurons of the high-passed F / median F), which a global brightness fluctuation adds to
every pair. near - far is the neighbour-specific part.
    python -I step4_xtalk.py PROJECT -> appends step4_xtalk.csv"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial.distance import cdist
warnings.simplefilter('ignore')
J = Path(__file__).resolve().parent
sys.path.insert(0, str(J.parent))
from compare_methods import highpass
P = Path(sys.argv[1])
d0 = pd.read_hdf(P / '4-traces/red_traces.h5'); A0 = d0.xs('area', axis=1, level=1)
F0 = d0.xs('intensity_image', axis=1, level=1).where(A0 > 0)
keep = F0.columns[F0.notna().mean() >= .5]
pos = pd.DataFrame({c: d0.xs(c, axis=1, level=1).where(A0 > 0)[keep].median() for c in ('z', 'x', 'y')})
dxy = cdist(pos[['x', 'y']].values, pos[['x', 'y']].values); dz = np.abs(pos.z.values[:, None] - pos.z.values[None])
iu = np.triu_indices(len(keep), 1)
sel = {nm: (dxy[iu] >= lo) & (dxy[iu] < hi) & (dz[iu] <= 1) for nm, lo, hi in (('near', 8, 12), ('far', 15, 30))}
rows = []
for v in ['old', 'recomputed', 'sub_pervol', 'rnd_fixed', 'sub_fixed', 'blur_fixed']:
    f = P / '4-traces/red_traces.h5' if v == 'old' else J / 'step4_variants' / P.name / v / 'red_traces.h5'
    if not f.exists():
        continue
    d = pd.read_hdf(f); A = d.xs('area', axis=1, level=1)
    F = d.xs('intensity_image', axis=1, level=1).astype(float).where(A > 0)[keep]
    H = highpass(F); Hn = H / F.median()
    Hc = Hn.sub(Hn.median(1), axis=0)
    r = dict(rec=P.name[11:45], variant=v)
    for lab, X in (('', H), ('_cm', Hc)):
        C = X.corr(min_periods=100).values[iu]
        for nm, s in sel.items():
            c = C[s]; c = c[np.isfinite(c)]
            r[f'x{nm}{lab}'] = round(float(np.median(c)), 4)
        r[f'near_minus_far{lab}'] = round(r[f'xnear{lab}'] - r[f'xfar{lab}'], 4)
    r['n_near'], r['n_far'] = int(sel['near'].sum()), int(sel['far'].sum())
    rows.append(r); print(r, flush=True)
f = J / 'step4_xtalk.csv'
pd.DataFrame(rows).to_csv(f, mode='a', header=not f.exists(), index=False)
