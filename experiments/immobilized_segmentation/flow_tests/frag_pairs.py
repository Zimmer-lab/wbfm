"""Complementary fragments: flow ids present 10-90% with another such id nearby (median xy <= R px, |dz| <= 1) whose
presence overlaps < 20% of the shorter. Per pair: the median xy distance, and whether the union reaches >= 90%.
    python -I frag_pairs.py PROJECT ...  (env R, default 3)"""
import sys, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
R = float(os.environ.get('R', 3))
for P in sys.argv[1:]:
    d = pd.read_hdf(Path(P) / '4-traces' / 'red_traces.h5')
    A = d.xs('area', axis=1, level=1) > 0
    pres = A.mean()
    pos = pd.DataFrame({c: d.xs(c, axis=1, level=1).where(A).median() for c in ('z', 'x', 'y')})
    cand = pres.index[(pres >= .1) & (pres < .9)]
    rows = []
    for i, a in enumerate(cand):
        for b in cand[i + 1:]:
            dz = abs(pos.z[a] - pos.z[b]); dxy = np.hypot(pos.x[a] - pos.x[b], pos.y[a] - pos.y[b])
            if dz > 1 or dxy > R:
                continue
            ov = (A[a] & A[b]).sum()
            if ov < 0.2 * min(A[a].sum(), A[b].sum()):
                rows.append((a, b, dxy, (A[a] | A[b]).mean()))
    r = pd.DataFrame(rows, columns=['a', 'b', 'dxy', 'union'])
    n_new90 = len({x for x in r[r.union >= .9].a}) if len(r) else 0
    print(f'{Path(P).name[11:50]:40s} 50-90% ids {((pres >= .5) & (pres < .9)).sum():3d} | complementary pairs within {R:.0f} px: '
          f'{len(r)}, union >= 90%: {(r.union >= .9).sum() if len(r) else 0}, dxy median {r.dxy.median() if len(r) else np.nan:.1f}', flush=True)
