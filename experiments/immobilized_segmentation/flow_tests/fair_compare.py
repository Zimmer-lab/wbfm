"""Fairer comparison of two runs: large-step rate and crosstalk on the neurons both runs have (matched 1:1 by median
position, < 4 px xy, <= 1 plane, each valid >= 50%), and neighbour-correlation by distance with more pairs.
    python -I fair_compare.py LABEL_A=PROJECT_A LABEL_B=PROJECT_B"""
import sys
sys.path.insert(0, '/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests')
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from compare_methods import load, highpass, big_steps

(la, pa_), (lb, pb_) = [a.split('=', 1) for a in sys.argv[1:3]]
(Fa, pa), (Fb, pb) = load(pa_), load(pb_)
ka = Fa.columns[Fa.notna().mean() >= .5]; kb = Fb.columns[Fb.notna().mean() >= .5]
D = cdist(pa.loc[ka, ['x', 'y']].values, pb.loc[kb, ['x', 'y']].values)
D[np.abs(pa.loc[ka].z.values[:, None] - pb.loc[kb].z.values[None]) > 1] = 1e6
r, c = linear_sum_assignment(D); ok = D[r, c] < 4
ma, mb = list(ka[r[ok]]), list(kb[c[ok]])
print(f"matched {len(ma)} of {len(ka)} / {len(kb)}")
for lab, F, pos, keep, m in ((la, Fa, pa, ka, ma), (lb, Fb, pb, kb, mb)):
    # both runs present in the same volumes, so the step rate is measured on the same stretches
    both = Fa[ma].notna().values & Fb[mb].notna().values
    G = F[m].where(both)
    H = highpass(F[keep]); C = H.corr(min_periods=100).values
    P = pos.loc[keep]
    dxy = cdist(P[['x', 'y']].values, P[['x', 'y']].values); dz = np.abs(P.z.values[:, None] - P.z.values[None])
    iu = np.triu_indices(len(P), 1)
    out = []
    for lo, hi in ((0, 8), (8, 12), (12, 16), (20, 30)):
        sel = (dxy[iu] >= lo) & (dxy[iu] < hi) & (dz[iu] <= 1)
        v = C[iu][sel]; v = v[np.isfinite(v)]
        out.append(f"{lo}-{hi}px r {np.median(v):.3f} (n {len(v)})")
    print(f"{lab:10s} matched big_steps {big_steps(G):.2f}; all-valid big_steps {big_steps(F[keep]):.2f}; " + '; '.join(out))
