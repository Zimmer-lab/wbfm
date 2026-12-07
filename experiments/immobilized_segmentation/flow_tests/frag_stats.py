"""How fragmented are the global identities? Per project (versions/TAG/red_traces.h5): presence of each global
neuron, and fragment pairs that look like one neuron (an identity ending and another starting within 3 px, |dz| <= 1,
overlapping by < 20% of the shorter, both present >= 10%).
    python -I frag_stats.py TAG PROJECT ..."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
tag = sys.argv[1]
for P in sys.argv[2:]:
    d = pd.read_hdf(Path(P) / 'versions' / tag / 'red_traces.h5')
    A = d.xs('area', axis=1, level=1) > 0
    pres = A.mean()
    pos = pd.DataFrame({c: d.xs(c, axis=1, level=1).where(A).median() for c in ('z', 'x', 'y')})
    T = len(A)
    cand = pres.index[(pres >= .1) & (pres < .9)]
    first = {c: A.index.get_loc(A[c].idxmax()) for c in cand}
    last = {c: T - 1 - A[c][::-1].values.argmax() for c in cand}
    pairs = 0; joined = set()
    for i, a in enumerate(cand):
        for b in cand[i + 1:]:
            if abs(pos.z[a] - pos.z[b]) > 1 or np.hypot(pos.x[a] - pos.x[b], pos.y[a] - pos.y[b]) > 3:
                continue
            ov = (A[a] & A[b]).sum()
            if ov < 0.2 * min(A[a].sum(), A[b].sum()):
                pairs += 1; joined |= {a, b}
    print(f'{Path(P).name[11:45]:36s} T {T} ids {len(pres)}  >=90% {(pres>=.9).sum():3d}  50-90% {((pres>=.5)&(pres<.9)).sum():3d}  '
          f'10-50% {((pres>=.1)&(pres<.5)).sum():3d}  <10% {(pres<.1).sum():3d}  neuron-vols/220T {A.values.sum()/(220*T):.2f}  '
          f'fragment pairs {pairs} ({len(joined)} ids)', flush=True)
