"""Upper bound of carry: neurons covering >= 90% of the volumes if every unlinked neuron were carried into all runs within
D hops of a run that has it (no gate, no crowding).  python -I carry_bound.py PROJECT ..."""
import sys
from pathlib import Path
import numpy as np
for P in sys.argv[1:]:
    R = Path(P) / '1-segmentation/reference_segmentation'; s = np.load(R / 'segments.npz'); K = len(s['bounds'])
    M = np.zeros((int(s['n_global']) + 1, K), bool)
    for k in range(K):
        lab = np.load(R / f'segment_{k:02d}' / 'mask_shifts.npz')['labels']; M[s[f'global_of_{k:02d}'][lab], k] = True
    L = np.diff(s['ranges'], axis=1).ravel() / s['ranges'][-1][1]
    out = [((M[1:] @ L) >= .9).sum()]
    for D in (1, 2, K):
        C = M.copy()
        for k in range(K):
            C[:, k] |= M[:, max(0, k - D):k + D + 1].any(1)
        out.append(((C[1:] @ L) >= .9).sum())
    print(f'{Path(P).name[11:50]:40s} runs {K} ids {M.shape[0]-1}: >=90% native {out[0]}, carry all within 1 hop {out[1]}, 2 hops {out[2]}, any {out[3]}')
