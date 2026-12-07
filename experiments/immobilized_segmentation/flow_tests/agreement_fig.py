"""Matched neurons of two runs with the lowest / median agreement of their high-passed traces: traces side by side.
    python -I agreement_fig.py PROJECT_A PROJECT_B OUT_PNG [LABEL_A LABEL_B]"""
import sys
sys.path.insert(0, '/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from compare_methods import load
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
pa_, pb_, out = sys.argv[1:4]
la, lb = (sys.argv[4], sys.argv[5]) if len(sys.argv) > 5 else ('A', 'B')
(Fa, pa), (Fb, pb) = load(pa_), load(pb_)
ka = Fa.columns[Fa.notna().mean() > .5]; kb = Fb.columns[Fb.notna().mean() > .5]
D = cdist(pa.loc[ka, ['x', 'y']].values, pb.loc[kb, ['x', 'y']].values)
D[np.abs(pa.loc[ka].z.values[:, None] - pb.loc[kb].z.values[None]) > 1] = 1e6
r, c = linear_sum_assignment(D); ok = D[r, c] < 4
hp = lambda x: (x - x.rolling(101, center=True, min_periods=5).median()).rolling(5, center=True, min_periods=1).mean()
rows = []
for i, j in zip(r[ok], c[ok]):
    x, y = hp(Fa[ka[i]]), hp(Fb[kb[j]])
    m = x.notna() & y.notna()
    rows.append((np.corrcoef(x[m], y[m])[0, 1], ka[i], kb[j]))
rows.sort()
pick = rows[:6] + rows[len(rows) // 2 - 1:len(rows) // 2 + 1]
fig, axes = plt.subplots(len(pick), 1, figsize=(14, 2 * len(pick)), sharex=True)
for ax, (cc, a, b) in zip(axes, pick):
    ax.plot(Fa[a] / Fa[a].median(), lw=.6, label=f'{la} {a}')
    ax.plot(Fb[b] / Fb[b].median(), lw=.6, label=f'{lb} {b}')
    ax.set_title(f'corr {cc:.2f}  pos {la} z{pa.loc[a].z:.0f} x{pa.loc[a].x:.0f} y{pa.loc[a].y:.0f}', fontsize=8)
    ax.legend(fontsize=7, loc='upper right')
plt.tight_layout(); plt.savefig(out, dpi=90)
print('corrs: min', round(rows[0][0], 2), 'median', round(rows[len(rows) // 2][0], 2))
