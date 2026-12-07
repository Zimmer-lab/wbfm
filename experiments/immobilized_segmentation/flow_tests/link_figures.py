"""Figures for the link-failure analysis (data from link_analysis.py):
  link_<TAG>_overlay_b<k>.png : overlap-mean MIP at one boundary, zoomed on the head: masks of the previous segment
      at their propagated position (green linked, red unlinked), unlinked masks of the next segment (cyan x), arrows
      propagated -> direct (reference-to-reference) position for masks > 3 px off (yellow), colour of the arrow head
      = whether the IoU link agrees with the direct match
  link_<TAG>_causes.png : primary causes per run (bar chart)
    python link_figures.py TAG BOUNDARY [TAG2 ...]
"""
import sys, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
tag, kb = sys.argv[1], int(sys.argv[2])
F = pickle.load(open(HERE / f'link_{tag}_figdata.pkl', 'rb'))
fd = [f for f in F['fig_data'] if f['k'] == kb][0]
D, U = F['D'], F['U']
img = fd['mip_ov']
lo, hi = np.percentile(img, [50, 99.8])
P = np.array(list(fd['posA'].values()))
# zoom: the densest 260 x 260 px window (the head)
ys, xs = P[:, 1], P[:, 2]
best, c0 = -1, (0, 0)
for y0 in range(0, img.shape[0] - 260, 10):
    for x0 in range(0, img.shape[1] - 260, 10):
        n = np.sum((ys >= y0) & (ys < y0 + 260) & (xs >= x0) & (xs < x0 + 260))
        if n > best:
            best, c0 = n, (y0, x0)
fig, axes = plt.subplots(1, 2, figsize=(15, 7.8))
for ax, zoom in zip(axes, (False, True)):
    ax.imshow(np.clip((img - lo) / (hi - lo), 0, 1), cmap='gray')
    Dk = D[(D.boundary == kb) & (D.side == 'A')].set_index('label')
    for l, p in fd['posA'].items():
        linked = l in fd['links']
        q = fd['pdir'][l]
        off = np.isfinite(q[0]) and np.linalg.norm(q[1:] - p[1:]) > 3
        ax.plot(p[2], p[1], 'o', ms=5 if zoom else 3, mfc='none', mec='lime' if linked else 'red', mew=1.0)
        if off:
            agree = linked and fd['links'][l] == int(Dk.loc[l, 'nn_direct_label']) and Dk.loc[l, 'nn_direct_xy'] <= 3
            ax.annotate('', xy=(q[2], q[1]), xytext=(p[2], p[1]),
                        arrowprops=dict(arrowstyle='->', color='yellow' if not linked else
                                        ('deepskyblue' if agree else 'magenta'), lw=1.2))
    for l, p in fd['posB'].items():
        if l not in fd['links_b']:
            ax.plot(p[2], p[1], 'x', ms=6 if zoom else 4, color='cyan', mew=1.2)
    if zoom:
        ax.set_xlim(c0[1], c0[1] + 260)
        ax.set_ylim(c0[0] + 260, c0[0])
        ax.set_title('zoom on the head', fontsize=10)
    else:
        ax.set_xlim(xs.min() - 30, xs.max() + 30)
        ax.set_ylim(ys.max() + 30, ys.min() - 30)
        ax.set_title(f'{tag}, boundary {kb}: mean of the overlap volumes', fontsize=10)
    ax.axis('off')
fig.text(0.01, 0.01, 'o previous-segment mask at its propagated position: green linked, red unlinked;  x next-segment '
         'mask without link (cyan);  arrow: propagated -> direct match of the references, for masks > 3 px off '
         '(yellow: unlinked, magenta: IoU-linked to a different mask than the direct match, blue: IoU link agrees)',
         fontsize=8)
plt.tight_layout(rect=(0, 0.03, 1, 1))
plt.savefig(HERE / f'link_{tag}_overlay_b{kb}.png', dpi=90)

# causes bar chart over all runs given
tags = [tag] + sys.argv[3:]
causes = {}
for t in tags:
    u = pd.read_csv(HERE / f'link_{t}_unlinked.csv')
    causes[t] = u.cause.value_counts()
C = pd.DataFrame(causes).fillna(0).astype(int)
C = C.loc[C.sum(1).sort_values().index]
fig, ax = plt.subplots(figsize=(10, 4.5))
C.plot.barh(ax=ax, width=0.8)
ax.set_xlabel('unlinked masks (both sides, all boundaries)')
ax.legend(title='run', fontsize=8)
plt.tight_layout()
plt.savefig(HERE / f'link_causes.png', dpi=90)
print(C.to_string())
