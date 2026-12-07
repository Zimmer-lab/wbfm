"""Crops of disputed links: per row, the previous segment's reference around mask a (local max projection of +-2
planes around its centroid), and the next segment's reference around each candidate partner (IoU, SuperGlue, Barlow,
direct match). The same neuron looks the same (same neighbour constellation) in both references.
    python spot_check.py PROJECT_DIR TAG N_ROWS [seed]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from skimage.measure import regionprops
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
proj, tag, n_rows = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
rs = proj / '1-segmentation/reference_segmentation'
R = pd.read_csv(HERE / f'reid_{tag}.csv')
M = ['iou', 'superglue', 'bt_fused_ens', 'direct']
# disputed: at least two methods give a partner and they differ
def disputed(r):
    v = {r[m] for m in ('iou', 'superglue', 'bt_fused_ens') if r[m] >= 0}
    return len(v) >= 2
Dsp = R[R.apply(disputed, axis=1)]
print(f'{len(Dsp)} disputed A masks of {len(R)}; per boundary', Dsp.groupby('boundary').size().to_dict())
rows = Dsp.sample(min(n_rows, len(Dsp)), random_state=seed).sort_values(['boundary', 'label'])
cache = {}


def seg(k):
    if k not in cache:
        d = rs / f'segment_{k:02d}'
        masks = np.load(d / 'masks_ref.npy')
        cache[k] = (np.load(d / 'ref_mean.npy'), masks, {p.label: p for p in regionprops(masks)})
    return cache[k]


def crop(ref, masks, p, h=28):
    z, y, x = [int(round(c)) for c in p.centroid]
    sl = ref[max(z - 2, 0):z + 3].max(0)
    pad = np.pad(sl, h, mode='constant', constant_values=np.percentile(sl, 5))
    c = pad[y:y + 2 * h, x:x + 2 * h]
    mk = np.pad((masks[z] == p.label), h)[y:y + 2 * h, x:x + 2 * h]
    lo, hi = np.percentile(c, [5, 99.5])
    return np.clip((c - lo) / (hi - lo + 1e-6), 0, 1), mk


fig, axes = plt.subplots(len(rows), 1 + len(M), figsize=(2.1 * (1 + len(M)), 2.2 * len(rows)))
axes = np.atleast_2d(axes)
for ax_row, (_, r) in zip(axes, rows.iterrows()):
    k = int(r.boundary)
    refA, mA, pA = seg(k - 1)
    refB, mB, pB = seg(k)
    c, mk = crop(refA, mA, pA[int(r.label)])
    ax_row[0].imshow(c, cmap='gray')
    ax_row[0].contour(mk, [0.5], colors='lime', linewidths=0.8)
    ax_row[0].set_title(f'b{k} A {int(r.label)}\nchain err {r.chain_err:.0f}px', fontsize=7)
    for ax, m in zip(ax_row[1:], M):
        b = int(r[m])
        if b >= 0:
            c, mk = crop(refB, mB, pB[b])
            ax.imshow(c, cmap='gray')
            ax.contour(mk, [0.5], colors='orange', linewidths=0.8)
            same = [mm for mm in M if int(r[mm]) == b]
            ax.set_title(f'{m}: B {b}\n(= {",".join(same)})', fontsize=7)
        else:
            ax.set_title(f'{m}: none', fontsize=7)
    for ax in ax_row:
        ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
out = HERE / f'spot_{tag}.png'
plt.savefig(out, dpi=80)
print(out)
