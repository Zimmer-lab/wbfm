"""Voxel-count steps (CMOS): a neuron's step-4 sum F, voxel count A and mean F/A around T, plus the volume's 10th
percentile (offset) x A; and the label-video crop (reindexed_masks) at T-1 and T+1 with the neuron's mask.
    python -I fig_area.py PROJECT NEURON T OUT_PNG"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from frac_test import video_of, zarr_reader_folder_or_zipstore
P = Path(sys.argv[1]); n = sys.argv[2]; T = int(sys.argv[3]); out = sys.argv[4]
d = pd.read_hdf(P / '4-traces/red_traces.h5')[n]; A = d['area'].where(d['area'] > 0); F = d['intensity_image'].where(A > 0)
vs = np.load(Path(__file__).parent / 'video_stats' / f'{P.name}.npz') if (Path(__file__).parent / 'video_stats' / f'{P.name}.npz').exists() else None
tt = np.arange(max(0, T - 40), min(len(d), T + 40))
fig, ax = plt.subplots(1, 3, figsize=(15, 4), gridspec_kw=dict(width_ratios=[2, 1, 1]))
nrm = lambda x: x / np.nanmedian(x)
ax[0].plot(tt, nrm(F.loc[tt]), 'k', label='F (sum, step-4)'); ax[0].plot(tt, nrm(A.loc[tt]), 'm', label='A (voxels)')
ax[0].plot(tt, nrm((F / A).loc[tt]), 'c', label='F / A')
if vs is not None:
    bg = vs['bg'][tt]; ax[0].plot(tt, nrm(F.loc[tt].values - bg * A.loc[tt].values), 'orange', lw=.8, label='F - offset*A')
    ax[0].set_title(f'{P.name[:45]} {n}; offset share of F {np.nanmedian(bg * A.loc[tt].values / F.loc[tt].values):.2f}', fontsize=9)
ax[0].axvline(T + .5, color='gray', ls=':'); ax[0].legend(fontsize=7); ax[0].set_xlabel('volume')
m = zarr_reader_folder_or_zipstore(str(P / '4-traces/reindexed_masks.zarr.zip')); video = zarr_reader_folder_or_zipstore(video_of(P))
lab = int(d['label'].dropna().iloc[0]) if 'label' in d else None
for a, t in zip(ax[1:], (T, T + 1)):
    lv = np.asarray(m[t]); sel = lv == lab
    if not sel.any():
        a.set_title(f'vol {t}: mask absent'); continue
    z, y, x = np.nonzero(sel); zc = int(np.median(z)); cy, cx = int(y.mean()), int(x.mean()); r = 18
    img = np.asarray(video[t])[zc, cy - r:cy + r, cx - r:cx + r].astype(float)
    a.imshow(img, cmap='gray'); a.contour(sel[zc, cy - r:cy + r, cx - r:cx + r], [.5], colors='r')
    other = (lv[zc, cy - r:cy + r, cx - r:cx + r] > 0) & ~sel[zc, cy - r:cy + r, cx - r:cx + r]
    a.contour(other, [.5], colors='y', linewidths=.6)
    a.set_title(f'vol {t} plane {zc}: voxels {int(sel.sum())} (red; yellow: other masks)', fontsize=8); a.axis('off')
fig.tight_layout(); fig.savefig(out, dpi=110); print(out)
