"""Example jump: one run's neuron (label) around volume T. Top: the step-4 trace (final, blended), this run's rounded
and fractional placement sums (frac_test npz), and the continuous mask shift (y, x) with its rounding. Bottom: raw
crops (max over the mask's planes) at 3 volumes before and 3 after T with the rounded mask outline (red) and the
continuous mask centre (cyan +).
    python -I fig_example.py PROJECT RUN LABEL T OUT_PNG"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent))
from frac_test import video_of, zarr_reader_folder_or_zipstore

P = Path(sys.argv[1]); k = int(sys.argv[2]); lab = int(sys.argv[3]); T = int(sys.argv[4]); out = sys.argv[5]
R = P / '1-segmentation/reference_segmentation'; sd = R / f'segment_{k:02d}'
ms = np.load(sd / 'mask_shifts.npz'); t0 = int(np.load(sd / 'motion.npz')['start'])
m = list(ms['labels']).index(lab); sh = ms['shifts'][:, m]; szz = ms['shifts_z'][:, m]
s = np.load(R / 'segments.npz'); g = int(s[f'global_of_{k:02d}'][lab])
fz = np.load(Path(__file__).parent / 'frac' / f'{P.name}_run{k:02d}.npz'); j = list(fz['labels']).index(lab)
d = pd.read_hdf(P / '4-traces/red_traces.h5'); name = [c for c in d.columns.get_level_values(0).unique() if c.endswith(f'_{g:03d}')][0]
fin = d[name]['intensity_image'].where(d[name]['area'] > 0)
shared = np.load(sd / 'masks_ref_shared.npy'); mk = shared == lab
zs = np.unique(np.nonzero(mk)[0]); cy, cx = np.argwhere(mk)[:, 1:].mean(0)
video = zarr_reader_folder_or_zipstore(video_of(P))
fig = plt.figure(figsize=(14, 8))
ax = fig.add_axes([0.06, 0.62, 0.6, 0.33]); ax2 = fig.add_axes([0.72, 0.62, 0.26, 0.33])
lo, hi = max(t0, T - 40), min(t0 + len(sh), T + 40); tt = np.arange(lo, hi)
nrm = lambda x: x / np.nanmedian(x)
ax.plot(tt, nrm(fin.loc[tt].values), 'k', lw=1.5, label='step-4 trace (final, blended)')
ax.plot(tt, nrm(fz['round'][tt - t0, j]), 'r', lw=1, label='this run, rounded placement (recomputed)')
ax.plot(tt, nrm(fz['frac'][tt - t0, j]), 'c', lw=1, label='this run, fractional placement')
ax.axvline(T + .5, color='gray', ls=':'); ax.set_xlabel('volume'); ax.set_ylabel('F / median'); ax.legend(fontsize=7)
ax.set_title(f'{P.name[:45]} run {k} label {lab} = {name}, z planes {zs.min()}-{zs.max()}', fontsize=9)
ax2.plot(tt, sh[tt - t0, 0], 'b', label='dy'); ax2.plot(tt, np.round(sh[tt - t0, 0]), 'b--', lw=.8)
ax2.plot(tt, sh[tt - t0, 1], 'g', label='dx'); ax2.plot(tt, np.round(sh[tt - t0, 1]), 'g--', lw=.8)
ax2.axvline(T + .5, color='gray', ls=':'); ax2.legend(fontsize=7); ax2.set_title('mask shift (px); dashed = rounded', fontsize=9)
vols = [T - 2, T - 1, T, T + 1, T + 2, T + 3]; r = 14
for i, t in enumerate(vols):
    v = np.asarray(video[t]).astype(np.float32)[zs].max(0)
    dy, dx = sh[t - t0]; iy, ix = int(round(dy)), int(round(dx))
    y0, x0 = int(round(cy + dy)) - r, int(round(cx + dx)) - r
    crop = v[max(y0, 0):y0 + 2 * r + 1, max(x0, 0):x0 + 2 * r + 1]
    mm = ndimage.shift(mk.any(0).astype(float), (iy, ix), order=0)[max(y0, 0):y0 + 2 * r + 1, max(x0, 0):x0 + 2 * r + 1]
    a = fig.add_axes([0.02 + i * 0.163, 0.05, 0.155, 0.45])
    a.imshow(crop, cmap='gray', vmin=np.percentile(crop, 5), vmax=np.percentile(crop, 99.7))
    a.contour(mm, [.5], colors='r', linewidths=1)
    a.plot(cx + dx - max(x0, 0), cy + dy - max(y0, 0), 'c+', ms=10)
    a.set_title(f'vol {t}  shift ({dy:.2f}, {dx:.2f})\nrounded ({iy}, {ix})  F/med {fz["round"][t - t0, j] / np.nanmedian(fz["round"][tt - t0, j]):.3f}', fontsize=8)
    a.axis('off')
fig.savefig(out, dpi=110); print(out)
