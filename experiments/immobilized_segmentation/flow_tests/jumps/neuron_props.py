"""Which masks step? Per mask of a run (frac_test npz): events per 1000 volumes in the round / frac sums, and from the
run's reference (ref_mean.npy) and masks: the 1-px sensitivity (mean over the 4 in-plane 1-px moves of |sum moved /
sum - 1| of the shared shape on ref_mean, offset-subtracted ref), the offset of the mask centre from the neuron
(intensity-weighted centroid of ref_mean - offset inside the mask dilated by 2 px, xy px), shared vs own shape
(voxels ratio, IoU, centroid distance), nearest other mask (px), contrast (mask mean / 2-4 px ring mean).
Spearman correlations with the event rates; share of events in the top 10% of masks.
    python -I neuron_props.py PROJECT RUN"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage
warnings.simplefilter('ignore')
J = Path(__file__).parent; P = Path(sys.argv[1]); k = int(sys.argv[2])
sd = P / f'1-segmentation/reference_segmentation/segment_{k:02d}'
fz = np.load(J / 'frac' / f'{P.name}_run{k:02d}.npz'); labs = [int(l) for l in fz['labels']]
ref = np.load(sd / 'ref_mean.npy').astype(np.float32); shared = np.load(sd / 'masks_ref_shared.npy'); own = np.load(sd / 'masks_ref.npy')
off = np.percentile(ref[:, ::4, ::4], 10); refb = np.clip(ref - off, 0, None)
def evrate(X):
    X = pd.DataFrame(X); pre = X.rolling(5, min_periods=4).median(); post = X[::-1].rolling(5, min_periods=4).median()[::-1].shift(-1)
    d = np.log(post / pre).values; a = np.nan_to_num(np.abs(d)); lm = a == pd.DataFrame(a).rolling(11, center=True, min_periods=1).max().values
    return 1000 * ((a > .05) & lm).sum(0) / np.isfinite(d).sum(0)
er, ef = evrate(fz['round']), evrate(fz['frac'])
fp = np.zeros((3, 3, 3), bool); fp[1] = True
objs = ndimage.find_objects(shared); objo = ndimage.find_objects(own)
cents = {l: np.argwhere(shared == l).mean(0) for l in labs}
C = np.array([cents[l] for l in labs])
rows = []
for j, l in enumerate(labs):
    m = shared == l; c = np.argwhere(m)
    tot = ref[m].sum()
    sens = []
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        yy, xx = np.clip(c[:, 1] + dy, 0, ref.shape[1] - 1), np.clip(c[:, 2] + dx, 0, ref.shape[2] - 1)
        sens.append(abs(ref[c[:, 0], yy, xx].sum() / tot - 1))
    big = ndimage.binary_dilation(m, fp, iterations=2)
    w = refb[big]; bc = np.argwhere(big)
    wc = (bc * w[:, None]).sum(0) / w.sum()
    ring = ndimage.binary_dilation(m, fp, iterations=4) & ~ndimage.binary_dilation(m, fp, iterations=1) & (shared == 0)
    mo = own == l
    inter = (m & mo).sum(); uni = (m | mo).sum()
    d = np.hypot(*(C[:, 1:] - c.mean(0)[1:]).T); dz = np.abs(C[:, 0] - c.mean(0)[0]); d[j] = np.inf; d[dz > 2] = np.inf
    rows.append(dict(label=l, ev_round=er[j], ev_frac=ef[j], sens1px=np.mean(sens), off_xy=np.hypot(*(wc - c.mean(0))[1:]),
                     off_z=abs(wc[0] - c.mean(0)[0]), vox=m.sum(), vox_ratio_own=mo.sum() / m.sum(), iou_own=inter / uni,
                     cdist_own=np.linalg.norm(np.argwhere(mo).mean(0) - c.mean(0)) if mo.any() else np.nan,
                     nn=d.min(), contrast=ref[m].mean() / ref[ring].mean() if ring.any() else np.nan, bright=refb[m].mean()))
R = pd.DataFrame(rows); R.to_csv(J / 'frac' / f'{P.name}_run{k:02d}_props.csv', index=False)
print(P.name[11:40], 'run', k, 'masks', len(R))
print('  spearman with ev_round / ev_frac:')
for c in ['sens1px', 'off_xy', 'off_z', 'vox', 'vox_ratio_own', 'iou_own', 'cdist_own', 'nn', 'contrast', 'bright']:
    print(f'   {c:14s} {R[c].corr(R.ev_round, method="spearman"):+.2f} {R[c].corr(R.ev_frac, method="spearman"):+.2f}   median {R[c].median():.3f}')
for v in ('ev_round', 'ev_frac'):
    s = R[v].sort_values(ascending=False); print(f'  {v}: share of events in the top 10% of masks {s.head(max(1, len(s) // 10)).sum() / s.sum():.2f}')
