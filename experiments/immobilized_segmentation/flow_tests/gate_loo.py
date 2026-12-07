"""Leave-one-out of the carry landmark correction (1 hop), on the pipeline's landmarks: each linked neuron carried with
carry_hop, corrected by the median residual of its n nearest OTHER landmarks; error = its segmented place - corrected
place. Gate quantities from those landmarks: mag = median |residual| (the current gate), spread = median |residual -
their median|.  python -I gate_loo.py PROJECT [OUT_CSV]"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
import wbfm.utils.segmentation.util.utils_reference_segmentation_segments as S
P = Path(sys.argv[1]); R = P / '1-segmentation/reference_segmentation'; s = np.load(R / 'segments.npz')
K = len(s['bounds']); seg_dirs = [R / f'segment_{k:02d}' for k in range(K)]
labels_of = [np.load(d / 'mask_shifts.npz')['labels'] for d in seg_dirs]
global_of = [s[f'global_of_{k:02d}'][:int(labels_of[k].max()) + 1] for k in range(K)]
refs = [np.load(d / 'masks_ref.npy') for d in seg_dirs]
bounds, ranges = s['bounds'], s['ranges']
switch = [None]
for k in range(1, K):
    t = int(ranges[k][0]); t = t if t < bounds[k - 1][3] else t - 1
    switch.append((S.rounded_shifts_at(seg_dirs[k - 1], t), S.rounded_shifts_at(seg_dirs[k], t)))
_, placed, _ = S.shared_mask_shapes(refs, labels_of, global_of, switch_shifts=switch, return_shapes=True,
                                    max_dev=(1, 1, 1), cut_overlaps_all_segments=True)
runs = [S.RunFlow(d) for d in seg_dirs]
native = [{int(global_of[k][l]): int(l) for l in labels_of[k]} for k in range(K)]
rows = []
for k in range(1, K):
    lo, hi = int(bounds[k][2]), int(bounds[k - 1][3]); c = min(max(int(ranges[k][0]), lo), hi - 1)
    v = np.arange(max(lo, c - 4), min(hi, c + 5))
    common = sorted(set(native[k - 1]) & set(native[k]))
    for a, b in ((k - 1, k), (k, k - 1)):
        la = [native[a][g] for g in common]
        ss, so = S._saved_shifts(seg_dirs[a], la, v)
        d = S.carry_hop(runs[a], runs[b], [placed[a][l] for l in la], v, ss, so)
        pos = np.array([placed[a][l].mean(0) for l in la]) + d
        res = np.array([placed[b][native[b][g]].mean(0) for g in common]) - pos
        good = ~np.isnan(res).any(1); pos, res = pos[good], res[good]
        for i in range(len(pos)):
            dxy = np.hypot(pos[:, 1] - pos[i, 1], pos[:, 2] - pos[i, 2]); dxy[np.abs(pos[:, 0] - pos[i, 0]) > 2] = np.inf
            dxy[i] = np.inf
            j = np.argsort(dxy)[:6]; j = j[dxy[j] <= 30]
            if len(j) < 3:
                rows.append(dict(k=k, a=a, b=b, n=len(j), raw=np.hypot(*res[i, 1:]))); continue
            med = np.median(res[j], 0); e = res[i] - med
            rows.append(dict(k=k, a=a, b=b, n=len(j), raw=np.hypot(*res[i, 1:]), err=np.hypot(*e[1:]), ez=e[0],
                             mag=np.median(np.hypot(res[j, 1], res[j, 2])),
                             spread=np.median(np.hypot(res[j, 1] - med[1], res[j, 2] - med[2]))))
D = pd.DataFrame(rows); D['project'] = P.name[11:45]
if len(sys.argv) > 2:
    import os; D.to_csv(sys.argv[2], mode='a', header=not os.path.exists(sys.argv[2]), index=False)
x = D.dropna(subset=['err'])
def st(m, name):
    y = x[m]; print(f'  {name:28s} kept {m.mean():.2f}  err median {y.err.median():.2f}  >2px {(y.err > 2).mean():.3f}  >1px {(y.err > 1).mean():.3f}')
print(P.name[11:45], 'landmarks', len(D), 'few landmarks', D.err.isna().mean().round(3), 'uncorrected >2px', (x.raw > 2).mean().round(3))
st(x.mag < 1, 'mag < 1 (current)')
st(x.mag >= 1, 'mag >= 1 (refused now)')
for t in (0.5, 0.75, 1.0):
    st(x.spread < t, f'spread < {t}')
st((x.mag >= 1) & (x.spread < .75), 'refused now, spread < .75')
