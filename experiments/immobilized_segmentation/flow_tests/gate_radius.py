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
            r = dict(k=k, raw=np.hypot(*res[i, 1:]))
            for rad, mdz in ((30, 2), (45, 2), (60, 3), (90, 3)):
                dxy = np.hypot(pos[:, 1] - pos[i, 1], pos[:, 2] - pos[i, 2]); dxy[np.abs(pos[:, 0] - pos[i, 0]) > mdz] = np.inf
                dxy[i] = np.inf
                j = np.argsort(dxy)[:6]; j = j[dxy[j] <= rad]
                r[f'mag{rad}'] = np.median(np.hypot(res[j, 1], res[j, 2])) if len(j) >= 3 else np.nan
            rows.append(r)
D = pd.DataFrame(rows)
print(P.name[11:45], 'n', len(D), 'flow >2px all %.3f' % (D.raw > 2).mean())
for rad in (30, 45, 60, 90):
    m = D[f'mag{rad}']; few = m.isna()
    print(f'  radius {rad}: few {few.mean():.2f} (>2px {(D.raw[few] > 2).mean():.3f}) | mag<1 {(m < 1).mean():.2f} (>2px {(D.raw[m < 1] > 2).mean():.3f}) | '
          f'mag>=1 {(m >= 1).mean():.2f} (>2px {(D.raw[m >= 1] > 2).mean():.3f})', flush=True)
