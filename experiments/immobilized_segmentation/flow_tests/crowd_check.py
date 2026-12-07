"""Who occupies the place of a carried neuron (1 hop, flow only) in the run that did not segment it? For each unlinked
g of run a carried into neighbour b: fraction of its voxels on b's own shared masks; for the main occupant h: is h
also in run a, and h's size in b / in a (> 1.5: b's mask covers both: b merged them).  python -I crowd_check.py PROJECT"""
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
new_refs, placed, _ = S.shared_mask_shapes(refs, labels_of, global_of, switch_shifts=switch, return_shapes=True,
                                           max_dev=(1, 1, 1), cut_overlaps_all_segments=True)
runs = [S.RunFlow(d) for d in seg_dirs]
native = [{int(global_of[k][l]): int(l) for l in labels_of[k]} for k in range(K)]
rows = []
for k in range(1, K):
    lo, hi = int(bounds[k][2]), int(bounds[k - 1][3]); c = min(max(int(ranges[k][0]), lo), hi - 1)
    v = np.arange(max(lo, c - 4), min(hi, c + 5))
    for a, b in ((k - 1, k), (k, k - 1)):
        cand = [g for g in native[a] if g not in native[b]]
        if not cand: continue
        la = [native[a][g] for g in cand]
        ss, so = S._saved_shifts(seg_dirs[a], la, v)
        d = S.carry_hop(runs[a], runs[b], [placed[a][l] for l in la], v, ss, so)
        ref = new_refs[b]
        for g, l, dd in zip(cand, la, d):
            if np.isnan(dd).any(): continue
            cc = placed[a][l] + np.round(dd).astype(int)
            cc = cc[np.all((cc >= 0) & (cc < np.array(ref.shape)), 1)]
            if not len(cc): continue
            occ = ref[tuple(cc.T)]
            frac = (occ > 0).mean()
            row = dict(k=k, a=a, b=b, g=g, n=len(cc), occupied=frac)
            if frac > 0:
                lab = np.bincount(occ[occ > 0]).argmax(); h = int(global_of[b][lab]) if lab < len(global_of[b]) else -1
                row.update(h=h, h_frac=(occ == lab).mean(), h_in_a=h in native[a],
                           h_size_ratio=len(placed[b][lab]) / len(placed[a][native[a][h]]) if h in native[a] else np.nan,
                           h_vs_g=len(placed[b][lab]) / len(placed[a][l]))
            rows.append(row)
D = pd.DataFrame(rows)
c = D[D.occupied >= .5]
print(P.name[11:45], f'candidates {len(D)}, >= 50% occupied {len(c)} ({len(c) / len(D):.2f}); occupant also in run a: {c.h_in_a.mean():.2f}; '
      f'occupant size in b / in a: median {c.h_size_ratio.median():.2f}, > 1.5 in {(c.h_size_ratio > 1.5).mean():.2f}; '
      f'occupant not in a: its size / g size median {c[~c.h_in_a.astype(bool)].h_vs_g.median():.2f}')
print('  not crowded: occupied median %.2f' % D[D.occupied < .5].occupied.median())
