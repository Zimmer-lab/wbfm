"""Dry run of link_across_gaps (current worktree) on a project's cached runs: joined pairs, by the runs they span, and
the neurons covering >= 90% / 75% (identity sets) before and after.  python -I gaplink_dry.py PROJECT [MAX_RUNS] [MAXD]"""
import sys, warnings
from pathlib import Path
import numpy as np
warnings.simplefilter('ignore')
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
import wbfm.utils.segmentation.util.utils_reference_segmentation_segments as S
P = Path(sys.argv[1]); D = int(sys.argv[2]) if len(sys.argv) > 2 else 2; MD = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
R = P / '1-segmentation/reference_segmentation'; s = np.load(R / 'segments.npz')
K = len(s['bounds']); seg_dirs = [R / f'segment_{k:02d}' for k in range(K)]
labels_of = [np.load(d / 'mask_shifts.npz')['labels'] for d in seg_dirs]
global_of = [s[f'global_of_{k:02d}'][:int(labels_of[k].max()) + 1].copy() for k in range(K)]
refs = [np.load(d / 'masks_ref.npy') for d in seg_dirs]
bounds, ranges = s['bounds'], s['ranges']
switch = [None]
for k in range(1, K):
    t = int(ranges[k][0]); t = t if t < bounds[k - 1][3] else t - 1
    switch.append((S.rounded_shifts_at(seg_dirs[k - 1], t), S.rounded_shifts_at(seg_dirs[k], t)))
_, placed, _ = S.shared_mask_shapes(refs, labels_of, global_of, switch_shifts=switch, return_shapes=True,
                                    max_dev=(1, 1, 1), cut_overlaps_all_segments=True)
L = np.diff(ranges, axis=1).ravel() / ranges[-1][1]
def cover():
    r = {}
    for k in range(K):
        for g in global_of[k][labels_of[k]]: r.setdefault(int(g), set()).add(k)
    c = np.array([L[list(v)].sum() for v in r.values()])
    return (c >= .9).sum(), (c >= .75).sum(), r
c90, c75, before = cover()
joined = S.link_across_gaps(seg_dirs, bounds, ranges, labels_of, global_of, placed, max_runs=D, max_dist=MD)
d90, d75, _ = cover()
span = {}
for keep, drop in joined:
    gap = min(before[drop]) - max(before[keep]) if min(before[drop]) > max(before[keep]) else min(before[keep]) - max(before[drop])
    span[(max(before[keep]) if min(before[drop]) > max(before[keep]) else max(before[drop]), gap)] = span.get((max(before[keep]) if min(before[drop]) > max(before[keep]) else max(before[drop]), gap), 0) + 1
print(P.name[11:45], f'max_runs {D} max_dist {MD}: joined {len(joined)}; (last run before, run gap): {dict(sorted(span.items()))}; '
      f'>= 90% {c90} -> {d90}, >= 75% {c75} -> {d75}')
