"""One boundary k-1 -> k: linked neurons' residual (place in k - carried place) and, for the unlinked neurons of k-1,
the nearest unlinked neuron of k to the carried place (vector, distance).  python -I boundary_check.py PROJECT K"""
import sys, warnings
from pathlib import Path
import numpy as np
warnings.simplefilter('ignore')
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
import wbfm.utils.segmentation.util.utils_reference_segmentation_segments as S
P = Path(sys.argv[1]); kk = int(sys.argv[2])
R = P / '1-segmentation/reference_segmentation'; s = np.load(R / 'segments.npz')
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
runs = [S.RunFlow(d) for d in seg_dirs[kk - 1:kk + 1]]
nat = [{int(global_of[k][l]): int(l) for l in labels_of[k]} for k in (kk - 1, kk)]
lo, hi = int(bounds[kk][2]), int(bounds[kk - 1][3]); c = min(max(int(ranges[kk][0]), lo), hi - 1)
print('overlap', lo, hi, 'switch', c)
for half in (4, 20, 60):
    v = np.arange(max(lo, c - half), min(hi, c + half + 1))
    common = sorted(set(nat[0]) & set(nat[1])); lone_a = [g for g in nat[0] if g not in nat[1]]; lone_b = [g for g in nat[1] if g not in nat[0]]
    la = [nat[0][g] for g in common + lone_a]
    ss, so = S._saved_shifts(seg_dirs[kk - 1], la, v)
    d = S.carry_hop(runs[0], runs[1], [placed[kk - 1][l] for l in la], v, ss, so)
    pos = np.array([placed[kk - 1][l].mean(0) for l in la]) + d
    res = np.array([placed[kk][nat[1][g]].mean(0) for g in common]) - pos[:len(common)]
    cb = np.array([placed[kk][nat[1][g]].mean(0) for g in lone_b])
    pa = pos[len(common):]
    dist = np.hypot(cb[None, :, 1] - pa[:, None, 1], cb[None, :, 2] - pa[:, None, 2]) + 100 * (np.abs(cb[None, :, 0] - pa[:, None, 0]) > 1)
    j = dist.argmin(1); vec = cb[j] - pa
    print(f'volumes +-{half}: linked {len(common)} residual median (z,y,x) {np.round(np.nanmedian(res, 0), 2)}, |xy| median {np.nanmedian(np.hypot(res[:, 1], res[:, 2])):.2f}, >2px {(np.hypot(res[:, 1], res[:, 2]) > 2).mean():.2f}')
    print(f'   unlinked a {len(lone_a)}, b {len(lone_b)}: nearest b to carried a: dist median {np.nanmedian(dist.min(1)):.2f}; <=2 {(dist.min(1) <= 2).sum()}, <=4 {(dist.min(1) <= 4).sum()}, '
          f'vector median {np.round(np.nanmedian(vec[dist.min(1) <= 6], 0), 2)}')
q = np.load(seg_dirs[kk - 1] / 'mask_shifts.npz'); m = np.load(seg_dirs[kk - 1] / 'motion.npz')
t0 = int(m['start'])
print('run k-1 quality median over overlap volumes (every 10):', np.round(np.nanmedian(q['quality'][lo - t0:hi - t0], 1)[::10], 2))
q = np.load(seg_dirs[kk] / 'mask_shifts.npz'); m = np.load(seg_dirs[kk] / 'motion.npz'); t0 = int(m['start'])
print('run k quality median over overlap volumes (every 10):  ', np.round(np.nanmedian(q['quality'][lo - t0:hi - t0], 1)[::10], 2))
