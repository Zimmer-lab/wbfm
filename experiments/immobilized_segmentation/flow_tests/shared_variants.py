"""Offline: shared mask shapes of a segment-wise run with different max_dev / contact gap; per linked neuron at each
switch, voxel-count difference between the two segments' references and whether it is placed continuously.
    python -I shared_variants.py PROJECT"""
import sys
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
from pathlib import Path
import numpy as np
from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import shared_mask_shapes, rounded_shifts_at
from wbfm.utils.segmentation.util.utils_reference_segmentation import remove_contact_voxels

R = Path(sys.argv[1]) / '1-segmentation' / 'reference_segmentation'
s = np.load(R / 'segments.npz'); ranges, bounds = s['ranges'], s['bounds']
K = len(ranges)
dirs = [R / f'segment_{k:02d}' for k in range(K)]
refs = [np.load(d / 'masks_ref.npy') for d in dirs]
labels_of = [np.load(d / 'mask_shifts.npz')['labels'] for d in dirs]
global_of = [s[f'global_of_{k:02d}'] for k in range(K)]
switch = [None]
for k in range(1, K):
    t = int(ranges[k][0]); t = t if t < bounds[k - 1][3] else t - 1
    switch.append((rounded_shifts_at(dirs[k - 1], t), rounded_shifts_at(dirs[k], t)))
for md in ():
    out, (nc, no) = shared_mask_shapes(refs, labels_of, global_of, switch_shifts=switch, max_dev=(md, md, md))
    for gap in (False, True):
        o = [remove_contact_voxels(r) for r in out] if gap else out
        rel = []
        for k in range(1, K):
            cnt_p = np.bincount(o[k - 1].ravel()); cnt_c = np.bincount(o[k].ravel())
            inv = {int(g): l for l, g in enumerate(global_of[k - 1]) if g > 0}
            for lab, g in enumerate(global_of[k]):
                if g > 0 and int(g) in inv and lab < len(cnt_c) and inv[int(g)] < len(cnt_p) and cnt_c[lab] > 0:
                    a, b = cnt_p[inv[int(g)]], cnt_c[lab]
                    rel.append(abs(b - a) / a if a else 1.0)
        rel = np.array(rel)
        print(f"max_dev {md:2d} gap {gap!s:5s}: continuous {nc}, own {no}; voxel count differs {np.mean(rel > 0):.2f}, "
              f"> 5% {np.mean(rel > .05):.3f}, > 10% {np.mean(rel > .1):.3f}", flush=True)

# variant: the contact gap applied once to every segment's own masks before the shapes are shared (each shape gapped
# in its source layout), no gap per segment afterwards
gapped = [remove_contact_voxels(r) for r in refs]
for md in (1, 2, 99):
    o, (nc, no) = shared_mask_shapes(gapped, labels_of, global_of, switch_shifts=switch, max_dev=(md, md, md))
    rel = []
    for k in range(1, K):
        cnt_p = np.bincount(o[k - 1].ravel()); cnt_c = np.bincount(o[k].ravel())
        inv = {int(g): l for l, g in enumerate(global_of[k - 1]) if g > 0}
        for lab, g in enumerate(global_of[k]):
            if g > 0 and int(g) in inv and lab < len(cnt_c) and inv[int(g)] < len(cnt_p) and cnt_c[lab] > 0:
                a, b = cnt_p[inv[int(g)]], cnt_c[lab]
                rel.append(abs(b - a) / a if a else 1.0)
    rel = np.array(rel)
    print(f"max_dev {md:2d} gap-at-source: continuous {nc}, own {no}; voxel count differs {np.mean(rel > 0):.2f}, "
          f"> 5% {np.mean(rel > .05):.3f}, > 10% {np.mean(rel > .1):.3f}", flush=True)
