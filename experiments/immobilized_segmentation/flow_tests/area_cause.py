"""Why shared shapes change voxel count at the switches (reference mode): per linked neuron and switch, its voxels in
each segment's masks_ref_shared vs its full placed shape: lost to conflicts / the volume edge, or fallback to its own
mask. Recomputes shared_mask_shapes as the runner does (contact_gap at the source).
    python -I area_cause.py PROJECT"""
import sys
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
from pathlib import Path
import numpy as np
from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import shared_mask_shapes, rounded_shifts_at
R = Path(sys.argv[1]) / '1-segmentation' / 'reference_segmentation'
s = np.load(R / 'segments.npz'); ranges, bounds = s['ranges'], s['bounds']
dirs = [R / f'segment_{k:02d}' for k in range(len(ranges))]
refs = [np.load(d / 'masks_ref.npy') for d in dirs]
labels_of = [np.load(d / 'mask_shifts.npz')['labels'] for d in dirs]
global_of = [s[f'global_of_{k:02d}'] for k in range(len(ranges))]
switch = [None]
for k in range(1, len(dirs)):
    t = int(ranges[k][0]); t = t if t < bounds[k - 1][3] else t - 1
    switch.append((rounded_shifts_at(dirs[k - 1], t), rounded_shifts_at(dirs[k], t)))
out, full, _ = shared_mask_shapes(refs, labels_of, global_of, switch_shifts=switch, contact_gap=True, return_shapes=True)
from wbfm.utils.segmentation.util.utils_reference_segmentation import remove_contact_voxels
stat = []
for k in range(len(dirs)):
    cnt = dict(zip(*np.unique(out[k][out[k] > 0], return_counts=True)))
    st = {}
    for lab, c in full[k].items():
        n_full, n = len(c), cnt.get(lab, 0)
        flat = np.ravel_multi_index(tuple(c.T), out[k].shape)
        on_shape = int((out[k].ravel()[flat] == lab).sum())
        st[lab] = ('fallback' if on_shape < n else ('conflict' if n < n_full else 'full'), n_full, n)
    stat.append(st)
from collections import Counter
for k in range(1, len(dirs)):
    gp, gc = global_of[k - 1], global_of[k]
    inv = {int(g): l for l, g in enumerate(gp) if g > 0}
    c = Counter()
    for lc, g in enumerate(gc):
        if g == 0 or int(g) not in inv or lc not in stat[k]:
            continue
        a, b = stat[k - 1][inv[int(g)]], stat[k][lc]
        if a[2] == b[2]:
            c['same count'] += 1
        else:
            c[tuple(sorted((a[0], b[0])))] += 1
    print(k, dict(c))
