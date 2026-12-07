"""Segment links with gated IoU: only volumes where both masks pass their run's gate (ok) count, per pair.
    python -I link_gate_test.py PROJECT [BOUNDARY ...]"""
import sys
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
from pathlib import Path
import numpy as np
from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import (
    ungated_masks, link_volume_subset, overlap_iou, link_masks)

P = Path(sys.argv[1]); R = P / '1-segmentation' / 'reference_segmentation'
s = np.load(R / 'segments.npz'); bounds = s['bounds']
ks = [int(k) for k in sys.argv[2:]] or range(1, len(bounds))


def gated_iou(da, db, vols, shape):
    A, B = ungated_masks(da, vols, shape), ungated_masks(db, vols, shape)
    oka = {}; 
    for d, M, store in ((da, A, 'a'), (db, B, 'b')):
        ms = np.load(d / 'mask_shifts.npz'); t0 = int(np.load(d / 'motion.npz')['start'])
        okd = {t: dict(zip(ms['labels'].tolist(), ms['ok'][t - t0].tolist())) for t in vols}
        oka[store] = okd
    inter, sa, sb = {}, {}, {}
    per_vol = {}
    for t in vols:
        a = A[t].ravel().astype(np.int64); b = B[t].ravel().astype(np.int64)
        la = {l: n for l, n in zip(*np.unique(a[a > 0], return_counts=True))}
        lb = {l: n for l, n in zip(*np.unique(b[b > 0], return_counts=True))}
        both = (a > 0) & (b > 0)
        pairs, n = np.unique(a[both] * 65536 + b[both], return_counts=True)
        for p, c in zip(pairs, n):
            x, y = p // 65536, p % 65536
            if oka['a'][t].get(x) and oka['b'][t].get(y):
                per_vol.setdefault((x, y), []).append(c / (la[x] + lb[y] - c))
    labs_a = sorted({x for x, _ in per_vol}); labs_b = sorted({y for _, y in per_vol})
    ia = {v: i for i, v in enumerate(labs_a)}; ib = {v: i for i, v in enumerate(labs_b)}
    # per pair: summed over the volumes where both are ok; denominators: volumes where both ok (else 0)
    n_both = {}
    for (x, y) in per_vol:
        n_both[(x, y)] = sum(1 for t in vols if oka['a'][t].get(x) and oka['b'][t].get(y))
    iou = np.zeros((len(labs_a), len(labs_b)))
    for (x, y), v in per_vol.items():
        if n_both[(x, y)] >= 3:
            iou[ia[x], ib[y]] = np.sum(v) / n_both[(x, y)]    # mean IoU over the volumes both pass (0 where no overlap)
    return np.array(labs_a), np.array(labs_b), iou


for k in ks:
    vols = link_volume_subset(range(bounds[k][2], bounds[k - 1][3]), 30)
    shape = np.load(R / f'segment_{k:02d}' / 'masks_ref.npy', mmap_mode='r').shape
    da, db = R / f'segment_{k-1:02d}', R / f'segment_{k:02d}'
    la, lb, iou = overlap_iou(ungated_masks(da, vols, shape), ungated_masks(db, vols, shape), vols)
    l0 = link_masks(la, lb, iou, 0.3)
    ga, gb, giou = gated_iou(da, db, vols, shape)
    l1 = link_masks(ga, gb, giou, 0.3)
    cut = int(s['ranges'][k][0])
    near = [t for t in range(max(bounds[k][2], cut - 30), min(bounds[k - 1][3], cut + 30), 2)]
    na, nb, niou = gated_iou(da, db, near, shape)
    l2 = link_masks(na, nb, niou, 0.3)
    d2 = {a: b for a, b, _ in l2}; d0 = {a: b for a, b, _ in l0}
    print(f'   near cut {cut} (+-30, gated): {len(l2)} links (median {np.median([x[2] for x in l2]):.2f}); '
          f'same as current {sum(1 for a in d0 if d2.get(a) == d0[a])}, different partner '
          f'{sum(1 for a in d0 if a in d2 and d2[a] != d0[a])}, only near {len(set(d2) - set(d0))}')
    d0 = {a: b for a, b, _ in l0}; d1 = {a: b for a, b, _ in l1}
    agree = sum(1 for a in d0 if d1.get(a) == d0[a]); differ = sum(1 for a in d0 if a in d1 and d1[a] != d0[a])
    print(f'boundary {k}: current {len(l0)} links (median IoU {np.median([x[2] for x in l0]):.2f}); gated {len(l1)} '
          f'(median {np.median([x[2] for x in l1]):.2f}); same {agree}, different partner {differ}, '
          f'only gated {len(set(d1) - set(d0))}, only current {len(set(d0) - set(d1))}', flush=True)
