"""Overlapping segment-wise run: are the links consistent along chains? For segments k and k + 2 (adjacent runs,
no shared volume), direct links by IoU between k's masks in its last 5 volumes and k + 2's masks in its first 5
volumes (volume t of k against t + 5 of k + 2), compared with the composed links k -> k + 1 -> k + 2.
Also: links per boundary, global neurons, stitch ranges.
    python chain_consistency.py PROJECT_DIR
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow')
from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import ungated_masks, link_masks

proj = Path(sys.argv[1])
rs = proj / '1-segmentation/reference_segmentation'
S = np.load(rs / 'segments.npz')
b = S['bounds']
print('bounds', b.tolist())
print('ranges', S['ranges'].tolist() if 'ranges' in S.files else None, 'n_global', int(S['n_global']))
nl = {k: len(np.load(rs / f'segment_{k:02d}' / 'mask_shifts.npz')['labels']) for k in range(len(b))}
for k in range(1, len(b)):
    L = S[f'links_{k:02d}']
    print(f'  {k - 1}->{k}: {len(L)} links of {nl[k - 1]} / {nl[k]} masks, median IoU {np.median(L[:, 2]):.2f}')
shape = np.load(rs / 'segment_00' / 'masks_ref.npy', mmap_mode='r').shape
tot = dict(consistent=0, inconsistent=0, only_composed=0, only_direct=0)
for k in range(len(b) - 2):
    ra_end, rc_start = int(b[k][3]), int(b[k + 2][2])
    if ra_end != rc_start:
        print(f'  {k}->{k + 2}: runs not adjacent ({ra_end}, {rc_start}), skipped')
        continue
    va = list(range(ra_end - 5, ra_end))
    vc = list(range(rc_start, rc_start + 5))
    ma = ungated_masks(rs / f'segment_{k:02d}', va, shape)
    mc = ungated_masks(rs / f'segment_{k + 2:02d}', vc, shape)
    # IoU summed over the 5 volume pairs (t, t + 5)
    inter, sa, sc = {}, {}, {}
    for ta, tc in zip(va, vc):
        a, c = ma[ta].ravel().astype(np.int64), mc[tc].ravel().astype(np.int64)
        for lab, n in zip(*np.unique(a[a > 0], return_counts=True)):
            sa[lab] = sa.get(lab, 0) + n
        for lab, n in zip(*np.unique(c[c > 0], return_counts=True)):
            sc[lab] = sc.get(lab, 0) + n
        both = (a > 0) & (c > 0)
        p, n = np.unique(a[both] * 65536 + c[both], return_counts=True)
        for q, m in zip(p, n):
            inter[(q // 65536, q % 65536)] = inter.get((q // 65536, q % 65536), 0) + m
    la, lc = np.array(sorted(sa)), np.array(sorted(sc))
    ia, ic = {v: i for i, v in enumerate(la)}, {v: i for i, v in enumerate(lc)}
    iou = np.zeros((len(la), len(lc)))
    for (x, y), m in inter.items():
        iou[ia[x], ic[y]] = m / (sa[x] + sc[y] - m)
    direct = {a: c for a, c, _ in link_masks(la, lc, iou, 0.3)}
    l1 = {int(x): int(y) for x, y, _ in S[f'links_{k + 1:02d}']}
    l2 = {int(x): int(y) for x, y, _ in S[f'links_{k + 2:02d}']}
    comp = {a: l2[m] for a, m in l1.items() if m in l2}
    res = dict(consistent=sum(1 for a in comp if direct.get(a) == comp[a]),
               inconsistent=sum(1 for a in comp if a in direct and direct[a] != comp[a]),
               only_composed=sum(1 for a in comp if a not in direct),
               only_direct=sum(1 for a in direct if a not in comp))
    for key in tot:
        tot[key] += res[key]
    print(f'  {k}->{k + 2}: composed {len(comp)}, direct {len(direct)}: {res}')
print('total', tot)
