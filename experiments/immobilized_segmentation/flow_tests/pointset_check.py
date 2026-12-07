"""Unlinked neurons on both sides of boundary k-1 -> k: is there one translation (carried places of k-1 -> places in
k) that matches many of them (within 2.5 px, |dz| <= 1, mutual nearest)?  python -I pointset_check.py PROJECT K"""
import sys, warnings
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
warnings.simplefilter('ignore')
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
import wbfm.utils.segmentation.util.utils_reference_segmentation_segments as S
P = Path(sys.argv[1]); kk = int(sys.argv[2])
R = P / '1-segmentation/reference_segmentation'; s = np.load(R / 'segments.npz')
seg = [R / f'segment_{k:02d}' for k in (kk - 1, kk)]
lab = [np.load(d / 'mask_shifts.npz')['labels'] for d in seg]
g = [s[f'global_of_{k:02d}'] for k in (kk - 1, kk)]
refs = [np.load(d / 'masks_ref.npy') for d in seg]
def cents(ref, labels):
    z, y, x = np.nonzero(ref); l = ref[z, y, x]; n = np.maximum(np.bincount(l, minlength=ref.max() + 1), 1)
    return np.stack([np.bincount(l, c, minlength=ref.max() + 1) / n for c in (z, y, x)], 1)[labels]
ca, cb = cents(refs[0], lab[0]), cents(refs[1], lab[1])
ga, gb = g[0][lab[0]], g[1][lab[1]]
lone_a, lone_b = ~np.isin(ga, gb), ~np.isin(gb, ga)
# carried places of run k-1's neurons (flow hop at the switch)
ra, rb = S.RunFlow(seg[0]), S.RunFlow(seg[1])
lo, hi = int(s['bounds'][kk][2]), int(s['bounds'][kk - 1][3]); c = min(max(int(s['ranges'][kk][0]), lo), hi - 1)
v = np.arange(c - 4, c + 5)
d = S.carry_hop(ra, rb, [ca[i][None] for i in range(len(ca))], v)
pa = ca + d
A, B = pa[lone_a], cb[lone_b]
def score(t):
    tr = cKDTree(B * [3, 1, 1]); dd, j = tr.query((A + t) * [3, 1, 1], distance_upper_bound=2.5)
    ok = np.isfinite(dd); tr2 = cKDTree((A + t) * [3, 1, 1]); dd2, i2 = tr2.query(B * [3, 1, 1], distance_upper_bound=2.5)
    mutual = sum(1 for i in np.flatnonzero(ok) if i2[j[i]] == i)
    return mutual
best = max(((score(np.array([dz, dy, dx])), dz, dy, dx) for dz in (-1, 0, 1) for dy in range(-50, 51, 1) for dx in range(-50, 51, 1)))
print(f'unlinked a {lone_a.sum()} b {lone_b.sum()}; no translation: {score(np.zeros(3))} mutual matches; best translation (dz,dy,dx) {best[1:]}: {best[0]}')
# region-wise: the linked neurons' residuals near the unlinked region
lk = ~lone_a
res = {}
for i in np.flatnonzero(lk):
    j = np.flatnonzero(gb == ga[i])[0]; res[i] = cb[j] - pa[i]
r = np.array(list(res.values())); xs = np.array([pa[i][2] for i in res])
for x0, x1 in ((0, 200), (200, 260), (260, 512)):
    m = (xs >= x0) & (xs < x1)
    print(f'  linked with x in [{x0},{x1}): n {m.sum()}, residual median (z,y,x) {np.round(np.median(r[m], 0), 1) if m.any() else None}')
