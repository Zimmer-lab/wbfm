"""At each switch volume c of a blend2 project (full-run shared masks segment_XX/masks_shared.zarr), centroids of the
masks of runs k-1 and k: for every unlinked mask, the distance to the nearest mask of the other run, and whether that
one is unlinked too (a missed link) or linked (a neighbour).
    python -I unlinked_near.py PROJECT ..."""
import sys
from pathlib import Path
import numpy as np, zarr
from scipy import ndimage
from scipy.spatial import cKDTree
for P in sys.argv[1:]:
    R = Path(P) / '1-segmentation' / 'reference_segmentation'; s = np.load(R / 'segments.npz')
    out = []
    for k in range(1, len(s['bounds'])):
        c = int(s['ranges'][k][0])
        za = [zarr.open(str(R / f'segment_{j:02d}' / 'masks_shared.zarr'), mode='r') for j in (k - 1, k)]
        for dc in (0, 1, -1, 2, -2, 3, -3, 5, -5):   # nearest volume where both runs have masks (some volumes are empty)
            if all(np.asarray(z[c + dc]).max() > 0 for z in za):
                c += dc; break
        cen, lk = [], []
        for j in (k - 1, k):
            m = np.asarray(za[j - k + 1][c])
            labs = np.unique(m); labs = labs[labs > 0]
            cc = np.array(ndimage.center_of_mass(np.ones_like(m), m, labs)) * np.array([4.6, 1, 1])  # z in xy px
            g = s[f'global_of_{j:02d}'][labs]
            cen.append((labs, cc, g))
        (la, ca, ga), (lb, cb, gb) = cen
        common = np.intersect1d(ga, gb)
        ua, ub = ~np.isin(ga, common), ~np.isin(gb, common)
        r = dict(k=k, c=c, na=len(la), nb=len(lb), linked=len(common), unl_a=int(ua.sum()), unl_b=int(ub.sum()))
        for nm, (cx, ux, cy, uy) in (('a', (ca, ua, cb, ub)), ('b', (cb, ub, ca, ua))):
            d, i = cKDTree(cy).query(cx[ux])
            r[f'{nm}_near_unl<4'] = int(((d < 4) & uy[i]).sum()); r[f'{nm}_near_any<4'] = int((d < 4).sum())
            r[f'{nm}_d_med'] = round(float(np.median(d)), 1) if len(d) else np.nan
        out.append(r)
    print(Path(P).name[11:45])
    for r in out: print('  ', r)
