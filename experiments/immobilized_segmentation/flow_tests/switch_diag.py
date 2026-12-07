"""At each segment switch of a segment-wise run: which neurons change voxels between the last volume of segment k-1 and
the first of k, and why. Uses the stitched label video and the segment outputs (masks_ref_shared.npy, shifts).
    python -I switch_diag.py PROJECT"""
import sys
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
from pathlib import Path
import numpy as np, zarr
from skimage.measure import regionprops
from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import rounded_shifts_at

P = Path(sys.argv[1]); R = P / '1-segmentation' / 'reference_segmentation'
s = np.load(R / 'segments.npz'); ranges = s['ranges']; bounds = s['bounds']
m = zarr.open(str(P / '1-segmentation' / 'masks.zarr'), mode='r')
for k in range(1, len(ranges)):
    c = int(ranges[k][0])
    gp, gc = s[f'global_of_{k-1:02d}'], s[f'global_of_{k:02d}']
    a, b = np.asarray(m[c - 1]), np.asarray(m[c])
    # own-mask centroid vs continuous placement: from the shared references
    rp = {p.label: p for p in regionprops(np.load(R / f'segment_{k-1:02d}' / 'masks_ref_shared.npy'))}
    rc = {p.label: p for p in regionprops(np.load(R / f'segment_{k:02d}' / 'masks_ref_shared.npy'))}
    own = {p.label: np.array(p.centroid) for p in regionprops(np.load(R / f'segment_{k:02d}' / 'masks_ref.npy'))}
    t = c if c < bounds[k - 1][3] else c - 1
    sp, sc = rounded_shifts_at(R / f'segment_{k-1:02d}', t), rounded_shifts_at(R / f'segment_{k:02d}', t)
    inv_p = {int(g): l for l, g in enumerate(gp) if g > 0}
    stats = dict(same=0, moved=0, moved_chained=0, area_only=0, gone=0)
    devs = []
    for lab_c, g in enumerate(gc):
        if g == 0 or int(g) not in inv_p:
            continue
        lab_p = inv_p[int(g)]
        va, vb = np.flatnonzero(a == g), np.flatnonzero(b == g)
        if len(va) == 0 or len(vb) == 0:
            stats['gone'] += 1
            continue
        if lab_p in sp and lab_c in sc and lab_p in rp and lab_c in rc:
            cp = rp[lab_p].coords.min(0) + np.array(sp[lab_p])
            cc = rc[lab_c].coords.min(0) + np.array(sc[lab_c])
            chained = np.array_equal(cp, cc) and len(rp[lab_p].coords) == len(rc[lab_c].coords)
            if lab_c in own:
                devs.append(np.abs(np.round(own[lab_c]) - (np.round(rp[lab_p].centroid) + np.array(sp[lab_p]) - np.array(sc[lab_c]))).max())
        else:
            chained = False
        if np.array_equal(va, vb):
            stats['same'] += 1
        else:
            stats['moved'] += 1
            stats['moved_chained'] += int(chained)
            # same placement but voxels differ: lost to overlaps / gap / edge in one of them
            if chained:
                stats['area_only'] += 1
    devs = np.array(devs)
    print(f"switch {c}: {stats}; own-vs-continuous max |dev| (z/y/x) <=1: {np.mean(devs <= 1):.2f}, <=2: {np.mean(devs <= 2):.2f}, <=3: {np.mean(devs <= 3):.2f}")
