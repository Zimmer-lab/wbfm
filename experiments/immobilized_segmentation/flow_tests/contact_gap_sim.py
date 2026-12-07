"""Simulate the propagation of one segment's masks with and without a 1-px gap between touching masks (contact voxels
removed in the reference): how often does a mask's voxel count change from one volume to the next?
    python -I contact_gap_sim.py SEG_DIR [N_VOLUMES]"""
import sys
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
from pathlib import Path
import numpy as np
from scipy import ndimage
from skimage.measure import regionprops
from wbfm.utils.segmentation.util.utils_reference_segmentation import place_masks_without_overlap

def contact_gap(m, xy_only=True):
    """Remove voxels of each mask that touch (8-neighbourhood in xy, same plane) a voxel of another label."""
    fp = np.zeros((3, 3, 3), bool); fp[1] = True
    if not xy_only:
        fp = np.ones((3, 3, 3), bool)
    mx = ndimage.maximum_filter(m, footprint=fp)
    mn = ndimage.minimum_filter(np.where(m == 0, np.iinfo(m.dtype).max, m), footprint=fp)
    touch = (m > 0) & ((mx != m) | (mn != m)) & (mx > 0)
    # mx != m catches a larger label nearby; mn != m a smaller one (zeros mapped to max so they do not count)
    out = m.copy(); out[touch] = 0
    return out

d = Path(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 150
ms = np.load(d / 'mask_shifts.npz', allow_pickle=True)
ref = np.load(d / 'masks_ref.npy')
S, ok = ms['shifts'], ms['ok'] | ms['overlap']
Sz = ms['shifts_z'] if ms['shifts_z'].ndim == 2 else None
labels = ms['labels']
for name, m in (('original', ref), ('contact_gap_xy', contact_gap(ref)), ('contact_gap_3d', contact_gap(ref, False))):
    props = {p.label: p.coords for p in regionprops(m)}
    coords = [props.get(int(l), np.zeros((0, 3), int)) for l in labels]
    nv, drop = [], []
    for t in range(0, min(n, S.shape[0])):
        _, dr, v = place_masks_without_overlap(coords, labels, S[t], ok[t], m.shape, None if Sz is None else Sz[t])
        nv.append(v); drop.append(dr)
    nv = np.array(nv).astype(float); drop = np.array(drop)
    nv[nv == 0] = np.nan
    ch = np.abs(np.diff(nv, axis=0))
    rel = ch / nv[:-1]
    size = np.array([len(c) for c in coords])
    print(f"{name:15s} median mask size {np.median(size):.0f} voxels; mask-volumes with a voxel-count change "
          f"{np.nanmean(ch > 0):.3f}, with > 5% change {np.nanmean(rel > .05):.4f}; overlap drops {drop.mean():.4f}; "
          f"lost to overlaps (median of kept) {np.nanmedian(1 - nv / size):.3f}")
