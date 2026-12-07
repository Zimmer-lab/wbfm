"""Per-mask refinement and the quality gate on top of the chained 2D flow (worm1 / worm12).
Masks of the first 20 volumes moved by the flow over their footprint (+ optional search in the warped frame);
3D placement ratio on the 3D window means (z not moved); gate = NCC of a patch around the mask (warped window mean vs
a flow-corrected 2D reference).   python gate_test.py NAME FLOWS_NPY"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow')
import flow3d as X
import wbfm.utils.segmentation.util.utils_reference_segmentation as R
import wbfm.utils.segmentation.util.utils_reference_segmentation_flow as F
name = sys.argv[1]; X.NAME = name
mips = np.load(X.CFG[name]['mips'], mmap_mode='r')
wm, starts = F.window_means(np.asarray(mips), 5)
flows = np.load(sys.argv[2], mmap_mode='r')
n_w = min(len(wm), np.load(X.HERE / f'wm3d_{name}.npy', mmap_mode='r').shape[0])
ref2d = np.mean([F.warp2d(wm[k], np.asarray(flows[k], np.float32)) for k in range(0, n_w, 2)], 0)
ref_d = R.dog2d(ref2d)
labels, cents, feet = F.mask_footprints(np.load(X.HERE / f'masks0_{name}.npy'))
from skimage.measure import regionprops
masks = np.load(X.HERE / f'masks0_{name}.npy')
eval_ks = [int(k) for k in np.linspace(20, n_w - 1, 6).round()]
rows = []
for k in eval_ks:
    f = np.asarray(flows[k], np.float32)
    d = R.dog2d(F.warp2d(wm[k], f))
    base = np.stack([f[:, fp[:, 0], fp[:, 1]].mean(1) for fp in feet])
    vol = np.asarray(np.load(X.HERE / f'wm3d_{name}.npy', mmap_mode='r')[k]).astype(np.float32)
    q = {}
    for patch in (24, 32, 64):
        boxes, _ = R._mask_boxes(cents, ref2d.shape, patch)
        q[patch] = np.array([R._ncc(ref_d[y0:y1, x0:x1], d[y0:y1, x0:x1], np.ones((y1 - y0, x1 - x0), bool)) for y0, y1, x0, x1 in boxes])
    for Rad in (0, 2, 4):
        off = np.zeros((len(cents), 2))
        if Rad:
            boxes, _ = R._mask_boxes(cents, ref2d.shape, 32)
            for m, b in enumerate(boxes):
                o, qq = R._match(d, ref_d[b[0]:b[1], b[2]:b[3]], b, (0, 0), Rad)
                if o is not None:
                    off[m] = o
        sh = base + off
        fl = np.zeros((3,) + vol.shape, np.float32)
        # placement(): mean flow over the mask voxels -> give every voxel its mask's shift
        for m, p in enumerate(regionprops(masks)):
            cc = p.coords
            fl[1, cc[:, 0], cc[:, 1], cc[:, 2]] = sh[m, 0]; fl[2, cc[:, 0], cc[:, 1], cc[:, 2]] = sh[m, 1]
        pr = X.placement(vol, masks, fl)
        for m in range(len(cents)):
            rows.append(dict(window=k, R=Rad, mask=m, ratio=pr[m], q24=q[24][m], q32=q[32][m], q64=q[64][m]))
D = pd.DataFrame(rows)
D.to_csv(X.HERE / f'gate_{name}.csv', index=False)
print(name, 'placement median / good per eval window (volumes', [k * 5 for k in eval_ks], ')')
for Rad, g in D.groupby('R'):
    s = g.groupby('window').ratio.agg(lambda r: f'{np.nanmedian(r):.2f}/{np.nanmean(r >= 1.2):.2f}')
    print(f'  search +-{Rad}:', ' | '.join(s.values))
g = D[D.R == 0].dropna()
good = g.ratio >= 1.2
for c in ('q24', 'q32', 'q64'):
    for th in (0.3, 0.5, 0.7):
        print(f'  gate {c} >= {th}: pass good {np.mean(g[c][good] >= th):.2f}, pass bad {np.mean(g[c][~good] >= th):.2f}; kept good fraction {np.mean(good[g[c] >= th]):.2f} (all {good.mean():.2f})')
