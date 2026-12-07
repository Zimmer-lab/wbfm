"""Mask centre vs the neuron's intensity centroid in the run's reference (ref_mean - offset, inside the mask dilated
by 2 px in the plane), for the shared shapes (masks_ref_shared) and the run's own StarDist masks (masks_ref); and the
1-px sensitivity of the sum (mean |sum moved by 1 px / sum - 1| over 4 directions) for both.
    python -I offcentre.py PROJECT RUN"""
import sys, numpy as np
from pathlib import Path
from scipy import ndimage
P = Path(sys.argv[1]); k = int(sys.argv[2]); sd = P / f'1-segmentation/reference_segmentation/segment_{k:02d}'
ref = np.load(sd / 'ref_mean.npy').astype(np.float32); off = np.percentile(ref[:, ::4, ::4], 10); rb = np.clip(ref - off, 0, None)
fp = np.zeros((3, 3, 3), bool); fp[1] = True
labs = np.load(sd / 'mask_shifts.npz')['labels']
for nm in ('masks_ref_shared', 'masks_ref'):
    M = np.load(sd / f'{nm}.npy'); objs = ndimage.find_objects(M); o, s = [], []
    for l in labs:
        sl = objs[l - 1] if l - 1 < len(objs) else None
        if sl is None: continue
        sl = tuple(slice(max(a.start - 4, 0), a.stop + 4) for a in sl)
        m = M[sl] == l; c = np.argwhere(m).mean(0)
        big = ndimage.binary_dilation(m, fp, iterations=2); w = rb[sl][big]; bc = np.argwhere(big)
        wc = (bc * w[:, None]).sum(0) / w.sum(); o.append(np.hypot(*(wc - c)[1:]))
        cc = np.argwhere(M == l); tot = ref[tuple(cc.T)].sum(); ss = []
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ss.append(abs(ref[cc[:, 0], np.clip(cc[:, 1] + dy, 0, 511), np.clip(cc[:, 2] + dx, 0, 511)].sum() / tot - 1))
        s.append(np.mean(ss))
    o, s = np.array(o), np.array(s)
    print(f'{P.name[11:40]} run {k} {nm:17s}: off-centre xy median {np.median(o):.2f} px, p90 {np.percentile(o, 90):.2f}, >1 px {np.mean(o > 1):.2f}; 1-px sensitivity median {np.median(s):.4f} p90 {np.percentile(s, 90):.4f}')
