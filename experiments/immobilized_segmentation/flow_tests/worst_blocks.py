"""Crops around the worst blocks (sharpness vs single volume) of a run: reference (REF file), the anchor volume, and
volumes early / late in the run warped into the reference frame (saved fields, every 4th px, upsampled). MIP over
the planes where the block has signal, and an xz view.   PYTHONPATH=flow2 python worst_blocks.py PROJECT RUN REF TAG"""
import sys, warnings, os, glob
from pathlib import Path
import numpy as np
from scipy import ndimage
warnings.simplefilter('ignore')
sys.path.insert(1, str(Path(__file__).parent))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt


def main():
    import wbfm.utils.segmentation.util.utils_reference_segmentation_flow as F
    from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import _dog_planes
    from blend_test import red_of
    P = Path(sys.argv[1]); k = int(sys.argv[2]); REF = sys.argv[3]; TAG = sys.argv[4]
    d = P / '1-segmentation/reference_segmentation' / f'segment_{k:02d}'
    ref = np.load(d / REF)
    m = np.load(d / 'motion.npz'); fl = np.load(d / 'flow.npz')
    red = red_of(P); nz, ny, nx = red.shape[1:]
    if os.environ.get('RATIO'):
        from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import single_volume_sharpness
        import yaml
        m0 = np.load(d / 'motion.npz'); s0, e0 = int(m0['start']), int(m0['end'])
        r = single_volume_sharpness(str(red.store.path) if hasattr(red, 'store') else os.environ['RATIO'], np.load(d / REF), s0 + (e0 - s0 - 1) // 2, s0, e0, e0 - s0, offsets=m0['global_offsets'])['ratio_single']
    else:
        sm = np.load(glob.glob(str(Path(__file__).parent / 'sharp_single' / f'{TAG}{P.name[:40]}_{k}.npz'))[0])
        r = sm['ratio']
    B = 16

    start, end = int(m['start']), int(m['end']); anchor = start + (end - start - 1) // 2
    step = int(fl['step']); window = int(fl['window']); starts = fl['window_starts']; slabs = [tuple(s) for s in fl['slabs']]
    sf = fl['slab_flows']

    def field(t):
        i = int(np.argmin(np.abs(np.asarray(starts) - (t - start))))
        f = np.stack([np.stack([ndimage.zoom(sf[i, s, c].astype(np.float32), step, order=1)[:ny, :nx] for c in range(2)]) for s in range(sf.shape[1])])
        return F.plane_fields(f, slabs, nz) + m['global_offsets'][t - start][:, None, None]
    ok = np.isfinite(r)
    order = np.argsort(np.where(ok, r, np.inf).ravel())[:4]
    times = [int(x) - 1000 + anchor for x in os.environ['TIMES'].split(',')] if os.environ.get('TIMES') else [start + 15, anchor - 60, anchor, anchor + 60, end - 15]
    warped = {}
    for t in times:
        v = np.asarray(red[t]).astype(np.float32)
        warped[t] = F.warp_volume(v, field(t), None)[0]
    fig, axes = plt.subplots(2 * len(order), len(times) + 1, figsize=(2.6 * (len(times) + 1), 2 * 2.6 * len(order)))
    for row, idx in enumerate(order):
        by, bx = np.unravel_index(idx, r.shape)
        y0, x0 = max(0, by * B - 24), max(0, bx * B - 24); y1, x1 = y0 + B + 48, x0 + B + 48
        zp = ref[:, y0:y1, x0:x1].mean((1, 2)); zs = np.argsort(zp)[-6:]; z0, z1 = zs.min(), zs.max() + 1
        imgs = [('reference', ref)] + [(('anchor' if t == anchor else f't={t}'), warped[t]) for t in times]
        for c, (name, vol) in enumerate(imgs):
            crop = vol[z0:z1, y0:y1, x0:x1]
            a = axes[2 * row, c]; a.imshow(crop.max(0), cmap='gray'); a.set_title(f'{name}' + (f' r={r[by, bx]:.2f}' if c == 0 else ''), fontsize=8)
            a = axes[2 * row + 1, c]; a.imshow(vol[:, y0:y1, x0:x1].max(1), cmap='gray', aspect=3.0); a.set_title('xz', fontsize=7)
        for a in axes[2 * row:2 * row + 2].ravel(): a.set_xticks([]); a.set_yticks([])
    plt.savefig(Path(__file__).parent / 'sharp_single' / f'worst_{TAG}{P.name[:30]}_{k}.png', dpi=70, bbox_inches='tight')
    print('ok')


if __name__ == '__main__':
    main()
