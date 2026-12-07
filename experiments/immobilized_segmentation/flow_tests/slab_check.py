"""Is the slab-to-slab difference of the flow real (depth-dependent motion) or shear (flow error)? In volumes where
adjacent slab fields differ > 1 px: per slab, its MIP warped with its own field / the neighbouring slab's field / the
MIP (common) field, NCC of DoG against the reference's slab MIP, in 32 px blocks where the two fields differ > 1 px.
    PYTHONPATH=flow2 python slab_check.py PROJECT RUN"""
import sys, warnings
from pathlib import Path
import numpy as np
from scipy import ndimage
warnings.simplefilter('ignore')
sys.path.insert(1, str(Path(__file__).parent))


def main():
    import wbfm.utils.segmentation.util.utils_reference_segmentation_flow as F
    from blend_test import red_of
    P = Path(sys.argv[1]); k = int(sys.argv[2])
    d = P / '1-segmentation/reference_segmentation' / f'segment_{k:02d}'
    fl = np.load(d / 'flow.npz'); m = np.load(d / 'motion.npz')
    sf = fl['slab_flows']; wf = fl['window_flows']; slabs = fl['slabs']; step = int(fl['step'])
    start = int(m['start']); window = int(fl['window'])
    ref = np.load(d / 'ref_mean.npy'); red = red_of(P); nz, ny, nx = ref.shape
    up = lambda a: np.stack([ndimage.zoom(a[c].astype(np.float32), step, order=1)[:ny, :nx] for c in range(2)])
    dog = lambda x: ndimage.gaussian_filter(x, 1) - ndimage.gaussian_filter(x, 3)
    refm = [dog(ref[a:b].max(0)) for a, b in slabs]
    res = {'own': [], 'neighbour': [], 'mip': [], 'mip+residual': []}
    ref_in = [F.flow_input(ref[a:b].max(0)) for a, b in slabs]
    n_used = 0
    for w in range(sf.shape[0]):
        diffs = [np.median(np.linalg.norm(sf[w, s + 1].astype(np.float32) - sf[w, s].astype(np.float32), axis=0)) for s in range(len(slabs) - 1)]
        if max(diffs) <= 0.3 and np.max([np.percentile(np.linalg.norm(sf[w, s + 1].astype(np.float32) - sf[w, s].astype(np.float32), axis=0), 95) for s in range(len(slabs) - 1)]) <= 1:
            continue
        t = start + w * window
        vol = np.asarray(red[t]).astype(np.float32)
        off = m['global_offsets'][t - start][:, None, None]
        fm = up(wf[w]) + off
        for s in range(len(slabs) - 1):
            fs, fn = up(sf[w, s]) + off, up(sf[w, s + 1]) + off
            dd = np.linalg.norm(fs - fn, axis=0)
            if np.percentile(dd, 95) <= 1:
                continue
            a, b = slabs[s]; mip = vol[a:b].max(0)
            # common field + a small residual of this slab against the reference slab (2 pyramid levels)
            warped_in = F.warp2d(F.flow_input(mip), fm).astype(np.uint8)
            fr = F.compose_flows(F.farneback(ref_in[s], warped_in, dict(levels=2)), fm)
            for name, f in (('own', fs), ('neighbour', fn), ('mip', fm), ('mip+residual', fr)):
                wv = dog(F.warp2d(mip, f))
                for i in range(0, ny - 31, 32):
                    for j in range(0, nx - 31, 32):
                        if dd[i:i + 32, j:j + 32].mean() > 1 and refm[s][i:i + 32, j:j + 32].std() > np.percentile(refm[s], 90) * 0.3:
                            x, y = wv[i:i + 32, j:j + 32].ravel(), refm[s][i:i + 32, j:j + 32].ravel()
                            x = x - x.mean(); y = y - y.mean()
                            res[name].append(float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-9)))
        n_used += 1
        if n_used >= 40:
            break
    print(P.name[11:40], 'run', k, 'volumes checked', n_used, 'blocks', len(res['own']))
    for name in res:
        v = np.array(res[name]); print(f'  {name:10s} NCC median {np.median(v):.3f}, p10 {np.percentile(v, 10):.3f}')


if __name__ == '__main__':
    main()
