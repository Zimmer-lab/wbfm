"""3D vs 2D motion: chained window-to-window motion on 5-volume window means, evaluated in 3D.

Methods (all chained, F_0->k(x) = F_0->k-1(x) + F_k-1->k(x + F_0->k-1(x)), convention vol_k(x + F) ~ vol_0(x)):
    fb2d_tilez : 2D Farneback on window-mean MIPs (as flow_variants.py) + the project's per-tile z model (motion.npz)
    fb2d_noz   : same, z = 0
    fb2d_tilez_norm : 2D Farneback with per-window intensity normalization + tile z
    tvl1_3d    : skimage TV-L1 (3D) on the 3D window means, xy-only pyramid, per-window normalization
    ilk_3d     : skimage iLK (3D), same pyramid
    demons_3d  : SimpleITK fast symmetric forces demons (3D, physical spacing)
Metrics at 6 windows: 3D residual shift of (8, 24, 24) DoG patches at the 3D neuron peaks of window 0 (median xy px,
fraction xy <= 2 px, median |dz| planes, fraction |dz| <= 1, fraction both), and the 3D placement ratio of masks of the
first 20 volumes (masks0_<name>.npy) moved by the motion at their centroid.
    python flow3d.py NAME METHOD[,METHOD...]
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, time, json
import cv2; cv2.setNumThreads(2)
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow')
import wbfm.utils.segmentation.util.utils_reference_segmentation as R

HERE = Path(__file__).parent
B = '/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/'
CFG = {
    'worm1': dict(proj=B + 'raw_e2e/emccd/2026-11-26_15-36_oh20916_L21_E40_worm1-2026-11-26',
                  mips=B + 'nmf_tests/mips_2026-11-26_15-36_oh20916_L21_E.npy', crop=(0, 512, 48, 400)),
    'worm12': dict(proj=B + 'raw_e2e/emccd/2026-11-27_05-20_oh20916_L21_E40_worm12-2026-11-27',
                   mips=B + 'nmf_tests/mips_2026-11-27_05-20_oh20916_L21_E.npy', crop=(64, 464, 0, 512)),
}
W = 5
NAME = None


def crop(a, c):
    return a[..., c[0]:c[1], c[2]:c[3]]


def norm3d(v):
    v = ndimage.gaussian_filter(v.astype(np.float32), (0.5, 1.0, 1.0))
    lo, hi = np.percentile(v, [50, 99.8])
    return np.clip((v - lo) / (hi - lo), 0, 1.5).astype(np.float32)


def load_wm(k):
    wm = np.load(HERE / f'wm3d_{NAME}.npy', mmap_mode='r')
    return crop(np.asarray(wm[k]).astype(np.float32), CFG[NAME]['crop'])


def down_xy(v):
    return ndimage.zoom(ndimage.gaussian_filter(v, (0, 1, 1)), (1, 0.5, 0.5), order=1)


def up_flow(f, shape):
    out = np.stack([ndimage.zoom(f[c], np.array(shape) / np.array(f.shape[1:]), order=1) for c in range(3)])
    out[1:] *= 2
    return out.astype(np.float32)


def pyr_solve(a, b, solver, levels=2):
    pa, pb = [a], [b]
    for _ in range(levels):
        pa.append(down_xy(pa[-1]))
        pb.append(down_xy(pb[-1]))
    flow = np.zeros((3,) + pa[-1].shape, np.float32)
    for lv in range(levels, -1, -1):
        if flow.shape[1:] != pa[lv].shape:
            flow = up_flow(flow, pa[lv].shape)
        flow = solver(pa[lv], pb[lv], flow)
    return flow


def pair_flow(args):
    method, k = args
    a, b = norm3d(load_wm(k - 1)), norm3d(load_wm(k))
    t0 = time.time()
    if method == 'tvl1_3d':
        from skimage.registration._optical_flow import _tvl1
        f = pyr_solve(a, b, lambda x, y, f0: _tvl1(x, y, f0, attachment=15, tightness=0.3, num_warp=5, num_iter=10,
                                                     tol=1e-4, prefilter=False))
    elif method == 'ilk_3d_half':
        from skimage.registration._optical_flow import _ilk
        solver = lambda x, y, f0: _ilk(x, y, f0, radius=3, num_warp=10, gaussian=False, prefilter=False)
        f = up_flow(pyr_solve(down_xy(a), down_xy(b), solver, levels=1), a.shape)
    elif method == 'ilk_3d':
        from skimage.registration._optical_flow import _ilk
        f = pyr_solve(a, b, lambda x, y, f0: _ilk(x, y, f0, radius=4, num_warp=10, gaussian=False, prefilter=False))
    elif method == 'demons_3d':
        import SimpleITK as sitk
        sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)
        fi, mo = sitk.GetImageFromArray(a), sitk.GetImageFromArray(b)
        for im in (fi, mo):
            im.SetSpacing((1.0, 1.0, 4.6))          # x, y, z in xy-pixel units
        dem = sitk.FastSymmetricForcesDemonsRegistrationFilter()
        dem.SetNumberOfIterations(50)
        dem.SetStandardDeviations(1.5)
        reg = sitk.MultiResolutionDemons if False else None
        # two levels: half xy, then full, initial field upsampled
        sh = sitk.Shrink(fi, [2, 2, 1]), sitk.Shrink(mo, [2, 2, 1])
        df = dem.Execute(sh[0], sh[1])
        df = sitk.Resample(df, fi, sitk.Transform(), sitk.sitkLinear, 0.0, df.GetPixelID())
        df = dem.Execute(fi, mo, df)
        d = sitk.GetArrayFromImage(df)               # (z, y, x, 3) physical (x, y, z)
        f = np.stack([d[..., 2] / 4.6, d[..., 1], d[..., 0]]).astype(np.float32)
    else:
        raise ValueError(method)
    return k, f, time.time() - t0


def warp3(vol, f):
    g = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in vol.shape], indexing='ij')
    return ndimage.map_coordinates(vol, [g[i] + f[i] for i in range(3)], order=1, mode='nearest')


def compose(prev, step):
    if prev is None:
        return step.copy()
    g = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in prev.shape[1:]], indexing='ij')
    co = [g[i] + prev[i] for i in range(3)]
    return prev + np.stack([ndimage.map_coordinates(step[c], co, order=1, mode='nearest') for c in range(3)])


def flows_2d(name, eval_ks, variant):
    import cv2
    mips = np.load(CFG[name]['mips'], mmap_mode='r')
    c = CFG[name]['crop']
    n_w = mips.shape[0] // W
    wm = [crop(np.asarray(mips[k * W:(k + 1) * W]).astype(np.float32).mean(0), c) for k in range(n_w)]
    lo, hi = np.percentile(wm[0], [50, 99.8])

    def prep(a):
        l, h = (lo, hi) if variant != 'norm' else np.percentile(a, [50, 99.8])
        return (np.clip((cv2.GaussianBlur(a, (0, 0), 1.0) - l) / (h - l), 0, 1) * 255).astype(np.uint8)
    H, Wd = wm[0].shape
    gx, gy = np.meshgrid(np.arange(Wd, dtype=np.float32), np.arange(H, dtype=np.float32))
    P = [prep(x) for x in wm]
    ch = np.zeros((H, Wd, 2), np.float32)
    out = {}
    t0 = time.time()
    anchor = variant.startswith('anchor')
    if anchor:
        P0 = prep(np.mean(wm[:4], 0))
        aw = int(variant[6:] or 15)

    def comp(prev, st):
        return prev + np.stack([cv2.remap(st[..., i], gx + prev[..., 0], gy + prev[..., 1], cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_REPLICATE) for i in range(2)], -1)
    if variant.startswith('step'):
        sk = int(variant[4:])
        base = {0: ch}
        for k in range(sk, max(eval_ks) + 1, sk):
            base[k] = comp(base[k - sk], cv2.calcOpticalFlowFarneback(P[k - sk], P[k], None, 0.5, 5, 9, 5, 7, 1.5, 0))
        for k in eval_ks:
            b = k // sk * sk
            out[k] = base[b] if b == k else comp(base[b], cv2.calcOpticalFlowFarneback(P[b], P[k], None, 0.5, 5, 9, 5, 7, 1.5, 0))
        return out, (time.time() - t0) / max(eval_ks)
    for k in range(1, max(eval_ks) + 1):
        st = cv2.calcOpticalFlowFarneback(P[k - 1], P[k], None, 0.5, 5, 9, 5, 7, 1.5, 0)
        ch = comp(ch, st)
        if anchor:
            wk = cv2.remap(P[k], gx + ch[..., 0], gy + ch[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            r = cv2.calcOpticalFlowFarneback(P0, wk, None, 0.5, 3, aw, 5, 7, 1.5, 0)
            ch = r + np.stack([cv2.remap(ch[..., i], gx + r[..., 0], gy + r[..., 1], cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REPLICATE) for i in range(2)], -1)
        if k in eval_ks:
            out[k] = ch.copy()
    return out, (time.time() - t0) / max(eval_ks)


def tile_z_field(name, k, shape_yx):
    """Dense z shift (y, x) of window k from the project's tile z model, in crop coordinates."""
    mo = np.load(Path(CFG[name]['proj']) / '1-segmentation/reference_segmentation/motion.npz')
    zs = mo['z_shifts'][k * W:(k + 1) * W].mean(0)
    c = CFG[name]['crop']
    step = 16
    gy, gx = np.arange(0, shape_yx[0] + step, step), np.arange(0, shape_yx[1] + step, step)
    pts = np.stack(np.meshgrid(gy + c[0], gx + c[2], indexing='ij'), -1).reshape(-1, 2).astype(float)
    v = R.z_shifts_at(pts, zs[None], mo['centers'])[0].reshape(len(gy), len(gx))
    return ndimage.zoom(v, (len(gy) * step / len(gy), len(gx) * step / len(gx)), order=1)[:shape_yx[0], :shape_yx[1]]


def block_z_field(ref_d, mov_xy_d, block=32, stride=16, max_dz=4.0, step=0.25, smooth=3):
    """Dense z shift (y, x): per block, the subplane dz maximizing the NCC of the DoG block of the xy-warped volume
    shifted in z (mov(z + dz)) with the reference block; median-filtered over blocks, bilinear upsampled."""
    nz, ny, nx = ref_d.shape
    cand = np.arange(-max_dz, max_dz + step / 2, step)
    zs = np.arange(nz, dtype=np.float32)
    shifted = []
    for dz in cand:
        src = np.clip(zs + dz, 0, nz - 1); z0 = np.minimum(np.floor(src).astype(int), nz - 2); f = (src - z0)[:, None, None]
        shifted.append((1 - f) * mov_xy_d[z0] + f * mov_xy_d[z0 + 1])
    zc = slice(int(max_dz), nz - int(max_dz))
    ys = list(range(0, ny - block + 1, stride)); xs = list(range(0, nx - block + 1, stride))
    out = np.zeros((len(ys), len(xs)), np.float32)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            a = ref_d[zc, y:y + block, x:x + block].ravel(); a = a - a.mean()
            if a.std() == 0: continue
            best, bz = -2, 0.0
            for c, sh in zip(cand, shifted):
                b = sh[zc, y:y + block, x:x + block].ravel(); b = b - b.mean()
                den = np.sqrt((a * a).sum() * (b * b).sum())
                r = (a * b).sum() / den if den > 0 else -1
                if r > best - 1e-9 and (r > best + 1e-4 or abs(c) < abs(bz)):
                    best, bz = r, c
            out[i, j] = bz
    out = ndimage.median_filter(out, smooth)
    cy = np.array(ys) + block / 2; cx = np.array(xs) + block / 2
    from scipy.interpolate import RegularGridInterpolator
    it = RegularGridInterpolator((cy, cx), out, bounds_error=False, fill_value=None)
    gy, gx = np.meshgrid(np.arange(ny), np.arange(nx), indexing='ij')
    return it(np.stack([np.clip(gy, cy[0], cy[-1]), np.clip(gx, cx[0], cx[-1])], -1)).astype(np.float32)


def residuals(ref_d, mov_d, peaks):
    from skimage.registration import phase_cross_correlation
    res = []
    for z, y, x in peaks:
        a = ref_d[z - 4:z + 4, y - 12:y + 12, x - 12:x + 12]
        b = mov_d[z - 4:z + 4, y - 12:y + 12, x - 12:x + 12]
        if a.std() == 0 or b.std() == 0:
            continue
        s = phase_cross_correlation(a, b, upsample_factor=4, normalization=None, return_error=False)
        s = s[0] if isinstance(s, tuple) else s
        res.append(s)
    return np.array(res)


def placement(vol, masks, flow3):
    """Placement ratio of every mask moved rigidly by the mean flow over its voxels (rounded)."""
    from skimage.measure import regionprops
    bg = np.percentile(vol, 5)
    M = 20
    volp = np.pad(vol, ((6, 6), (M, M), (M, M)), constant_values=bg)
    st = np.ones((1, 5, 5), bool)
    out = []
    for p in regionprops(masks):
        cc = p.coords
        s = flow3[:, cc[:, 0], cc[:, 1], cc[:, 2]].mean(1)
        cc = cc + np.round(s).astype(int) + np.array([6, M, M])
        ok = np.all((cc >= 0) & (cc < volp.shape), axis=1)
        if ok.mean() < 0.7:
            out.append(np.nan)
            continue
        cc = cc[ok]
        lo = np.maximum(cc.min(0) - 4, 0)
        hi = np.minimum(cc.max(0) + 5, volp.shape)
        box = volp[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        mk = np.zeros(box.shape, bool)
        mk[tuple((cc - lo).T)] = True
        ring = ndimage.binary_dilation(mk, st) & ~mk
        out.append((box[mk].mean() - bg) / (box[ring].mean() - bg))
    return np.array(out)


def main():
    global NAME
    NAME = sys.argv[1]
    methods = sys.argv[2].split(',')
    n_w = np.load(HERE / f'wm3d_{NAME}.npy', mmap_mode='r').shape[0]
    eval_ks = [int(k) for k in np.linspace(20, n_w - 1, 6).round()]
    ref = load_wm(0)
    ref_d = R.dog_filter(ref)
    noise = 1.4826 * np.median(np.abs(ref_d - np.median(ref_d)))
    from skimage.feature import peak_local_max
    pk = peak_local_max(ref_d, min_distance=4, threshold_abs=8 * noise, exclude_border=(4, 16, 16))
    masks = crop(np.load(HERE / f'masks0_{NAME}.npy'), CFG[NAME]['crop'])
    print(f'{NAME}: {len(pk)} 3D peaks, {len(np.unique(masks)) - 1} masks; eval windows {eval_ks} '
          f'(volumes {[k * W for k in eval_ks]})', flush=True)
    rows = []
    vol0 = ref
    r0 = placement(vol0, masks, np.zeros((3,) + vol0.shape, np.float32))
    print(f'  placement at window 0: median {np.nanmedian(r0):.2f}, good {np.nanmean(r0 >= 1.2):.2f}', flush=True)
    for method in methods:
        t0 = time.time()
        if method.startswith('fb2d'):
            var = 'norm' if method.endswith('norm') else next((p for p in method.split('_') if p.startswith('anchor') or p.startswith('step')), '')
            fl2, per_pair = flows_2d(NAME, eval_ks, var)
            flows = {}
            for k, f in fl2.items():
                if 'blockz' in method:
                    fxy = np.stack([np.zeros(ref.shape, np.float32), np.broadcast_to(f[..., 1], ref.shape), np.broadcast_to(f[..., 0], ref.shape)])
                    z = block_z_field(ref_d, R.dog_filter(warp3(load_wm(k), fxy)))
                    print(f'    window {k}: block z median {np.median(z):.2f}, p5 {np.percentile(z, 5):.2f}, p95 {np.percentile(z, 95):.2f}', flush=True)
                elif 'tilez' in method:
                    z = tile_z_field(NAME, k, f.shape[:2])
                else:
                    z = np.zeros(f.shape[:2], np.float32)
                flows[k] = np.stack([np.broadcast_to(z, ref.shape), np.broadcast_to(f[..., 1], ref.shape),
                                     np.broadcast_to(f[..., 0], ref.shape)]).astype(np.float32)
        elif method.startswith('slab'):
            # per-slab chained 2D flows on slab max projections of the 3D window means, per plane interpolated
            import cv2
            sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow')
            import wbfm.utils.segmentation.util.utils_reference_segmentation_flow as FF
            n_s = int(method[4:].split('_')[0])
            nz = ref.shape[0]
            th = int(round(2 * nz / (n_s + 1)))
            s0 = np.linspace(0, nz - th, n_s).round().astype(int)
            slabs = [(a, a + th) for a in s0]
            cz = np.array([(a + b - 1) / 2 for a, b in slabs])
            chains = [np.zeros((2,) + ref.shape[1:], np.float32) for _ in slabs]
            prev = None
            flows = {}
            for k in range(0, max(eval_ks) + 1):
                v = load_wm(k)
                cur = [FF.flow_input(v[a:b].max(0)) for a, b in slabs]
                if prev is not None:
                    for i in range(len(slabs)):
                        chains[i] = FF.compose_flows(chains[i], FF.farneback(prev[i], cur[i]))
                prev = cur
                if k in eval_ks:
                    ch = np.stack(chains)          # (n_s, 2, y, x)
                    fz = np.zeros((3,) + ref.shape, np.float32)
                    for z in range(nz):
                        i1 = int(np.clip(np.searchsorted(cz, z), 1, len(cz) - 1)); i0 = i1 - 1
                        a = float(np.clip((z - cz[i0]) / (cz[i1] - cz[i0]), 0, 1))
                        fz[1:, z] = (1 - a) * ch[i0] + a * ch[i1]
                    if 'blockz' in method:
                        fz[0] = block_z_field(ref_d, R.dog_filter(warp3(v, fz)))
                    flows[k] = fz
            per_pair = (time.time() - t0) / max(eval_ks)
            print(f'    slabs {slabs}', flush=True)
        elif method == 'tiles_saved':
            mo = np.load(Path(CFG[NAME]['proj']) / '1-segmentation/reference_segmentation/motion.npz')
            s_full, _ = R.fill_tile_shifts(mo['shifts'], mo['quality'], mo['centers'], mo['active'])
            c = CFG[NAME]['crop']
            flows, per_pair = {}, 0.0
            for k in eval_ks:
                st = np.nanmean(s_full[k * W:(k + 1) * W], 0)
                d = R.dense_shift_field(st, mo['centers'], np.ones(len(st), bool), (512, 512))[:, c[0]:c[1], c[2]:c[3]]
                z = tile_z_field(NAME, k, d.shape[1:])
                flows[k] = np.stack([np.broadcast_to(z, ref.shape), np.broadcast_to(d[0], ref.shape),
                                     np.broadcast_to(d[1], ref.shape)]).astype(np.float32)
        else:
            flows, chain, times = {}, None, []
            with ProcessPoolExecutor(int(os.environ.get('NW', 22))) as ex:
                for k, f, dt in ex.map(pair_flow, [(method, k) for k in range(1, max(eval_ks) + 1)]):
                    chain = compose(chain, f)
                    times.append(dt)
                    if k in eval_ks:
                        flows[k] = chain.copy()
            per_pair = float(np.mean(times))
        total = time.time() - t0
        if os.environ.get('SAVE_FLOWS'):
            np.savez(HERE / f'chained_{NAME}_{method}.npz', **{str(k): flows[k].astype(np.float16) for k in eval_ks})
        line = []
        for k in eval_ks:
            vol = load_wm(k)
            wd = R.dog_filter(warp3(vol, flows[k]))
            res = residuals(ref_d, wd, pk)
            xy = np.hypot(res[:, 1], res[:, 2])
            dz = np.abs(res[:, 0])
            pr = placement(vol, masks, flows[k])
            row = dict(name=NAME, method=method, window=k, volume=k * W, xy_med=np.median(xy),
                       xy_le2=np.mean(xy <= 2), z_med=np.median(dz), z_le1=np.mean(dz <= 1),
                       both=np.mean((xy <= 2) & (dz <= 1)), place_med=np.nanmedian(pr),
                       place_good=np.nanmean(pr >= 1.2), s_per_pair=per_pair, total_s=total)
            rows.append(row)
            line.append(f"{row['xy_med']:.1f}/{row['xy_le2']:.2f} z{row['z_med']:.1f}/{row['z_le1']:.2f} "
                        f"P{row['place_med']:.2f}/{row['place_good']:.2f}")
        print(f'{method:16s} {per_pair:.2f} s/pair, total {total:.0f} s | ' + ' | '.join(line), flush=True)
        import pandas as pd
        out = HERE / 'flow3d_results.csv'
        pd.DataFrame([r for r in rows if r['method'] == method]).to_csv(out, mode='a', header=not out.exists(),
                                                                         index=False)


if __name__ == '__main__':
    main()
