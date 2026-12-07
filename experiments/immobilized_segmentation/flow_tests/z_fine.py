"""Finer z model, offline: per volume and block (BS px, stride BS/2), the z shift of the xy-warped volume against the
template (the no-z rebuild ref_Z0.npy: the run's own z frame), sub-plane: correlation of the per-plane block profiles
(mean intensity, Gaussian sigma 1) over shifts -3..3 in 0.1 steps (linear interpolation of the profile), smoothed:
median over +-2 volumes, then median of the 3x3 neighbouring blocks. Then the reference rebuilt with that z field
(linear / nearest).   PYTHONPATH=flow2 python z_fine.py PROJECT RUN BS"""
import sys, warnings, os, time
from pathlib import Path
import numpy as np
from scipy import ndimage
warnings.simplefilter('ignore')
sys.path.insert(1, str(Path(__file__).parent))
from types import SimpleNamespace


def profiles_chunk(args):
    import numpy as np
    from scipy import ndimage
    import wbfm.utils.segmentation.util.utils_reference_segmentation_flow as F
    from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
    f, ts, start, flows, starts, window, slabs, offsets, BS, centers = args
    video = zarr_reader_folder_or_zipstore(f)
    out = []
    for i, t in enumerate(ts):
        vol = np.asarray(video[t]).astype(np.float32)
        fl = F.volume_flow(flows, starts, window, t - start).astype(np.float32)
        fl = F.plane_fields(fl, slabs, vol.shape[0]) + offsets[i][:, None, None]
        xy, _ = F.warp_volume(vol, fl, None)
        xy = ndimage.gaussian_filter(xy, (0, 1, 1))
        prof = np.stack([xy[:, int(cy - BS / 2):int(cy + BS / 2), int(cx - BS / 2):int(cx + BS / 2)].mean((1, 2)) for cy, cx in centers], 1)
        out.append(prof)   # (nz, n_blocks)
    return ts[0], np.stack(out)


def best_shift(p, tmpl, shifts):
    """per block: shift s maximizing corr(p(z + s), tmpl(z)) (p linearly interpolated)"""
    nz = len(tmpl)
    z = np.arange(nz)
    best = np.zeros(p.shape[1]); score = np.full(p.shape[1], -np.inf)
    for s in shifts:
        zz = np.clip(z + s, 0, nz - 1); z0 = np.minimum(np.floor(zz).astype(int), nz - 2); fr = (zz - z0)[:, None]
        q = (1 - fr) * p[z0] + fr * p[z0 + 1]
        a = q - q.mean(0); b = tmpl - tmpl.mean(0)
        c = (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0) + 1e-9)
        upd = c > score; best[upd] = s; score[upd] = c[upd]
    return best, score


def main():
    sys.path.insert(0, os.environ.get('REPO_PATH', '/home/charles/Current_work/repos/dlc_for_wbfm_flow2'))
    import yaml
    import wbfm.utils.segmentation.util.utils_reference_segmentation_flow as F
    from wbfm.utils.segmentation.util.utils_reference_segmentation import process_pool, TileGrid, fill_tile_shifts
    from blend_test import red_of
    P = Path(sys.argv[1]); k = int(sys.argv[2]); BS = int(sys.argv[3])
    d = P / '1-segmentation/reference_segmentation' / f'segment_{k:02d}'
    m = np.load(d / 'motion.npz'); fl = np.load(d / 'flow.npz')
    f = yaml.safe_load(open(P / 'dat/preprocessing_config.yaml'))['preprocessed_red_fname']
    if not os.path.exists(f):
        c = yaml.safe_load(open(P / 'project_config.yaml'))['subfolder_configs']['preprocessing'].strip()
        f = str(Path(c).parent / Path(f).name)
    red = red_of(P); nz, ny, nx = red.shape[1:]
    start, end = int(m['start']), int(m['end']); n_t = end - start
    step = int(fl['step']); window = int(fl['window']); starts = fl['window_starts']; slabs = [tuple(s) for s in fl['slabs']]
    sf = fl['slab_flows']
    flows = np.stack([np.stack([np.stack([ndimage.zoom(sf[w, s, c].astype(np.float32), step, order=1)[:ny, :nx] for c in range(2)])
                                for s in range(sf.shape[1])]) for w in range(sf.shape[0])]).astype(np.float16)
    tmpl_vol = ndimage.gaussian_filter(np.load(d / 'ref_Z0.npy'), (0, 1, 1))
    cy = np.arange(BS // 2, ny - BS // 2 + 1, BS // 2); cx = np.arange(BS // 2, nx - BS // 2 + 1, BS // 2)
    centers = np.array([(y, x) for y in cy for x in cx], float)
    tmpl = np.stack([tmpl_vol[:, int(y - BS / 2):int(y + BS / 2), int(x - BS / 2):int(x + BS / 2)].mean((1, 2)) for y, x in centers], 1)
    sig = tmpl.max(0) > np.percentile(tmpl.max(0), 40)
    t0 = time.time()
    chunks = [list(range(a, min(a + 25, end))) for a in range(start, end, 25)]
    args = []
    for ts in chunks:
        sl = F._window_slice(starts, window, ts[0] - start, ts[-1] + 1 - start)
        args.append((f, ts, start, flows[sl], np.asarray(starts)[sl], window, slabs, m['global_offsets'][ts[0] - start:ts[-1] + 1 - start], BS, centers))
    with process_pool(6, cv2_n_threads=1) as ex:
        res = sorted(ex.map(profiles_chunk, args), key=lambda r: r[0])
    prof = np.concatenate([r[1] for r in res])   # (n_t, nz, n_blocks)
    print('profiles %.0f s' % (time.time() - t0), flush=True)
    shifts = np.round(np.arange(-3, 3.01, 0.1), 2)
    z = np.zeros((n_t, len(centers)), np.float32); q = np.zeros_like(z)
    # temporal smoothing of the profiles (+-2 volumes) before matching
    prof_s = ndimage.uniform_filter1d(prof, 5, axis=0, mode='nearest')
    for t in range(n_t):
        z[t], q[t] = best_shift(prof_s[t], tmpl, shifts)
    z[:, ~sig] = 0
    # spatial median of the 3x3 neighbouring blocks
    zg = z.reshape(n_t, len(cy), len(cx))
    zg = ndimage.median_filter(zg, size=(1, 3, 3))
    z = zg.reshape(n_t, -1)
    a = np.abs(z[:, sig])
    print('fine z (block %d px): median |dz| %.2f, p90 %.2f, max %.2f; corr median %.3f' % (BS, np.median(a), np.percentile(a, 90), a.max(), np.median(q[:, sig])), flush=True)
    np.savez(d / f'z_fine_{BS}.npz', z=z, centers=centers, q=q, sig=sig)
    # rebuild with that z field: grid of the fine blocks (all usable)
    tiles = [(int(y - BS / 2), int(y + BS / 2), int(x - BS / 2), int(x + BS / 2)) for y, x in centers]
    g = SimpleNamespace(tiles=tiles, centers=centers)
    use = np.ones((n_t, len(centers)), bool)
    _, q_full = fill_tile_shifts(m['shifts'], m['quality'], m['centers'], m['active'])
    for interp in os.environ.get('INTERP', 'linear,nearest').split(','):
        mean, _, _, _ = F.build_registered_reference_flow(f, start, end, flows, starts, window, m['global_offsets'], g, use,
                                                          z_tile_shifts=z, n_workers=6, chunk=50, slabs=slabs, z_interp=interp)
        mean = np.nan_to_num(mean, nan=float(np.nanmedian(mean)))
        np.save(d / f'ref_zfine{BS}_{interp}.npy', mean.astype(np.float32)); print('saved', interp, flush=True)


if __name__ == '__main__':
    main()
