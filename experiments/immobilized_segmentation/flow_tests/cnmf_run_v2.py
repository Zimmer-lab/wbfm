"""Seeded demixing / CNMF in the registered frame of one segment run (flow motion model), vs the mask sums.

    python cnmf_run.py PROJECT_DIR RUN_INDEX [N_WORKERS]     (PYTHONPATH = a wbfm checkout; spawn workers: no -I)

The run's volumes are warped into its reference frame exactly as the reference is built (slab flows + jump offset in
xy, dense tile z field, linear z), but only the voxels of the neurons' supports are kept: the masks of
masks_ref_shared.npy dilated by DIL_XY px in xy and DIL_Z planes in z. Three trace sets on the same voxels:
  sum    mask sums (as step 4, in the registered frame)
  demix  fixed footprints A0 = ref_mean inside each dilated mask (normalised); C by HALS with one background term b f
  cnmf   footprints refined by HALS within their dilated support (and the background), alternating with C
Writes flow_tests/cnmf/<project>_run<k>.npz (traces, positions, footprint diagnostics) and prints near / far
crosstalk (as compare_variants: high-passed correlation of neighbours 8-12 px vs 15-30 px, <= 1 plane), how far the
refined footprints move (centroid shift, fraction of their mass outside the original mask), and the agreement of each
neuron's demixed / CNMF trace with its sum."""
import sys, os, time
from pathlib import Path
import numpy as np
from scipy import ndimage

DIL_XY, DIL_Z = 2, 1
OUT = Path(__file__).parent / 'cnmf'


def _warp_chunk(args):
    import zarr  # noqa: F401
    from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
    from wbfm.utils.segmentation.util import utils_reference_segmentation_flow as F
    from wbfm.utils.segmentation.util.utils_reference_segmentation import z_shifts_at
    video_fname, ts, start, sflows, step, slabs, offsets, z_shifts, centers, idx, z_interp = args
    video = zarr_reader_folder_or_zipstore(video_fname)
    out = np.empty((len(ts), len(idx[0])), np.float32)
    grid = None
    for i, t in enumerate(ts):
        vol = np.asarray(video[t]).astype(np.float32)
        nz, ny, nx = vol.shape
        if grid is None:
            grid = F._grid((ny, nx))
            # the saved fields are samples at pixels 0, step, 2 step, ...: read them at pixel / step
            cy, cx = np.meshgrid(np.arange(ny, dtype=np.float32) / step, np.arange(nx, dtype=np.float32) / step,
                                 indexing='ij')
            zs = 16
            gy, gx = np.arange(0, ny + zs, zs), np.arange(0, nx + zs, zs)
            zpts = np.stack(np.meshgrid(gy, gx, indexing='ij'), -1).reshape(-1, 2).astype(np.float64)
            zy, zx = np.meshgrid(np.arange(ny, dtype=np.float32) / zs, np.arange(nx, dtype=np.float32) / zs,
                                 indexing='ij')
        s = sflows[i].astype(np.float32)                      # (n_slabs, 2, y/step, x/step)
        f = np.stack([np.stack([ndimage.map_coordinates(s[a, c], [cy, cx], order=1, mode='nearest') for c in range(2)])
                      for a in range(len(s))])
        f = F.plane_fields(f, [tuple(v) for v in slabs], nz) + offsets[i][None, :, None, None]
        zc = z_shifts_at(zpts, z_shifts[i][None], centers)[0].reshape(len(gy), len(gx))
        zf = ndimage.map_coordinates(zc.astype(np.float32), [zy, zx], order=1, mode='nearest')
        w, valid = F.warp_volume(vol, f, zf, grid, z_interp=z_interp)
        w = np.where(valid, w, np.nan)                        # sampled outside the volume: left out (as the reference)
        out[i] = w[idx]
    return out


def registered_voxels(P, k, idx, n_workers):
    import yaml
    from wbfm.utils.segmentation.util.utils_reference_segmentation import process_pool
    rd = P / '1-segmentation/reference_segmentation' / f'segment_{k:02d}'
    mo, fl = np.load(rd / 'motion.npz'), np.load(rd / 'flow.npz')
    start, end = int(mo['start']), int(mo['end'])
    pre = yaml.safe_load(open(P / 'dat/preprocessing_config.yaml'))
    video = pre['preprocessed_red_fname']
    assert int(fl['window']) == 1 and len(fl['window_starts']) == end - start, 'expects per-volume (adaptive) flows'
    sf, step, slabs = fl['slab_flows'], int(fl['step']), fl['slabs']
    import json
    rp = rd / 'run_params.json'
    z_interp = 'linear'
    if rp.exists():
        z_interp = json.load(open(rp))['params'].get('flow_z_interp', "'linear'").strip("'") or 'linear'
    ts = np.arange(start, end)
    chunks = np.array_split(np.arange(len(ts)), max(1, n_workers * 2))
    args = [(video, ts[c], start, sf[c], step, slabs, mo['global_offsets'][c], mo['z_shifts'][c], mo['centers'], idx,
             z_interp) for c in chunks if len(c)]
    with process_pool(n_workers, cv2_n_threads=1) as ex:
        parts = list(ex.map(_warp_chunk, args))
    return np.concatenate(parts), start, end


def hals(Y, A, C, b, f, support, n_iter=10, update_A=True):
    """Y (T, V) ~ C^T A^T + f b^T, all non-negative; A (V, K) restricted to support (V, K) bool; b fixed in space
    (only its time course f is fitted)."""
    M = np.concatenate([A, b[:, None]], 1)                    # (V, K+1)
    S = np.concatenate([support, np.ones((len(b), 1), bool)], 1)
    Ct = np.concatenate([C, f[None]], 0)                      # (K+1, T)
    K1 = M.shape[1]
    for it in range(n_iter):
        U = M.T @ Y.T                                         # (K+1, T)
        V = M.T @ M
        for j in range(K1):
            if V[j, j] > 0:
                Ct[j] = np.maximum(Ct[j] + (U[j] - V[j] @ Ct) / V[j, j], 0)
        if update_A:
            W = Y.T @ Ct.T                                    # (V, K+1)
            Q = Ct @ Ct.T
            for j in range(K1 - 1):
                if Q[j, j] > 0:
                    M[:, j] = np.where(S[:, j], np.maximum(M[:, j] + (W[:, j] - M @ Q[:, j]) / Q[j, j], 0), 0)
            nrm = np.linalg.norm(M[:, :-1], axis=0)           # keep footprints at unit norm (scale into C)
            nrm[nrm == 0] = 1
            M[:, :-1] /= nrm
            Ct[:-1] *= nrm[:, None]
    return M[:, :-1], Ct[:-1], M[:, -1], Ct[-1]


def xtalk(Tr, pos, lo, hi):
    import pandas as pd
    D = pd.DataFrame(Tr)
    H = D - D.rolling(31, center=True, min_periods=5).median()
    C = H.corr(min_periods=100).values
    dxy = np.hypot(pos[:, 1:2] - pos[None, :, 1], pos[:, 2:3] - pos[None, :, 2])
    dz = np.abs(pos[:, :1] - pos[None, :, 0])
    iu = np.triu_indices(len(pos), 1)
    sel = (dxy[iu] >= lo) & (dxy[iu] < hi) & (dz[iu] <= 1)
    c = C[iu[0][sel], iu[1][sel]]
    c = c[np.isfinite(c)]
    return round(float(np.median(c)), 3), int(sel.sum())


def main():
    P, k = Path(sys.argv[1]), int(sys.argv[2])
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    rd = P / '1-segmentation/reference_segmentation' / f'segment_{k:02d}'
    masks = np.load(rd / 'masks_ref_shared.npy')
    ref = np.nan_to_num(np.load(rd / 'ref_mean.npy').astype(np.float32))
    labels = np.unique(masks)
    labels = labels[labels > 0]
    sup_all = np.zeros(masks.shape, bool)
    dil = {}
    for l in labels:
        m = masks == l
        d = ndimage.binary_dilation(m, structure=np.ones((2 * DIL_Z + 1, 1, 1), bool))
        d = ndimage.binary_dilation(d, structure=np.ones((1, 2 * DIL_XY + 1, 2 * DIL_XY + 1), bool))
        dil[l] = d
        sup_all |= d
    idx = np.nonzero(sup_all)
    lin = np.ravel_multi_index(idx, masks.shape)
    pos_of = {v: i for i, v in enumerate(lin)}
    V, K = len(lin), len(labels)
    support = np.zeros((V, K), bool)
    inmask = np.zeros((V, K), bool)
    for j, l in enumerate(labels):
        support[[pos_of[v] for v in np.ravel_multi_index(np.nonzero(dil[l]), masks.shape)], j] = True
        inmask[[pos_of[v] for v in np.ravel_multi_index(np.nonzero(masks == l), masks.shape)], j] = True
    t0 = time.time()
    Y, start, end = registered_voxels(P, k, idx, n_workers)
    print(f'{P.name[:45]} run {k} ({start}-{end}): {K} neurons, {V} voxels, registered in {time.time() - t0:.0f} s',
          flush=True)
    # voxels sampled outside the volume (NaN): their own temporal median (neutral); report how many
    bad = np.isnan(Y)
    print(f'  voxel-volumes outside the volume: {bad.mean():.4f}', flush=True)
    if bad.any():
        Y = np.where(bad, np.nanmedian(Y, axis=0)[None], Y)
    Y = np.nan_to_num(Y).astype(np.float32)
    rv = ref[idx]
    print(f'  check: r(mean of the registered voxels, reference) = {np.corrcoef(Y.mean(0), rv)[0, 1]:.4f}', flush=True)
    pos = np.array([np.array(np.nonzero(masks == l)).mean(1) for l in labels])    # (z, row, col) centroids
    sums = Y @ inmask.astype(np.float32)                       # (T, K)
    anymask = inmask.any(1)
    # background = neuropil: per voxel the 10th percentile in time outside all masks; inside a mask the median of that
    # over its ring (dilated support minus all masks)
    p10 = np.percentile(Y, 10, axis=0).astype(np.float32)
    b0 = np.where(anymask, 0, p10).astype(np.float32)
    ringval = np.empty(K, np.float32)
    for j in range(K):
        ring = support[:, j] & ~anymask
        ringval[j] = np.median(p10[ring]) if ring.any() else np.percentile(p10, 5)
        b0[inmask[:, j]] = np.maximum(b0[inmask[:, j]], ringval[j])
    # seeds: reference minus the local background, inside the own mask only; refinement support: the dilated mask
    # without the other neurons' masks (no competition for their voxels)
    A0 = np.where(inmask, np.maximum(rv[:, None] - ringval[None], 0), 0).astype(np.float32)
    A0 /= np.maximum(np.linalg.norm(A0, axis=0), 1e-9)
    support = support & ~(anymask[:, None] & ~inmask)
    f0 = np.ones(len(Y), np.float32)
    C0 = np.maximum(np.linalg.lstsq(A0, (Y - np.outer(f0, b0)).T, rcond=None)[0], 0).astype(np.float32)
    _, Cd, _, _ = hals(Y, A0.copy(), C0.copy(), b0.copy(), f0.copy(), support, n_iter=15, update_A=False)
    Ac, Cc, bc, fc = hals(Y, A0.copy(), C0.copy(), b0.copy(), f0.copy(), support, n_iter=15, update_A=True)
    # footprint diagnostics against the seeds: centroid shift (px, xy) and mass outside the original mask
    co = np.array(idx).T.astype(np.float32)                   # (V, 3)
    def cen(A):
        w = A / np.maximum(A.sum(0), 1e-9)
        return w.T @ co
    outside = lambda A: 1 - (A * inmask).sum(0) / np.maximum(A.sum(0), 1e-9)
    shift = np.linalg.norm((cen(Ac) - cen(A0))[:, 1:], axis=1)
    out_c = outside(Ac)
    def hp(X):
        import pandas as pd
        D = pd.DataFrame(X)
        return (D - D.rolling(31, center=True, min_periods=5).median()).values
    def agree(X):
        H, S = hp(X), hp(sums)
        return np.array([np.corrcoef(H[:, j], S[:, j])[0, 1] for j in range(K)])
    def no_common(X):
        # remove the field-wide common signal: regress each neuron's high-passed, normalised trace on their mean
        H = hp(X / np.maximum(np.nanmedian(X, 0), 1e-9))
        g = np.nanmean(H, 1)
        g = g - np.nanmean(g)
        beta = np.nansum(H * g[:, None], 0) / max(np.nansum(g * g), 1e-12)
        return H - g[:, None] * beta[None]
    res = {}
    for name, Tr in (('sum', sums), ('demix', Cd.T), ('cnmf', Cc.T)):
        res[name] = (xtalk(Tr, pos, 8, 12)[0], xtalk(Tr, pos, 15, 30)[0],
                     xtalk(no_common(Tr), pos, 8, 12)[0], xtalk(no_common(Tr), pos, 15, 30)[0])
    print(f"  crosstalk near / far, then without the common signal near / far ({xtalk(sums, pos, 8, 12)[1]} near pairs):")
    for name in res:
        print(f"    {name:6s} {res[name]}")
    print(f"  cnmf footprints vs seeds: centroid shift median {np.median(shift):.2f} px, p90 {np.percentile(shift, 90):.2f};"
          f" mass outside the mask median {np.median(out_c):.2f} (seed {np.median(outside(A0)):.2f}), p90 "
          f"{np.percentile(out_c, 90):.2f}")
    ad, ac = agree(Cd.T), agree(Cc.T)
    print(f"  r(high-passed trace, high-passed sum) median: demix {np.nanmedian(ad):.3f}, cnmf {np.nanmedian(ac):.3f}; "
          f"p10 demix {np.nanpercentile(ad, 10):.3f}, cnmf {np.nanpercentile(ac, 10):.3f}", flush=True)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / f'{P.name[:45]}_run{k}.npz', labels=labels, pos=pos, sums=sums, demix=Cd.T, cnmf=Cc.T,
                        bg_f=fc, shift=shift, outside=out_c, start=start, end=end, xtalk=str(res))


if __name__ == '__main__':
    main()
