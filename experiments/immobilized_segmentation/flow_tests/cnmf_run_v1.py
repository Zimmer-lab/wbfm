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
    video_fname, ts, start, sflows, step, slabs, offsets, z_shifts, centers, idx = args
    video = zarr_reader_folder_or_zipstore(video_fname)
    out = np.empty((len(ts), len(idx[0])), np.float32)
    grid = None
    for i, t in enumerate(ts):
        vol = np.asarray(video[t]).astype(np.float32)
        nz, ny, nx = vol.shape
        if grid is None:
            grid = F._grid((ny, nx))
        f = sflows[i].astype(np.float32)                      # (n_slabs, 2, y/step, x/step)
        f = ndimage.zoom(f, (1, 1, step, step), order=1)[:, :, :ny, :nx] * 1.0
        f = F.plane_fields(f, [tuple(s) for s in slabs], nz) + offsets[i][None, :, None, None]
        zf = F.dense_z_field(z_shifts[i], centers, (ny, nx))
        w, _ = F.warp_volume(vol, f, zf, grid, z_interp='linear')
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
    ts = np.arange(start, end)
    chunks = np.array_split(np.arange(len(ts)), max(1, n_workers * 2))
    args = [(video, ts[c], start, sf[c], step, slabs, mo['global_offsets'][c], mo['z_shifts'][c], mo['centers'], idx)
            for c in chunks if len(c)]
    with process_pool(n_workers, cv2_n_threads=1) as ex:
        parts = list(ex.map(_warp_chunk, args))
    return np.concatenate(parts), start, end


def hals(Y, A, C, b, f, support, n_iter=10, update_A=True):
    """(b is fixed in space: only its time course f is fitted.)"""
    """Y (T, V) ~ C.T-weighted A: Y = C^T A^T + f b^T, all non-negative; A (V, K) restricted to support (V, K) bool."""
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
    st = ndimage.generate_binary_structure(3, 1)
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
    Y = np.nan_to_num(Y)
    # positions (z, row, col) of the masks: centroid
    pos = np.array([np.array(np.nonzero(masks == l)).mean(1) for l in labels])
    sums = Y @ inmask.astype(np.float32)                       # (T, K)
    # seeds: reference image inside each dilated mask; background = neuropil: per voxel the 10th percentile in time
    # outside all masks, inside a mask the median of that over its ring (dilated support minus all masks)
    rv = ref[idx]
    A0 = np.where(support, rv[:, None], 0).astype(np.float32)
    A0 = np.where(inmask | support, A0, 0)
    A0 /= np.maximum(np.linalg.norm(A0, axis=0), 1e-9)
    p10 = np.percentile(Y, 10, axis=0).astype(np.float32)
    anymask = inmask.any(1)
    b0 = np.where(anymask, 0, p10).astype(np.float32)
    for j in range(K):
        ring = support[:, j] & ~anymask
        val = np.median(p10[ring]) if ring.any() else np.percentile(p10, 5)
        sel = inmask[:, j]
        b0[sel] = np.maximum(b0[sel], val)
    f0 = np.ones(len(Y), np.float32)
    C0 = np.maximum(np.linalg.lstsq(A0, (Y - np.outer(f0, b0)).T, rcond=None)[0], 0).astype(np.float32)
    Yt = Y.astype(np.float32)
    _, Cd, _, _ = hals(Yt, A0.copy(), C0.copy(), b0.copy(), f0.copy(), support, n_iter=15, update_A=False)
    Ac, Cc, bc, fc = hals(Yt, A0.copy(), C0.copy(), b0.copy(), f0.copy(), support, n_iter=15, update_A=True)
    # footprint diagnostics: centroid shift (px, xy) and mass outside the original mask
    co = np.array(idx).T.astype(np.float32)                   # (V, 3)
    def cen(A):
        w = A / np.maximum(A.sum(0), 1e-9)
        return w.T @ co
    shift = np.linalg.norm((cen(Ac) - cen(np.where(inmask, A0, 0)))[:, 1:], axis=1)
    outside = 1 - (Ac * inmask).sum(0) / np.maximum(Ac.sum(0), 1e-9)
    agree = lambda X: np.array([np.corrcoef(X[:, j], sums[:, j])[0, 1] for j in range(K)])
    res = {}
    for name, Tr in (('sum', sums), ('demix', Cd.T), ('cnmf', Cc.T)):
        res[name] = (xtalk(Tr, pos, 8, 12)[0], xtalk(Tr, pos, 15, 30)[0])
    print(f"  near / far crosstalk: sum {res['sum']}, demix {res['demix']}, cnmf {res['cnmf']}  "
          f"(pairs near {xtalk(sums, pos, 8, 12)[1]})")
    print(f"  cnmf footprints: centroid shift median {np.median(shift):.2f} px, p90 {np.percentile(shift, 90):.2f}; "
          f"mass outside the mask median {np.median(outside):.2f}, p90 {np.percentile(outside, 90):.2f}")
    print(f"  r(trace, sum) median: demix {np.nanmedian(agree(Cd.T)):.3f}, cnmf {np.nanmedian(agree(Cc.T)):.3f}; "
          f"p10 demix {np.nanpercentile(agree(Cd.T), 10):.3f}, cnmf {np.nanpercentile(agree(Cc.T), 10):.3f}", flush=True)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / f'{P.name[:45]}_run{k}.npz', labels=labels, pos=pos, sums=sums, demix=Cd.T, cnmf=Cc.T,
                        bg_f=fc, shift=shift, outside=outside, start=start, end=end, xtalk=str(res))


if __name__ == '__main__':
    main()
