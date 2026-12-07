"""Seeded demixing / CNMF in the registered frame of one segment run (flow motion model), vs the mask sums.

    python cnmf_run.py PROJECT_DIR RUN_INDEX [N_WORKERS]     (PYTHONPATH = a wbfm checkout; spawn workers: no -I)

The run's volumes are warped into its reference frame as the reference is built (slab flows + jump offset in xy,
tile z field, z_interp of the run), from the saved fields (float16, every 4th px, read at pixel / 4; the z field read
at the right pixels, which the saved ref_mean of runs before cb580ca5 did not), but only the voxels of the neurons'
supports are kept: the masks of masks_ref_shared.npy dilated by DIL_XY px in xy and DIL_Z planes in z. A dark level
(the reference's 1st percentile) is subtracted first. Three trace sets on the same voxels:
  sum    mask sums (as step 4, in the registered frame)
  demix  fixed footprints A0 = (reference - own neuropil level) inside the own mask (normalised; masks do not overlap,
         so this is a core-weighted mask sum minus a field-wide background, not demixing of neighbours); C by HALS with one
         background term b f (b fixed in space: the neuron's ring level in its mask, the reference in the rings; f its
         time course), fitted on the mask and ring voxels only (not the 2 px rims, which hold the neurons' own blur)
  cnmf   footprints refined by HALS within the dilated mask minus the other neurons' masks, alternating with C
Trace frames where > 10% of a neuron's mask was sampled outside the volume are NaN in all three sets. Neighbour
excess with 90% intervals from a bootstrap over neurons, method differences paired.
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
    if not os.path.exists(video):          # as placement_check2.video_of: the video next to the preprocessing config
        c = yaml.safe_load(open(P / 'project_config.yaml'))['subfolder_configs']['preprocessing'].strip()
        video = str(Path(c).parent / Path(video).name)
    assert os.path.exists(video), video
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
    Y2 = float(np.sum(Y.astype(np.float64) ** 2))
    obj = []
    for it in range(n_iter):
        U = M.T @ Y.T                                         # (K+1, T)
        V = M.T @ M
        for j in range(K1):
            if V[j, j] > 0:
                Ct[j] = np.maximum(Ct[j] + (U[j] - V[j] @ Ct) / V[j, j], 0)
        # ||Y - Ct^T M^T||^2 after the temporal step (M unchanged in it)
        C64 = Ct.astype(np.float64)
        obj.append(Y2 - 2 * float(np.sum(C64 * U.astype(np.float64))) + float(np.sum(V.astype(np.float64) * (C64 @ C64.T))))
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
    rel = abs(obj[-1] - obj[-2]) / max(abs(obj[-1]), 1e-12) if len(obj) > 1 else np.nan
    return M[:, :-1], Ct[:-1], M[:, -1], Ct[-1], (obj[-1] / max(Y2, 1e-12), rel)


def use_gpu():
    """CNMF_DEVICE=cpu forces the numpy path; otherwise the GPU when torch sees one."""
    if os.environ.get('CNMF_DEVICE', 'auto') == 'cpu':
        return False
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def hals_gpu(Y, A, C, b, f, support, n_iter=10, update_A=True):
    """hals on the GPU (torch, float32 as the numpy version; the objective in float64): the same Gauss-Seidel updates
    in the same order. Returns numpy arrays."""
    import torch
    dev = torch.device('cuda')
    Yg = torch.from_numpy(np.ascontiguousarray(Y, dtype=np.float32)).to(dev)
    M = torch.from_numpy(np.concatenate([A, b[:, None]], 1).astype(np.float32)).to(dev)
    S = torch.from_numpy(np.concatenate([support, np.ones((len(b), 1), bool)], 1)).to(dev)
    Ct = torch.from_numpy(np.concatenate([C, f[None]], 0).astype(np.float32)).to(dev)
    K1 = M.shape[1]
    Y2 = float(torch.sum(Yg.double() ** 2))
    obj = []
    zero = torch.zeros((), device=dev)
    for it in range(n_iter):
        U = M.T @ Yg.T
        V = M.T @ M
        Vd = V.diagonal().cpu().numpy()
        for j in range(K1):
            if Vd[j] > 0:
                Ct[j] = torch.clamp(Ct[j] + (U[j] - V[j] @ Ct) / V[j, j], min=0)
        C64 = Ct.double()
        obj.append(Y2 - 2 * float(torch.sum(C64 * U.double())) + float(torch.sum(V.double() * (C64 @ C64.T))))
        if update_A:
            W = Yg.T @ Ct.T
            Q = Ct @ Ct.T
            Qd = Q.diagonal().cpu().numpy()
            for j in range(K1 - 1):
                if Qd[j] > 0:
                    M[:, j] = torch.where(S[:, j], torch.clamp(M[:, j] + (W[:, j] - M @ Q[:, j]) / Q[j, j], min=0), zero)
            nrm = torch.linalg.norm(M[:, :-1], dim=0)
            nrm[nrm == 0] = 1
            M[:, :-1] /= nrm
            Ct[:-1] *= nrm[:, None]
    rel = abs(obj[-1] - obj[-2]) / max(abs(obj[-1]), 1e-12) if len(obj) > 1 else np.nan
    Mn, Cn = M.cpu().numpy(), Ct.cpu().numpy()
    del Yg, M, S, Ct
    torch.cuda.empty_cache()
    return Mn[:, :-1], Cn[:-1], Mn[:, -1], Cn[-1], (obj[-1] / max(Y2, 1e-12), rel)


def init_traces(A, Y, f, b):
    """Non-negative initial traces: least squares of (Y - f b^T) on the footprints, clipped at 0 (numpy lstsq on the CPU;
    on the GPU the normal equations in float64, the same solution for the full-rank and the zero columns here)."""
    if not use_gpu():
        return np.maximum(np.linalg.lstsq(A, (Y - np.outer(f, b)).T, rcond=None)[0], 0).astype(np.float32)
    import torch
    dev = torch.device('cuda')
    Ag = torch.from_numpy(np.ascontiguousarray(A, dtype=np.float32)).to(dev)
    R = (Ag.T @ torch.from_numpy(np.ascontiguousarray(Y, dtype=np.float32)).to(dev).T).double()
    R -= (Ag.T.double() @ torch.from_numpy(b.astype(np.float64)).to(dev))[:, None] * \
        torch.from_numpy(f.astype(np.float64)).to(dev)[None]
    G = (Ag.T @ Ag).double()
    diag = G.diagonal()
    G = G + torch.diag(torch.where(diag > 0, torch.zeros_like(diag), torch.ones_like(diag)))   # zero columns -> 0
    out = torch.clamp(torch.linalg.solve(G, R), min=0).float().cpu().numpy()
    del Ag, R, G
    torch.cuda.empty_cache()
    return out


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


def pairs(pos, lo, hi):
    dxy = np.hypot(pos[:, 1:2] - pos[None, :, 1], pos[:, 2:3] - pos[None, :, 2])
    dz = np.abs(pos[:, :1] - pos[None, :, 0])
    iu = np.triu_indices(len(pos), 1)
    sel = (dxy[iu] >= lo) & (dxy[iu] < hi) & (dz[iu] <= 1)
    return iu[0][sel], iu[1][sel]


def wmedian(x, w):
    # weighted median, interpolated at the half-weight crossing (equal weights: np.median)
    o = np.argsort(x)
    x, w = x[o], w[o].astype(float)
    keep = w > 0
    x, w = x[keep], w[keep]
    c = np.cumsum(w) - 0.5 * w
    return float(np.interp(0.5 * w.sum(), c, x))


def excess_boot(H_by_method, pos, n_boot=2000, seed=0):
    """Neighbour excess = median corr of near pairs (8-12 px) - median of far pairs (15-30 px), <= 1 plane, of traces
    that are already high-passed with the common signal removed (no second high-pass). 90% intervals from a bootstrap
    over NEURONS (a pair weighted by how often both its neurons were drawn), the method differences vs 'sum' paired on
    the same draws."""
    import pandas as pd
    C = {m: pd.DataFrame(H).corr(min_periods=100).values for m, H in H_by_method.items()}
    ni, nj = pairs(pos, 8, 12)
    fi, fj = pairs(pos, 15, 30)
    ok_n = np.all([np.isfinite(C[m][ni, nj]) for m in C], 0)
    ok_f = np.all([np.isfinite(C[m][fi, fj]) for m in C], 0)
    ni, nj, fi, fj = ni[ok_n], nj[ok_n], fi[ok_f], fj[ok_f]
    def ex(m, w_n, w_f):
        return wmedian(C[m][ni, nj], w_n) - wmedian(C[m][fi, fj], w_f)
    point = {m: ex(m, np.ones(len(ni)), np.ones(len(fi))) for m in C}
    rng = np.random.default_rng(seed)
    K = len(pos)
    draws = {m: [] for m in C}
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
        w_n, w_f = cnt[ni] * cnt[nj], cnt[fi] * cnt[fj]
        if w_n.sum() == 0 or w_f.sum() == 0:
            continue
        for m in C:
            draws[m].append(ex(m, w_n, w_f))
    out = {}
    for m in C:
        d = np.array(draws[m])
        out[m] = (round(point[m], 3), np.round(np.percentile(d, [5, 95]), 3).tolist())
        if m != 'sum':
            dd = d - np.array(draws['sum'])
            out[m + ' - sum'] = (round(point[m] - point['sum'], 3), np.round(np.percentile(dd, [5, 95]), 3).tolist())
    return out, len(ni), len(fi), len(np.unique(np.r_[ni, nj]))


def main():
    P, k = Path(sys.argv[1]), int(sys.argv[2])
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    rd = P / '1-segmentation/reference_segmentation' / f'segment_{k:02d}'
    masks = np.load(rd / 'masks_ref_shared.npy')
    ref = np.nan_to_num(np.load(rd / 'ref_mean.npy').astype(np.float32))
    labels = np.unique(masks)
    labels = labels[labels > 0]
    sup_all = np.zeros(masks.shape, bool)
    dil, rings = {}, {}
    allm = ndimage.binary_dilation(masks > 0, structure=np.ones((1, 5, 5), bool))     # all masks + 2 px
    # per neuron, in its bounding box padded by the largest dilation (6 px in xy, DIL_Z planes); the same results as
    # dilating the whole volume (binary_dilation's border is False: the box pad covers the reach, or meets the volume
    # edge where the whole-volume dilation stops too)
    boxes = ndimage.find_objects(masks)
    pad = np.array([DIL_Z, 6, 6])
    own, mk = {}, {}
    for l in labels:
        sl = boxes[l - 1]
        lo = np.maximum([s.start for s in sl] - pad, 0)
        hi = np.minimum([s.stop for s in sl] + pad, masks.shape)
        bx = tuple(slice(a, b) for a, b in zip(lo, hi))
        m = masks[bx] == l
        d = ndimage.binary_dilation(m, structure=np.ones((2 * DIL_Z + 1, 1, 1), bool))
        d = ndimage.binary_dilation(d, structure=np.ones((1, 2 * DIL_XY + 1, 2 * DIL_XY + 1), bool))
        # neuropil ring: same planes, 3 - 6 px (Chebyshev) outside the mask, outside all masks + 2 px
        r6 = ndimage.binary_dilation(m, structure=np.ones((1, 13, 13), bool))
        r3 = ndimage.binary_dilation(m, structure=np.ones((1, 7, 7), bool))
        r = r6 & ~r3 & ~allm[bx]
        own[l] = (lo, d, m, r)
        sup_all[bx] |= d | r
    idx = np.nonzero(sup_all)
    lin = np.ravel_multi_index(idx, masks.shape)
    V, K = len(lin), len(labels)

    def vox(lo, b):
        return np.searchsorted(lin, np.ravel_multi_index(tuple(c + o for c, o in zip(np.nonzero(b), lo)), masks.shape))
    support = np.zeros((V, K), bool)
    inmask = np.zeros((V, K), bool)
    inring = np.zeros((V, K), bool)
    for j, l in enumerate(labels):
        lo, d, m, r = own[l]
        support[vox(lo, d), j] = True
        inmask[vox(lo, m), j] = True
        inring[vox(lo, r), j] = True
    t0 = time.time()
    Y, start, end = registered_voxels(P, k, idx, n_workers)
    print(f'{P.name[:45]} run {k} ({start}-{end}): {K} neurons, {V} voxels, registered in {time.time() - t0:.0f} s',
          flush=True)
    # voxels sampled outside the volume (NaN): their own temporal median (neutral); trace frames where > 10% of a
    # neuron's mask was filled are NaN in all three trace sets
    bad = np.isnan(Y)
    print(f'  voxel-volumes outside the volume: {bad.mean():.4f}', flush=True)
    filled = (bad.astype(np.float32) @ inmask.astype(np.float32)) / np.maximum(inmask.sum(0), 1)[None]   # (T, K)
    drop = filled > 0.1
    if bad.any():
        Y = np.where(bad, np.nanmedian(Y, axis=0)[None], Y)
        Y = np.where(np.isnan(Y), np.nanmedian(Y), Y)       # voxels never inside the volume
    Y = Y.astype(np.float32)
    # dark level: the reference's 1st percentile over the whole volume
    dark = float(np.nanpercentile(ref[ref > 0], 1))
    print(f'  registered voxel-volumes below the dark level: {(Y < dark).mean():.4f}', flush=True)
    Y -= dark
    refd = ref - dark
    rv = refd[idx]
    # registration check: the mean of the registered voxels should match the reference best at zero shift
    ym = Y.mean(0)
    sc = {}
    for d in [(0, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0)]:
        ii = tuple(np.clip(idx[a] + d[a], 0, masks.shape[a] - 1) for a in range(3))
        sc[d] = round(float(np.corrcoef(ym, refd[ii])[0, 1]), 4)
    print(f'  dark level {dark:.1f}; check r(registered mean, reference shifted by (dz, dy, dx)): {sc}; '
          f'frames dropped {drop.mean():.4f}', flush=True)
    pos = np.array(ndimage.center_of_mass(np.ones(masks.shape, np.float32), masks, labels))  # (z, row, col) centroids
    sums = Y @ inmask.astype(np.float32)                       # (T, K)
    anymask = inmask.any(1)
    anyring = inring.any(1)
    rim = support.any(1) & ~anymask                            # within 2 px / 1 plane of a mask: own blur + neuropil
    # neuropil level per neuron: 25th percentile of its ring in the reference
    fallback = np.percentile(rv[~inmask.any(1)], 25)
    ringval = np.array([np.percentile(rv[inring[:, j]], 25) if inring[:, j].sum() >= 10 else fallback
                        for j in range(K)], np.float32)
    # background b (fixed in space; f its time course, ~1): ring voxels their own reference level; mask voxels the
    # neuron's own ring level; rim voxels the lowest ring level of the neurons around them
    b0 = np.full(V, np.inf, np.float32)
    for j in range(K):
        b0[support[:, j] & rim] = np.minimum(b0[support[:, j] & rim], ringval[j])
    for j in range(K):
        b0[inmask[:, j]] = ringval[j]
    b0[anyring & ~anymask & ~rim] = rv[anyring & ~anymask & ~rim]
    b0 = np.maximum(np.where(np.isfinite(b0), b0, 0), 0).astype(np.float32)
    # seeds: reference minus the own neuropil level, inside the own mask; cnmf support: the dilated mask without the
    # other neurons' masks
    A0 = np.where(inmask, np.maximum(rv[:, None] - ringval[None], 0), 0).astype(np.float32)
    empty = np.linalg.norm(A0, axis=0) == 0
    A0 /= np.maximum(np.linalg.norm(A0, axis=0), 1e-9)
    support = support & ~(anymask[:, None] & ~inmask)
    f0 = np.ones(len(Y), np.float32)
    # demix: footprints only in the masks, so the rim voxels (the neurons' own blur, which only b f could explain) are
    # left out of its fit: masks + neuropil rings
    rows = anymask | (anyring & ~rim)
    Yr, A0r, b0r = Y[:, rows], A0[rows], b0[rows]
    fit = hals_gpu if use_gpu() else hals
    print(f'  fitting on the {"GPU" if use_gpu() else "CPU"}', flush=True)
    C0 = init_traces(A0r, Yr, f0, b0r)
    _, Cd, _, fd, cvd = fit(Yr, A0r.copy(), C0.copy(), b0r.copy(), f0.copy(), support[rows], n_iter=15,
                              update_A=False)
    C0c = init_traces(A0, Y, f0, b0)
    Ac, Cc, bc, fc, cvc = fit(Y, A0.copy(), C0c, b0.copy(), f0.copy(), support, n_iter=15, update_A=True)
    print(f'  {int(empty.sum())} neurons with an empty seed; background f: demix {np.percentile(fd, [5, 50, 95]).round(3)}'
          f', cnmf {np.percentile(fc, [5, 50, 95]).round(3)}; C clipped to 0: demix {(Cd <= 0).mean():.4f}, cnmf '
          f'{(Cc <= 0).mean():.4f}; relative residual / last change: demix {cvd[0]:.4f} / {cvd[1]:.1e}, cnmf '
          f'{cvc[0]:.4f} / {cvc[1]:.1e}', flush=True)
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
    def no_common(H):
        # remove the field-wide common signal from high-passed traces (scaled to unit std): regress on their mean
        H = H / np.maximum(np.nanstd(H, 0), 1e-9)
        g = np.nanmean(H, 1)
        g = g - np.nanmean(g)
        fin = np.isfinite(H)
        beta = np.nansum(H * g[:, None], 0) / np.maximum(np.sum(np.where(fin, (g * g)[:, None], 0), 0), 1e-12)
        return H - g[:, None] * beta[None]
    sums, Dm, Cm = [np.where(drop, np.nan, X) for X in (sums, Cd.T, Cc.T)]
    # neurons usable in all three sets: a seed, and a high-passed trace that is not constant
    Hs = {m: hp(X) for m, X in (('sum', sums), ('demix', Dm), ('cnmf', Cm))}
    use = ~empty & np.all([np.nanstd(H, 0) > 1e-9 for H in Hs.values()], 0)
    print(f'  neurons used: {int(use.sum())} of {K}', flush=True)
    def raw_x(H, lo, hi):
        import pandas as pd
        C = pd.DataFrame(H[:, use]).corr(min_periods=100).values
        i, j = pairs(pos[use], lo, hi)
        c = C[i, j]
        return round(float(np.nanmedian(c)), 3)
    print('  crosstalk near / far (high-passed): ' + ', '.join(
        f"{m} {raw_x(H, 8, 12)} / {raw_x(H, 15, 30)}" for m, H in Hs.items()))
    ex, n_near, n_far, n_neur = excess_boot({m: no_common(H[:, use]) for m, H in Hs.items()}, pos[use])
    print(f'  neighbour excess without the common signal, 90% CI by neuron bootstrap ({n_near} near pairs of {n_neur} '
          f'neurons, {n_far} far pairs):')
    for m, v in ex.items():
        print(f'    {m:12s} {v}')
    print(f"  cnmf footprints vs seeds: centroid shift median {np.median(shift[use]):.2f} px, p90 "
          f"{np.percentile(shift[use], 90):.2f}; mass outside the mask median {np.median(out_c[use]):.2f} (the seed "
          f"image over the dilated support: "
          f"{np.median(outside(np.where(support, np.maximum(rv[:, None] - ringval[None], 0), 0))[use]):.2f})")
    def agree(H):
        out = np.full(K, np.nan)
        for j in np.nonzero(use)[0]:
            ok = np.isfinite(H[:, j]) & np.isfinite(Hs['sum'][:, j])
            if ok.sum() > 50:
                out[j] = np.corrcoef(H[ok, j], Hs['sum'][ok, j])[0, 1]
        return out
    ad, ac = agree(Hs['demix']), agree(Hs['cnmf'])
    print(f"  r(high-passed trace, high-passed sum) median: demix {np.nanmedian(ad):.3f}, cnmf {np.nanmedian(ac):.3f}; "
          f"p10 demix {np.nanpercentile(ad, 10):.3f}, cnmf {np.nanpercentile(ac, 10):.3f}", flush=True)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / f'{P.name[:45]}_run{k}.npz', labels=labels, pos=pos, sums=sums, demix=Dm, cnmf=Cm,
                        use=use, bg_f_demix=fd, bg_f_cnmf=fc, shift=shift, outside=out_c, start=start, end=end,
                        dark=dark, ringval=ringval, excess=str(ex), version=5)

if __name__ == '__main__':
    main()
