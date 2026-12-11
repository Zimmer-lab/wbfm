"""
CNMF-style demixing of neuron traces from a motion-corrected movie, with the spatial footprints initialised from
segmentation masks. Optional: not part of the default pipeline (step 4 sums the voxels of each mask).

Model, on the voxels near the neurons only (each mask dilated by dilate_xy px / dilate_z planes, plus a neuropil ring
around it), after subtracting a dark level:

    Y (T, V)  ~  C^T A^T  +  F^T B^T          all terms non-negative

    A (V, K)   footprints: seeded with (reference - the neuron's neuropil level) inside its mask, or the mask
               itself if there is no positive contrast, scaled to unit norm and refined
               (refine_footprints) only within its dilated mask minus the other neurons' masks
    C (K, T)   traces
    B (V, nb)  background shapes: component 0 is the neuropil level (the ring voxels their own reference level, the
               mask voxels their ring level capped at the mask's temporal baseline, the rim voxels around a mask the lowest ring
               level of the neurons there), fixed in space unless update_background; components 1.. (n_background > 1)
               start from the positive part of the leading singular vectors of the residual and are always refined
    F (nb, T)  background time courses

fitted by HALS (hierarchical alternating least squares; Cichocki & Phan 2009, as in CaImAn) from non-negative least
squares initial traces. With refine_footprints=False the footprints stay the seeds and only the mask and ring voxels
are fitted (the rims, which hold each neuron's own blur that only the background could explain, are left out): a
core-weighted mask sum minus a fitted background, not a demixing of neighbours. Masks may touch but should not
overlap much (a voxel in two masks is a seed of both).

The movie must already be in the frame of the masks (motion-corrected). For a reference-segmentation run,
registered_run_volumes warps the run's volumes into its reference frame with the saved motion (masks:
segment_XX/masks_ref_shared.npz). Voxels sampled outside the volume (NaN) are filled with their own temporal median,
and frames where more than max_outside_fraction of a neuron's mask was outside are NaN in its traces.

The fits run with numpy (float32) or, with device 'cuda' (or 'auto' and a GPU visible to torch), with torch: the same
updates in the same order (about 30x faster on a TITAN V; equal to the numpy results to ~1e-6). CNMF_DEVICE=cpu in the
environment forces numpy for device 'auto'.

Tested on (2026-12-06): every run of four 561 nm immobilized recordings (L24 worm6, dual worm5, worm3, worm12; flow
motion model, middle-anchored runs of 300 volumes, shared mask shapes), the registered movie of each run on the dilated
masks and rings. The mask sums carry neighbour crosstalk in the busy recordings (excess correlation of near pairs
8 - 12 px over far pairs 15 - 30 px, high-passed, common signal removed: 0.04 - 0.11), but neither the fixed-footprint
fit nor CNMF reduced it (differences to the sums within +-0.04, every 90% interval including 0): there it is not optical
spill-over between masks but shared placement error, which sub-pixel placement in step 4 removes instead. Kept for
other data (denser labelling, more blur, footprints that overlap).
"""
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple, Union

import numpy as np
from scipy import ndimage


@dataclass
class MaskSupports:
    """
    The voxels of the model and which neuron they belong to. voxels: (z, y, x) index arrays of V voxels (all dilated
    masks and rings, in C order); support / in_mask / in_ring: (V, K) bool, the dilated mask (before removing the other
    neurons' masks), the mask, the neuropil ring of each neuron.
    """
    shape: Tuple[int, int, int]
    labels: np.ndarray
    voxels: Tuple[np.ndarray, np.ndarray, np.ndarray]
    support: np.ndarray
    in_mask: np.ndarray
    in_ring: np.ndarray


@dataclass
class CNMFResult:
    """
    traces (T, K): C; mask_sums (T, K): the dark-subtracted sums over each mask (as step 4 in the same frame); both NaN
    where `dropped` (T, K), including a varying ROI fitted entirely to zero. footprints (V, K) and background (V, nb) over supports.voxels; background_traces (T, nb).
    residual: ||Y - fit||^2 / ||Y||^2 after the last iteration; last_change: relative change of the objective in it.
    """
    labels: np.ndarray
    traces: np.ndarray
    mask_sums: np.ndarray
    footprints: np.ndarray
    background: np.ndarray
    background_traces: np.ndarray
    dropped: np.ndarray
    supports: MaskSupports
    dark_level: float
    device: str
    residual: float
    last_change: float

    def footprint_volume(self, j: int) -> np.ndarray:
        """Footprint of neuron j (column, not label) as a volume."""
        out = np.zeros(self.supports.shape, np.float32)
        out[self.supports.voxels] = self.footprints[:, j]
        return out


def _neuron_masks(masks):
    """(labels, shape, [(lo, bool mask in its bounding box)]) from a label volume (Z, Y, X) or per-neuron masks
    (K, Z, Y, X) / a list of K boolean volumes (labels 1..K)."""
    if isinstance(masks, (list, tuple)) or np.asarray(masks).ndim == 4:
        out, labels = [], []
        for k, m in enumerate(masks):
            m = np.asarray(m, dtype=bool)
            sl = ndimage.find_objects(m.astype(np.uint8))
            if not sl:
                raise ValueError(f"Mask {k} is empty")
            out.append((np.array([s.start for s in sl[0]]), m[sl[0]]))
            labels.append(k + 1)
        return np.array(labels), tuple(np.asarray(masks[0]).shape), out
    masks = np.asarray(masks)
    if masks.ndim != 3:
        raise ValueError(f"masks must be a label volume (Z, Y, X) or per-neuron masks (K, Z, Y, X), not {masks.shape}")
    labels = np.unique(masks)
    labels = labels[labels > 0]
    boxes = ndimage.find_objects(masks)
    out = [(np.array([s.start for s in boxes[lab - 1]]), masks[boxes[lab - 1]] == lab) for lab in labels]
    return labels, masks.shape, out


def prepare_mask_supports(masks, dilate_xy: int = 2, dilate_z: int = 1, ring: Tuple[int, int] = (3, 6),
                          ring_exclusion: int = 2) -> MaskSupports:
    """
    Voxels of the model (see MaskSupports) from a label volume or per-neuron masks (see _neuron_masks). Per neuron:
    its mask dilated by dilate_z planes, then dilate_xy px (Chebyshev) in xy; its neuropil ring: the same planes,
    between ring[0] and ring[1] px (Chebyshev) of the mask (exclusive / inclusive) and farther than ring_exclusion px
    from every mask. Each neuron is processed in its bounding box padded by the largest reach (same result as dilating
    the whole volume, which took > 10 min per run on 200 neurons).
    """
    labels, shape, neurons = _neuron_masks(masks)
    anymask = np.zeros(shape, bool)
    for lo, m in neurons:
        anymask[tuple(slice(a, a + n) for a, n in zip(lo, m.shape))] |= m
    near_any = ndimage.binary_dilation(anymask, structure=np.ones((1, 2 * ring_exclusion + 1, 2 * ring_exclusion + 1),
                                                                   bool))
    pad = np.array([dilate_z, max(dilate_xy, ring[1]), max(dilate_xy, ring[1])])
    sq = lambda r: np.ones((1, 2 * r + 1, 2 * r + 1), bool)
    union = np.zeros(shape, bool)
    parts = []
    for lo, m in neurons:
        a = np.maximum(lo - pad, 0)
        b = np.minimum(lo + np.array(m.shape) + pad, shape)
        box = tuple(slice(i, j) for i, j in zip(a, b))
        mb = np.zeros(b - a, bool)
        mb[tuple(slice(i - j, i - j + n) for i, j, n in zip(lo, a, m.shape))] = m
        d = ndimage.binary_dilation(mb, structure=np.ones((2 * dilate_z + 1, 1, 1), bool)) if dilate_z else mb
        d = ndimage.binary_dilation(d, structure=sq(dilate_xy)) if dilate_xy else d
        r = ndimage.binary_dilation(mb, structure=sq(ring[1])) & ~ndimage.binary_dilation(mb, structure=sq(ring[0]))
        r &= ~near_any[box]
        parts.append((a, d, mb, r))
        union[box] |= d | r
    voxels = np.nonzero(union)
    lin = np.ravel_multi_index(voxels, shape)
    V, K = len(lin), len(labels)
    support, in_mask, in_ring = (np.zeros((V, K), bool) for _ in range(3))

    def rows(a, b):
        return np.searchsorted(lin, np.ravel_multi_index(tuple(c + o for c, o in zip(np.nonzero(b), a)), shape))

    for j, (a, d, mb, r) in enumerate(parts):
        support[rows(a, d), j] = True
        in_mask[rows(a, mb), j] = True
        in_ring[rows(a, r), j] = True
    return MaskSupports(shape=tuple(shape), labels=labels, voxels=voxels, support=support, in_mask=in_mask,
                        in_ring=in_ring)


def resolve_device(device: str = 'auto') -> str:
    """'cpu' or 'cuda'. 'auto': $CNMF_DEVICE if set, else 'cuda' when torch sees a GPU."""
    if device == 'auto':
        device = os.environ.get('CNMF_DEVICE', 'auto')
    if device == 'auto':
        try:
            import torch
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        except ImportError:
            return 'cpu'
    if device not in ('cpu', 'cuda'):
        raise ValueError(f"device must be 'auto', 'cpu' or 'cuda', not {device!r}")
    return device


class _Ops:
    """The few array operations of the fits, for numpy (float32) or torch on the GPU."""

    def __init__(self, device: str):
        self.torch = device == 'cuda'
        if self.torch:
            import torch
            self.t = torch
            self.dev = torch.device('cuda')

    def put(self, x, dtype=np.float32):
        x = np.ascontiguousarray(x, dtype=dtype)
        return self.t.from_numpy(x).to(self.dev) if self.torch else x

    def get(self, x):
        return x.cpu().numpy() if self.torch else x

    def clamp0(self, x):
        return self.t.clamp(x, min=0) if self.torch else np.maximum(x, 0)

    def where0(self, cond, x):
        return self.t.where(cond, x, self.t.zeros((), device=self.dev)) if self.torch else np.where(cond, x, 0)

    def f64(self, x):
        return x.double() if self.torch else x.astype(np.float64)

    def total(self, x) -> float:
        return float(self.t.sum(x) if self.torch else np.sum(x))

    def col_norms(self, x):
        return self.t.linalg.norm(x, dim=0) if self.torch else np.linalg.norm(x, axis=0)

    def free(self):
        if self.torch:
            self.t.cuda.empty_cache()


def init_traces(A: np.ndarray, Y: np.ndarray, F: np.ndarray, B: np.ndarray, device: str = 'cpu') -> np.ndarray:
    """
    Non-negative initial traces (K, T): least squares of (Y - F^T B^T) on the footprints A (V, K), clipped at 0.
    numpy: lstsq; torch: the normal equations in float64 (the same solution for full-rank footprints; zero footprints
    give 0 traces in both).
    """
    if device == 'cpu':
        return np.maximum(np.linalg.lstsq(A, (Y - F.T @ B.T).T, rcond=None)[0], 0).astype(np.float32)
    ops = _Ops(device)
    t = ops.t
    Ag = ops.put(A)
    R = (Ag.T @ ops.put(Y).T).double()
    R -= (Ag.T.double() @ ops.put(B, np.float64)) @ ops.put(F, np.float64)
    G = (Ag.T @ Ag).double()
    diag = G.diagonal()
    G = G + t.diag(t.where(diag > 0, t.zeros_like(diag), t.ones_like(diag)))
    out = ops.get(t.clamp(t.linalg.solve(G, R), min=0).float())
    del Ag, R, G
    ops.free()
    return out


def hals(Y: np.ndarray, A: np.ndarray, C: np.ndarray, B: np.ndarray, F: np.ndarray, support: np.ndarray,
         n_iter: int = 15, update_footprints: bool = True, update_background=False, device: str = 'cpu'):
    """
    HALS for Y (T, V) ~ C^T A^T + F^T B^T (all non-negative): per iteration the traces C (K, T) and background time
    courses F (nb, T) (one Gauss-Seidel sweep), then, if update_footprints, the footprints A (V, K) within support
    (V, K) and rescaled to unit norm (the scale goes into C), then the background shapes B (V, nb) whose
    update_background (bool, or one bool per component) is True.
    Returns A, C, B, F (numpy) and (residual ||Y - fit||^2 / ||Y||^2, relative change of that objective in the last
    iteration), evaluated after both updates.
    """
    K, nb = A.shape[1], B.shape[1]
    upd_b = np.broadcast_to(np.asarray(update_background, bool), (nb,))
    ops = _Ops(device)
    Yg = ops.put(Y)
    M = ops.put(np.concatenate([A, B], 1))                                  # (V, K + nb)
    S = ops.put(np.concatenate([support, np.ones((len(B), nb), bool)], 1), bool)
    Ct = ops.put(np.concatenate([C, F], 0))                                 # (K + nb, T)
    Y2 = ops.total(ops.f64(Yg) ** 2)
    obj = []
    for _ in range(n_iter):
        U = M.T @ Yg.T
        V = M.T @ M
        Vd = ops.get(V.diagonal()) if ops.torch else np.diagonal(V)
        for j in range(K + nb):
            if Vd[j] > 0:
                Ct[j] = ops.clamp0(Ct[j] + (U[j] - V[j] @ Ct) / V[j, j])
        cols = (list(range(K)) if update_footprints else []) + [K + i for i in range(nb) if upd_b[i]]
        if cols:
            W = Yg.T @ Ct.T
            Q = Ct @ Ct.T
            Qd = ops.get(Q.diagonal()) if ops.torch else np.diagonal(Q)
            for j in cols:
                if Qd[j] > 0:
                    new = ops.clamp0(M[:, j] + (W[:, j] - M @ Q[:, j]) / Q[j, j])
                    M[:, j] = ops.where0(S[:, j], new) if j < K else new
            # W and Q describe the current temporal factors. Evaluate after updating M;
            # the subsequent rescaling preserves the fitted movie.
            M64 = ops.f64(M)
            loss = Y2 - 2 * ops.total(M64 * ops.f64(W)) + ops.total((M64.T @ M64) * ops.f64(Q))
            if update_footprints:
                nrm = ops.col_norms(M[:, :K])
                nrm[nrm == 0] = 1
                M[:, :K] /= nrm
                Ct[:K] *= nrm[:, None]
        else:
            C64 = ops.f64(Ct)
            loss = Y2 - 2 * ops.total(C64 * ops.f64(U)) + ops.total(ops.f64(V) * (C64 @ C64.T))
        obj.append(max(0.0, loss))
    rel = abs(obj[-1] - obj[-2]) / max(abs(obj[-1]), 1e-12) if len(obj) > 1 else np.nan
    Mn, Cn = ops.get(M), ops.get(Ct)
    del Yg, M, S, Ct
    ops.free()
    return Mn[:, :K], Cn[:K], Mn[:, K:], Cn[K:], (obj[-1] / max(Y2, 1e-12), rel)


def _read_voxels(movie, voxels, shape):
    """(Y (T, V) float32 at the voxels, mean volume (NaN-ignoring)) from an array-like (T, Z, Y, X) read volume by
    volume, or an iterable of volumes."""
    vols = (movie[t] for t in range(movie.shape[0])) if hasattr(movie, 'shape') and len(movie.shape) == 4 else movie
    rows, acc, cnt = [], np.zeros(shape, np.float64), np.zeros(shape, np.int64)
    for v in vols:
        v = np.asarray(v, dtype=np.float32)
        if v.shape != tuple(shape):
            raise ValueError(f"Volume of shape {v.shape}, masks {tuple(shape)}")
        rows.append(v[voxels])
        fin = np.isfinite(v)
        acc += np.where(fin, v, 0)
        cnt += fin
    if not rows:
        raise ValueError("The movie has no volumes")
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.stack(rows), (acc / cnt).astype(np.float32)


def _background_init(R: np.ndarray, n: int, seed: int = 0):
    """n non-negative components (B (V, n), F (n, T)) of the residual R (T, V): the positive part of the leading
    singular vectors (sign chosen for the larger positive part), scaled by sqrt of the singular value (NNDSVD); a small
    random component where that is all 0."""
    if n == 0:
        return np.zeros((R.shape[1], 0), np.float32), np.zeros((0, R.shape[0]), np.float32)
    U, s, Vt = np.linalg.svd(np.maximum(R, 0).astype(np.float64), full_matrices=False)
    rng = np.random.default_rng(seed)
    B, F = np.zeros((R.shape[1], n)), np.zeros((n, R.shape[0]))
    for i in range(n):
        u, v = (U[:, i], Vt[i]) if i < len(s) else (np.zeros(R.shape[0]), np.zeros(R.shape[1]))
        if np.linalg.norm(np.maximum(-u, 0)) * np.linalg.norm(np.maximum(-v, 0)) > \
                np.linalg.norm(np.maximum(u, 0)) * np.linalg.norm(np.maximum(v, 0)):
            u, v = -u, -v
        sc = np.sqrt(s[i]) if i < len(s) else 0.0
        F[i], B[:, i] = np.maximum(u, 0) * sc, np.maximum(v, 0) * sc
        if not B[:, i].any() or not F[i].any():
            B[:, i], F[i] = rng.uniform(0, 1e-3, R.shape[1]), rng.uniform(0, 1e-3, R.shape[0])
    return B.astype(np.float32), F.astype(np.float32)


def cnmf_demix(movie, masks, reference: Optional[np.ndarray] = None, refine_footprints: bool = True,
               n_background: int = 1, update_background: bool = False, n_iter: int = 15, device: str = 'auto',
               dilate_xy: int = 2, dilate_z: int = 1, ring: Tuple[int, int] = (3, 6), ring_exclusion: int = 2,
               dark_level: Optional[float] = None, max_outside_fraction: float = 0.1,
               supports: Optional[MaskSupports] = None) -> CNMFResult:
    """
    Traces of the neurons in `masks` from a motion-corrected movie (see the module docstring for the model).

    movie: (T, Z, Y, X) array-like (numpy, zarr, dask; read one volume at a time) or an iterable of (Z, Y, X) volumes
        (e.g. registered_run_volumes), in the frame of the masks; NaN where a voxel was sampled outside the volume.
    masks: label volume (Z, Y, X) (labels > 0), or per-neuron boolean masks (K, Z, Y, X) or a list of K volumes.
    reference: image the footprints are seeded from (Z, Y, X); default: the mean of the movie.
    refine_footprints: True (CNMF): footprints refined within the dilated masks; False: fixed seed footprints, fitted
        on the mask and ring voxels only.
    n_background: background components (>= 1); update_background: also refine the shape of component 0. Extra
        components are best used with refine_footprints: with fixed footprints they can take up part of the neurons'
        signal (synthetic test: correlation with the true traces 0.94 - 0.98 instead of 0.98 - 0.99).
    n_iter: HALS iterations; device: 'auto', 'cpu' or 'cuda' (see resolve_device).
    dilate_xy, dilate_z, ring, ring_exclusion: see prepare_mask_supports (or pass supports already prepared).
    dark_level: subtracted from the movie and the reference; default: the 1st percentile of the reference's positive
        voxels (camera offset).
    max_outside_fraction: frames where more of a neuron's mask than this was outside the volume are NaN in its traces.
    """
    if n_background < 1:
        raise ValueError("n_background must be >= 1 (component 0 is the neuropil level)")
    device = resolve_device(device)
    sup = supports if supports is not None else prepare_mask_supports(masks, dilate_xy, dilate_z, ring, ring_exclusion)
    Y, mean = _read_voxels(movie, sup.voxels, sup.shape)
    ref = np.nan_to_num(mean if reference is None else np.asarray(reference, dtype=np.float32))
    in_mask, in_ring, support = sup.in_mask, sup.in_ring, sup.support
    K = len(sup.labels)
    # voxels sampled outside the volume: their own temporal median (neutral); frames where too much of a neuron's
    # mask was outside are dropped from its traces
    bad = np.isnan(Y)
    outside = (bad.astype(np.float32) @ in_mask.astype(np.float32)) / np.maximum(in_mask.sum(0), 1)[None]
    dropped = outside > max_outside_fraction
    if bad.any():
        with np.errstate(all='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                Y = np.where(bad, np.nanmedian(Y, axis=0)[None], Y)
                Y = np.where(np.isnan(Y), np.nanmedian(Y), Y)       # voxels never inside the volume
    Y = Y.astype(np.float32)
    if dark_level is None:
        dark_level = float(np.percentile(ref[ref > 0], 1)) if np.any(ref > 0) else 0.0
    Y -= np.float32(dark_level)
    rv = ref[sup.voxels] - np.float32(dark_level)
    sums = Y @ in_mask.astype(np.float32)

    anymask, anyring = in_mask.any(1), in_ring.any(1)
    rim = support.any(1) & ~anymask                 # within the dilation of a mask: its own blur and neuropil
    # neuropil level per neuron: 25th percentile of its ring in the reference
    fallback = float(np.percentile(rv[~anymask], 25)) if (~anymask).any() else 0.0
    ringval = np.array([np.percentile(rv[in_ring[:, j]], 25) if in_ring[:, j].sum() >= 10 else fallback
                        for j in range(K)], np.float32)
    # Background outside the masks follows the reference in the rings and the lowest adjacent ring in the rim.
    b0 = np.full(len(rv), np.inf, np.float32)
    for j in range(K):
        b0[support[:, j] & rim] = np.minimum(b0[support[:, j] & rim], ringval[j])
    for j in range(K):
        mask = in_mask[:, j]
        usable = ~dropped[:, j]
        if usable.any():
            # A bright ring can exceed even the neuron's peak. Bound its contribution by the ROI's own baseline.
            baseline = np.percentile(sums[usable, j], 10) / mask.sum()
            b0[mask] = np.minimum(b0[mask], min(ringval[j], baseline))
    b0[anyring & ~anymask & ~rim] = rv[anyring & ~anymask & ~rim]
    b0 = np.maximum(np.where(np.isfinite(b0), b0, 0), 0).astype(np.float32)
    # seeds: the reference minus the own neuropil level inside the own mask; support for the refinement: the dilated
    # mask without the other neurons' masks
    A0 = np.where(in_mask, np.maximum(rv[:, None] - ringval[None], 0), 0).astype(np.float32)
    # A zero footprint also gives a zero trace, so neither HALS update could recover a transient.
    empty = ~A0.any(axis=0)
    A0[:, empty] = in_mask[:, empty]
    A0 /= np.maximum(np.linalg.norm(A0, axis=0), 1e-9)
    support = support & ~(anymask[:, None] & ~in_mask)
    rows = slice(None) if refine_footprints else anymask | (anyring & ~rim)

    Yr, A0r = Y[:, rows], A0[rows]
    B0, F0 = b0[rows][:, None], np.ones((1, len(Y)), np.float32)
    C0 = init_traces(A0r, Yr, F0, B0, device=device)
    if n_background > 1:
        Bx, Fx = _background_init(Yr - C0.T @ A0r.T - F0.T @ B0.T, n_background - 1)
        B0, F0 = np.concatenate([B0, Bx], 1), np.concatenate([F0, Fx], 0)
    upd = [bool(update_background)] + [True] * (n_background - 1)
    A, C, Bf, F, (residual, last_change) = hals(Yr, A0r.copy(), C0, B0, F0, support[rows], n_iter=n_iter,
                                                update_footprints=refine_footprints, update_background=upd,
                                                device=device)
    footprints = A0.copy()
    footprints[rows] = A
    background = np.zeros((len(rv), n_background), np.float32)
    background[:, 0] = b0
    background[rows] = Bf
    for j in range(K):
        usable = ~dropped[:, j]
        if usable.any() and not C[j, usable].any() and np.ptp(sums[usable, j]) > 0:
            dropped[:, j] = True  # the fit missed all variation in the measured ROI
    nan_dropped = lambda X: np.where(dropped, np.nan, X)
    return CNMFResult(labels=sup.labels, traces=nan_dropped(C.T), mask_sums=nan_dropped(sums), footprints=footprints,
                      background=background, background_traces=F.T, dropped=dropped, supports=sup,
                      dark_level=float(dark_level), device=device, residual=float(residual),
                      last_change=float(last_change))


def registered_run_volumes(run_dir: Union[str, Path], video, z_interp: Optional[str] = None,
                           start: Optional[int] = None, end: Optional[int] = None) -> Iterable[np.ndarray]:
    """
    The volumes of one reference-segmentation run (run_reference_segmentation output folder, e.g.
    1-segmentation/reference_segmentation/segment_03), warped into the run's reference frame with its saved motion
    (flow model: flow.npz fields, every 4th px, read at pixel / 4; per-plane slab fields; the whole-field jump offset;
    the tile z field), as the reference was built. NaN where a pixel was sampled outside the volume (in z only with
    the run's flow_z_edge 'drop'). One volume at a
    time (serial). video: the preprocessed video (T, Z, Y, X) the run was made from. z_interp: as the run (default:
    its run_params.json, else 'linear'). With the masks of the run (masks_ref_shared.npz) this is the input of
    cnmf_demix. start and end restrict the absolute volume indices to read.
    """
    import json
    from wbfm.utils.segmentation.util import utils_reference_segmentation_flow as F
    run_dir = Path(run_dir)
    with np.load(run_dir / 'motion.npz') as mo, np.load(run_dir / 'flow.npz') as fl:
        run_start, run_end, step = int(mo['start']), int(mo['end']), int(fl['step'])
        legacy_motion = mo.get('motion_convention_version', 0) < 1
        n_t = None if legacy_motion else run_end - run_start
        slabs = [tuple(int(v) for v in s) for s in fl['slabs']] or None
        flows = fl['slab_flows'] if slabs else fl['window_flows']
        starts, window = fl['window_starts'], int(fl['window'])
        offsets, z_shifts, centers = mo['global_offsets'], mo['z_shifts'], mo['centers']
        if z_interp is None and 'flow_z_interp' in mo:
            z_interp = str(mo['flow_z_interp'])
        z_edge = str(mo['flow_z_edge']) if 'flow_z_edge' in mo else 'clamp'   # runs before 2026-12-07: clamp
    if z_interp is None:
        z_interp = 'linear'
        if (run_dir / 'run_params.json').exists():
            with open(run_dir / 'run_params.json') as fh:
                z_interp = json.load(fh)['params'].get('flow_z_interp', "'linear'")
            z_interp = z_interp.strip("'") or 'linear'
    grid = None
    for t in range(run_start if start is None else max(start, run_start), run_end if end is None else min(end, run_end)):
        i = t - run_start
        vol = np.asarray(video[t], dtype=np.float32)
        nz, ny, nx = vol.shape
        if grid is None:
            grid = F._grid((ny, nx))
        f = F.volume_flow(flows, starts, window, i, n_t).astype(np.float32)
        f = np.stack([np.stack([F.upsample_grid(c, step, (ny, nx)) for c in s]) for s in f.reshape(-1, 2, *f.shape[-2:])])
        f = F.plane_fields(f, slabs, nz) if slabs else f[0]
        f = f + offsets[i].astype(np.float32)[..., None, None]
        zf = F.dense_z_field(z_shifts[i], centers, (ny, nx))
        w, valid = F.warp_volume(vol, f, zf, grid, z_interp=z_interp, z_edge=z_edge, legacy_nearest=legacy_motion)
        yield np.where(valid, w, np.nan)
