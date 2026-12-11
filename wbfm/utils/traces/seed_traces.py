"""
Seed traces: per-volume brightness of every seed's footprint (seed_footprints.py), solved jointly with its
neighbours, stitched across the reference-segmentation runs.

Per run k: the run's footprints (seeds first, then its nuisance footprints; fixed shapes in the run's reference
frame) are the columns of F; every plane has a background a + b y + c x (B, free). Each volume of the run's window
is warped into the run's reference frame with step 1's motion (registered_run_volumes; voxels sampled outside the
volume take the run's mean image there) and solved:

    min ||y - F c - B g||^2,   c >= 0,  g free

B is projected out analytically (Q = F'F - F'B (B'B)^-1 B'F, q = F'y - F'B (B'B)^-1 B'y); then the unconstrained
Cholesky solve of Q c = q, and NNLS on the same system only if an amplitude came out negative (the same result).
The amplitude c_i(t) is in footprint-peak units; the level is c_i(t) x the mean of the brightest half of the
footprint box's voxels (values below 1e-3 counted as 0, as the scripts), about the background-free intensity. Because neighbours are solved jointly, light where their
footprints overlap is shared instead of counted twice, and every seed has a value in every volume.

Stitching (stitch_runs): consecutive runs overlap (each run's window is twice its range); each seed's run k is scaled
by the ratio of the medians of run k-1 (already scaled) and run k over their shared volumes, so the traces do not
jump at run switches; each volume is then taken from the run whose range contains it.

Ported from the experiment scripts of 2026-12-11 (segqc/rim/seedtrace3.py, stage 1; the stitching of
seedtrace_survival.py). Left out: the per-volume centre refinement (REFINE; it did not improve the traces).
"""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import nnls


@dataclass
class FootprintDesign:
    """The per-volume least-squares problem of one run, precomputed from its footprints (from_footprints)."""
    F: sp.csc_matrix              # (V, n) footprints, all of them (seeds first)
    FtB: np.ndarray               # (n, Z, 3) per footprint and plane: sums of S, S y, S x
    BtB_inv: np.ndarray           # (3, 3)
    Q: np.ndarray                 # (n, n) F'F with the plane backgrounds projected out
    chol: np.ndarray              # lower Cholesky factor of Q
    n_seed: int
    gids: np.ndarray              # (n_seed,) identities of the seeds
    top: np.ndarray               # (n,) mean of the brightest half of each footprint box (level = amplitude x top)
    shape: Tuple[int, int, int]
    yy: np.ndarray                # (H W,) normalised plane coordinates of the background
    xx: np.ndarray

    @classmethod
    def from_footprints(cls, footprints: dict, min_value: float = 1e-3) -> 'FootprintDesign':
        """footprints: one run of seed_footprints.track_seeds (or its footprints_kXX.npz): S, box, n_seed, gids, shape."""
        S = np.asarray(footprints['S'], dtype=np.float32)
        box = np.asarray(footprints['box'])
        Z, H, W = [int(v) for v in footprints['shape']]
        n, bz, by, bx = S.shape
        oz, oy, ox = np.meshgrid(np.arange(bz) - bz // 2, np.arange(by) - by // 2, np.arange(bx) - bx // 2,
                                 indexing='ij')
        rows, cols, vals = [], [], []
        for i in range(n):
            z, y, x = box[i, 0] + oz, box[i, 1] + oy, box[i, 2] + ox
            ok = (z >= 0) & (z < Z) & (y >= 0) & (y < H) & (x >= 0) & (x < W) & (S[i] > min_value)
            rows.append((z[ok] * H + y[ok]) * W + x[ok])
            cols.append(np.full(ok.sum(), i))
            vals.append(S[i][ok])
        F = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(Z * H * W, n))
        yy, xx = np.meshgrid((np.arange(H) - H / 2) / H, (np.arange(W) - W / 2) / W, indexing='ij')
        yy, xx = yy.ravel(), xx.ravel()
        Fc = F.tocoo()
        plane, pixel = Fc.row // (H * W), Fc.row % (H * W)
        FtB = np.zeros((n, Z, 3))
        for j, w in enumerate((np.ones_like(yy), yy, xx)):
            np.add.at(FtB, (Fc.col, plane, j), Fc.data * w[pixel])
        BtB = np.array([[H * W, yy.sum(), xx.sum()],
                        [yy.sum(), (yy * yy).sum(), (yy * xx).sum()],
                        [xx.sum(), (xx * yy).sum(), (xx * xx).sum()]])
        BtB_inv = np.linalg.inv(BtB)
        Q = (F.T @ F).toarray() - np.einsum('nzj,jk,mzk->nm', FtB, BtB_inv, FtB)
        Q += np.eye(n) * 1e-6 * np.mean(np.diag(Q))
        flat = np.where(S.reshape(n, -1) > min_value, S.reshape(n, -1), 0)
        top = np.array([np.sort(s)[len(s) // 2:].mean() if (s > 0).any() else 0.0 for s in flat])
        return cls(F=F, FtB=FtB, BtB_inv=BtB_inv, Q=Q, chol=cholesky(Q, lower=True), n_seed=int(footprints['n_seed']),
                   gids=np.asarray(footprints['gids']), top=top, shape=(Z, H, W), yy=yy, xx=xx)

    def solve(self, volume: np.ndarray) -> np.ndarray:
        """Amplitudes (n,) >= 0 of all footprints in one volume (in the run's reference frame, no NaN)."""
        Z = self.shape[0]
        y = np.asarray(volume, dtype=np.float64).ravel()
        v = y.reshape(Z, -1)
        Bty = np.stack([v.sum(1), v @ self.yy, v @ self.xx], 1)
        q = self.F.T @ y - np.einsum('nzj,jk,zk->n', self.FtB, self.BtB_inv, Bty)
        c = cho_solve((self.chol, True), q)
        if (c >= 0).all():
            return c
        b = solve_triangular(self.chol, q, lower=True)
        return nnls(self.chol.T, b, maxiter=50 * len(q))[0]


_WORKER = {}


def _init_worker(design, run_dir, videos, means):
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass
    _WORKER.update(design=design, run_dir=run_dir, videos=videos, means=means)


def _is_source(video) -> bool:
    """A video given by name (a path, or step 1's summed red + green source), opened in each worker."""
    from wbfm.utils.external.utils_zarr import SummedZarrVideos
    return isinstance(video, (str, Path, SummedZarrVideos))


def _open(video):
    if _is_source(video):
        from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
        return zarr_reader_folder_or_zipstore(str(video))
    return video


def _solve_chunk(bounds):
    """Warp and solve volumes [start, end) of the run for every channel: channel -> amplitudes (T, n)."""
    from wbfm.utils.traces.cnmf_demixing import registered_run_volumes
    start, end = bounds
    design, out = _WORKER['design'], {}
    for channel, video in _WORKER['videos'].items():
        mean = _WORKER['means'].get(channel)
        amps = []
        for vol in registered_run_volumes(_WORKER['run_dir'], _open(video), start=start, end=end):
            vol = vol.astype(np.float64).ravel()      # the means are flattened too
            bad = np.isnan(vol)
            if bad.any():
                if mean is not None:
                    vol[bad] = mean[bad]
                    bad = np.isnan(vol)
                vol[bad] = np.nanmean(vol) if (~bad).any() else 0.0
            amps.append(design.solve(vol))
        out[channel] = np.array(amps).reshape(-1, len(design.top))
    return out


def run_seed_amplitudes(run_dir: Union[str, Path], footprints: dict, videos: Dict[str, object],
                        means: Optional[Dict[str, np.ndarray]] = None, volumes: Optional[Tuple[int, int]] = None,
                        n_workers: int = 1, chunk: int = 6) -> dict:
    """
    Seed amplitudes and levels of one run in every volume of its window (or volumes = (start, end), absolute).
    run_dir: the run's step-1 folder (segment_XX); footprints: its footprints (seed_footprints); videos: channel ->
    preprocessed video (paths or summed sources are opened in each worker; array-likes are read serially); means: channel -> the run's
    mean image (fills voxels sampled outside the volume). Returns dict t (T,) volume indices, gids (n_seed,), and per
    channel amp_<channel>, level_<channel> (T, n_seed) float32.
    """
    run_dir = Path(run_dir)
    design = FootprintDesign.from_footprints(footprints)
    with np.load(run_dir / 'motion.npz') as mo:
        start, end = int(mo['start']), int(mo['end'])
    if volumes is not None:
        start, end = max(start, int(volumes[0])), min(end, int(volumes[1]))
    bounds = [(a, min(a + chunk, end)) for a in range(start, end, chunk)]
    means = {c: (None if m is None else np.asarray(m, dtype=np.float64).ravel()) for c, m in (means or {}).items()}
    init = (design, str(run_dir), videos, means)
    if n_workers > 1 and all(_is_source(v) for v in videos.values()):
        with ProcessPoolExecutor(n_workers, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=_init_worker, initargs=init) as ex:
            parts = list(ex.map(_solve_chunk, bounds))
    else:
        _init_worker(*init)
        try:
            parts = [_solve_chunk(b) for b in bounds]
        finally:
            _WORKER.clear()
    ns = design.n_seed
    out = dict(t=np.arange(start, end), gids=design.gids)
    for channel in videos:
        amps = np.concatenate([p[channel] for p in parts]) if parts else np.zeros((0, len(design.top)))
        out[f'amp_{channel}'] = amps[:, :ns].astype(np.float32)
        out[f'level_{channel}'] = (amps[:, :ns] * design.top[:ns]).astype(np.float32)
    return out


def stitch_runs(times: Sequence[np.ndarray], values: Sequence[np.ndarray], ranges: Sequence[Tuple[int, int]],
                n_volumes: int, min_overlap: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """
    One trace per seed from consecutive runs. times[k] (T_k,) volume indices of run k's values (T_k, n);
    ranges[k] = (start, end): the volumes run k supplies. Run k is scaled per seed by median(run k-1 scaled) /
    median(run k) over their shared volumes (if at least min_overlap and both medians > 0; else 1). Returns (traces
    (n_volumes, n) float, NaN where no run supplies a volume; factors (n_runs, n)).
    """
    n = values[0].shape[1]
    out = np.full((n_volumes, n), np.nan)
    factors = np.ones((len(values), n))
    prev = None
    for k, (t, v, (lo, hi)) in enumerate(zip(times, values, ranges)):
        t, v = np.asarray(t), np.asarray(v, dtype=float)
        if prev is not None:
            _, ia, ib = np.intersect1d(prev[0], t, return_indices=True)
            if len(ia) >= min_overlap:
                a, b = np.median(prev[1][ia], 0), np.median(v[ib], 0)
                factors[k] = np.where((a > 0) & (b > 0), a / np.where(b > 0, b, 1), 1.0)
        v = v * factors[k]
        prev = (t, v)
        sel = (t >= lo) & (t < hi) & (t < n_volumes)
        out[t[sel]] = v[sel]
    return out, factors
