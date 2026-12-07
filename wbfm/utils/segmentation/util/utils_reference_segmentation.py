"""
Reference-image segmentation with local (per-tile) motion correction and mask propagation, for (nearly)
immobilized recordings without a static reference channel. See docs/plan_immobilized_segmentation.md.

No tracking is used. The idea (run_reference_segmentation; details in docs/plan_immobilized_segmentation.md,
"State of the algorithm"):
    1. Motion map on z max projections: whole-field jumps are removed per volume (global_offsets_per_volume), then
       overlapping xy tiles are followed through 5-volume window means (track_tiles) on band-pass (DoG) filtered
       images, which is mostly insensitive to activity-driven brightness changes, with a match quality (normalized
       cross-correlation after the shift); per-volume residuals give twitch flags (refine_per_volume). Local z motion
       is followed per tile as one continuous path over the windows (track_tiles_z).
    2. Build a motion-corrected reference: each tile of each volume is read at its shifted (z, y, x) location and
       blended into the reference frame (piecewise rigid); poorly matched tiles (twitches, leaving the field of view)
       are skipped. There is no second pass against the corrected reference.
    3. Segment the reference once (StarDist; the brightest max_objects masks are kept).
    4. Per-mask shifts per window: a small search around the tile prediction against the reference patch.
    5. Propagate: every mask is moved rigidly into each volume by its window shifts interpolated in time (plus the
       whole-field jump offset, and the tile z shift at its centroid); masks whose local match quality is too low, or
       whose tile twitches, are left out of that volume, and moved masks that land on each other are resolved by an
       overlap check (place_masks_without_overlap). Labels are identical in all volumes, so the result is also a
       tracking.
    6. In the pipeline (segment_video_using_reference): the identity tracks become the final tracks, and tracklets
       (split where a mask is left out) plus their matches are written for the GUI and manual correction
       (write_reference_tracklets_using_config; utils/tracklets/utils_identity_tracklets.py).

Shift convention: s[t, tile] (z, y, x) such that volume_t(r + s) ~ reference(r) for r in the tile.
"""
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation

from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore


@dataclass
class TileGrid:
    shape: Tuple[int, int, int]  # (z, y, x) of the full volume
    size: int = 128
    stride: int = 64

    @property
    def tiles(self) -> List[Tuple[int, int, int, int]]:
        _, ny, nx = self.shape
        ys = list(range(0, max(ny - self.size, 0) + 1, self.stride))
        xs = list(range(0, max(nx - self.size, 0) + 1, self.stride))
        if ys[-1] + self.size < ny:
            ys.append(ny - self.size)
        if xs[-1] + self.size < nx:
            xs.append(nx - self.size)
        return [(y, y + self.size, x, x + self.size) for y in ys for x in xs]

    @property
    def centers(self) -> np.ndarray:
        return np.array([((y0 + y1) / 2, (x0 + x1) / 2) for y0, y1, x0, x1 in self.tiles])


def _worker_init(cv2_n_threads):
    if cv2_n_threads is not None:
        try:
            import cv2
            cv2.setNumThreads(int(cv2_n_threads))
        except ImportError:
            pass


def process_pool(n_workers: int, cv2_n_threads: Optional[int] = None) -> ProcessPoolExecutor:
    """
    Worker pool for the reference segmentation, with freshly started ('spawn') workers instead of forked ones: in a
    segment-wise run the parent has run StarDist (TensorFlow, with its threads) before the next segment's pools are
    made, and forked workers then crashed now and then with a segfault in libc (BrokenProcessPool in
    propagate_masks_to_zarr, 2 of ~40 segments, 2026-12-04). cv2_n_threads: OpenCV threads per worker (set in the
    worker; spawned workers do not inherit the parent's setting).
    """
    import multiprocessing
    return ProcessPoolExecutor(n_workers, mp_context=multiprocessing.get_context('spawn'), initializer=_worker_init,
                               initargs=(cv2_n_threads,))


def dog_filter(vol: np.ndarray, sigma_low=(0.5, 1.5, 1.5), sigma_high=(1.5, 5.0, 5.0)) -> np.ndarray:
    v = vol.astype(np.float32)
    return ndimage.gaussian_filter(v, sigma_low) - ndimage.gaussian_filter(v, sigma_high)


def extract_shifted(vol: np.ndarray, tile, shift_zyx) -> Tuple[np.ndarray, np.ndarray]:
    """Return vol[tile + shift] (z shifted as well), zero-padded outside the volume, and the in-bounds mask."""
    y0, y1, x0, x1 = tile
    nz, ny, nx = vol.shape
    dz, dy, dx = [int(round(s)) for s in shift_zyx]
    out = np.zeros((nz, y1 - y0, x1 - x0), dtype=vol.dtype)
    valid = np.zeros(out.shape, dtype=bool)
    sz0, sz1 = max(dz, 0), min(nz + dz, nz)
    sy0, sy1 = max(y0 + dy, 0), min(y1 + dy, ny)
    sx0, sx1 = max(x0 + dx, 0), min(x1 + dx, nx)
    if sz1 <= sz0 or sy1 <= sy0 or sx1 <= sx0:
        return out, valid
    tz0, ty0, tx0 = sz0 - dz, sy0 - (y0 + dy), sx0 - (x0 + dx)
    sl_t = np.s_[tz0:tz0 + (sz1 - sz0), ty0:ty0 + (sy1 - sy0), tx0:tx0 + (sx1 - sx0)]
    out[sl_t] = vol[sz0:sz1, sy0:sy1, sx0:sx1]
    valid[sl_t] = True
    return out, valid


def _ncc(a, b, valid):
    a, b = a[valid], b[valid]
    if a.size < 100:
        return np.nan
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def _read_volume(video_fname, video, t, n_retries: int = 5, wait_s: float = 5.0):
    """
    Return (video[t] as an array, video). On an OSError (transient I/O errors on network mounts, seen on CIFS under
    parallel load) reopen the store and retry, with linearly increasing waits.
    """
    for attempt in range(n_retries + 1):
        try:
            return np.asarray(video[t]), video
        except OSError:
            if attempt == n_retries:
                raise
            time.sleep(wait_s * (attempt + 1))
            video = zarr_reader_folder_or_zipstore(video_fname)


def block_max(vol: np.ndarray, block: int) -> np.ndarray:
    """Per-plane maximum over non-overlapping block x block xy blocks: (z, y // block, x // block)."""
    nz, ny, nx = vol.shape
    by, bx = ny // block, nx // block
    return vol[:, :by * block, :bx * block].reshape(nz, by, block, bx, block).max(axis=(2, 4))


def _mip_chunk(args):
    video_fname, t0, t1, block = args
    video = zarr_reader_folder_or_zipstore(video_fname)
    mips, blocks = [], []
    for t in range(t0, t1):
        vol, video = _read_volume(video_fname, video, t)
        mips.append(vol.max(axis=0))
        if block:
            blocks.append(block_max(vol, block))
    return t0, np.stack(mips), (np.stack(blocks) if block else None)


def compute_mips(video_fname: str, start: int, end: int, n_workers: int = 12, chunk: int = 25,
                 block: Optional[int] = None):
    """
    z max projection of every volume, (n_t, y, x), same dtype as the video.
    With block: also return the per-plane block maxima of every volume, (n_t, z, y // block, x // block), which are
    what the z motion is estimated from (see track_tiles_z), so that the video is read only once.
    """
    args = [(video_fname, a, min(a + chunk, end), block) for a in range(start, end, chunk)]
    with process_pool(n_workers) as ex:
        res = sorted(ex.map(_mip_chunk, args), key=lambda r: r[0])
    mips = np.concatenate([r[1] for r in res])
    if not block:
        return mips
    return mips, np.concatenate([r[2] for r in res])


def dog2d(img: np.ndarray, sigma_low=1.5, sigma_high=5.0) -> np.ndarray:
    v = img.astype(np.float32)
    return ndimage.gaussian_filter(v, sigma_low) - ndimage.gaussian_filter(v, sigma_high)


def _extract2d(img, tile, shift_yx):
    """img[tile + shift] (2d), zero-padded, and the in-bounds mask."""
    ext, valid = extract_shifted(img[None], tile, (0, shift_yx[0], shift_yx[1]))
    return ext[0], valid[0]


def _residual_shift(template, ext, upsample=2):
    ret = phase_cross_correlation(template, ext, upsample_factor=upsample, normalization=None,
                                  return_error=False)
    ret = ret[0] if isinstance(ret, tuple) else ret
    return -np.asarray(ret, dtype=np.float32)


def active_tiles_2d(mean_mip: np.ndarray, grid: TileGrid, min_peaks: int = 2, k_noise: float = 8.0,
                    k_raw: float = 10.0, border: int = 16) -> np.ndarray:
    """
    Tiles with enough structure to track: at least min_peaks neuron-like local maxima in the DoG-filtered image
    (above k_noise robust noise levels). Counting peaks rather than bright area keeps thin, sparse structures such as
    the ventral cord trackable.
    """
    from skimage.feature import peak_local_max
    d = dog2d(mean_mip)
    noise = 1.4826 * np.median(np.abs(d - np.median(d)))
    peaks = peak_local_max(d, min_distance=4, threshold_abs=k_noise * max(noise, 1e-6), exclude_border=border)
    # Peaks must also be clearly above background in the raw image (rejects alignment-padding edges, fixed pattern)
    bg = np.median(mean_mip)
    raw_noise = 1.4826 * np.median(np.abs(mean_mip - bg))
    peaks = peaks[mean_mip[peaks[:, 0], peaks[:, 1]] > bg + k_raw * max(raw_noise, 1.0)]
    out = []
    for y0, y1, x0, x1 in grid.tiles:
        inside = (peaks[:, 0] >= y0) & (peaks[:, 0] < y1) & (peaks[:, 1] >= x0) & (peaks[:, 1] < x1)
        out.append(inside.sum() >= min_peaks)
    return np.array(out)


def _regularize(shifts_k, quality_k, centers, active, max_dev=8.0, min_quality=0.3, radius=200.0):
    """Replace tile shifts that disagree with their neighbours (and have low quality) by the neighbour median."""
    out = shifts_k.copy()
    idx = np.flatnonzero(active)
    for j in idx:
        d = np.linalg.norm(centers[idx] - centers[j], axis=1)
        nb = idx[(d > 0) & (d <= radius)]
        nb = nb[~np.isnan(shifts_k[nb, 0])]
        if len(nb) < 2:
            continue
        med = np.median(shifts_k[nb], axis=0)
        bad = np.isnan(shifts_k[j, 0]) or (np.max(np.abs(shifts_k[j] - med)) > max_dev and
                                           (np.isnan(quality_k[j]) or quality_k[j] < min_quality))
        if bad:
            out[j] = med
    return out


def _global_step(prev: np.ndarray, cur: np.ndarray, min_jump: float = 8.0, min_gain: float = 0.2,
                 block: int = 128, min_block_fraction: float = 0.8) -> np.ndarray:
    """
    Rigid shift g (y, x) of the whole DoG image between consecutive windows, such that cur(r + g) ~ prev(r).
    Returned only for a large jump that clearly improves the match (e.g. a stage move, which shifts every tile beyond
    the per-tile search range at once); otherwise zero, and the tiles follow slow, non-rigid motion on their own.
    The jump must also be global: in at least min_block_fraction of the blocks (block x block px) that contain
    signal, the shifted image must match better than the unshifted one. Otherwise (e.g. only one of two worms in the
    field moved) it is zero, and the tiles that moved have to follow on their own. min_block_fraction <= 0 skips this
    check (track_tiles: there the step is only an extra search position per tile, see there).
    """
    zero = np.zeros(2, dtype=np.float32)
    g = _residual_shift(prev, cur, upsample=1)
    if np.max(np.abs(g)) < min_jump:
        return zero
    full = (0, prev.shape[0], 0, prev.shape[1])
    ext, valid = _extract2d(cur, full, g)
    gain = _ncc(prev, ext, valid) - _ncc(prev, cur, np.ones(prev.shape, dtype=bool))
    if gain <= min_gain:
        return zero
    if min_block_fraction <= 0:
        return g
    ny, nx = prev.shape
    blocks = [(y, min(y + block, ny), x, min(x + block, nx)) for y in range(0, ny, block) for x in range(0, nx, block)]
    energy = np.array([np.sum(prev[y0:y1, x0:x1] ** 2) for y0, y1, x0, x1 in blocks])
    better = []
    for (y0, y1, x0, x1), e in zip(blocks, energy):
        if e < 0.1 * energy.max():
            continue
        p, v = prev[y0:y1, x0:x1], valid[y0:y1, x0:x1]
        if v.mean() < 0.5:
            continue    # the shifted block is mostly outside the image
        better.append(_ncc(p, ext[y0:y1, x0:x1], v) > _ncc(p, cur[y0:y1, x0:x1], np.ones(p.shape, dtype=bool)))
    return g if better and np.mean(better) >= min_block_fraction else zero


def global_offsets_per_volume(mips: np.ndarray, min_jump: float = 8.0, min_gain: float = 0.2,
                              n_confirm: int = 2) -> np.ndarray:
    """
    Per-volume rigid offset G (n_t, 2) (y, x) of the whole field, piecewise constant: it changes only at an abrupt
    jump of the whole image between two consecutive volumes (e.g. a stage or sample move), with the shift convention
    of this module: mips[t](r + G[t]) ~ mips[0](r).

    The window-based tracking (track_tiles) averages `window` volumes, so a jump inside a window would blur that
    window and be spread over several volumes by the interpolation between window centres; removing the jumps per
    volume first (apply_global_offsets) keeps every window consistent.
    A jump (see `_global_step`) is kept only if the next n_confirm volumes show the same jump against the last volume
    before it, so a single odd volume is not taken for a move (it is then left to the per-volume quality checks; the
    next volume is compared with the volume before the odd one). Only abrupt jumps are taken: motion spread over
    several volumes (e.g. a worm sliding) is left to the tile tracking.
    """
    n_t = mips.shape[0]
    G = np.zeros((n_t, 2), dtype=np.float32)
    cache = {}

    def dog(t):
        if t not in cache:
            cache[t] = dog2d(mips[t])
        return cache[t]

    i_prev, skipped = 0, False
    for t in range(1, n_t):
        g = _global_step(dog(i_prev), dog(t), min_jump=min_jump, min_gain=min_gain)
        if np.any(g != 0):
            later = [_global_step(dog(i_prev), dog(u), min_jump=min_jump, min_gain=min_gain)
                     for u in range(t + 1, min(t + 1 + n_confirm, n_t))]
            if all(np.max(np.abs(gl - g)) <= 2 for gl in later):
                G[t:] += g
                logging.info(f"Global jump of {g} px between volumes {i_prev} and {t}")
                i_prev, skipped = t, False
            elif not skipped:
                skipped = True      # possibly a single odd volume: compare the next one with the volume before it
            else:
                i_prev, skipped = t, False
        else:
            i_prev, skipped = t, False
        for k in [k for k in cache if k < i_prev]:
            cache.pop(k)
    return G


def apply_global_offsets(mips: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """mips[t](r + offsets[t]) for every volume (integer offsets, exact), i.e. the MIPs with the global jumps of
    global_offsets_per_volume removed; pixels moved in from outside the image are filled with the volume's median."""
    out = mips.copy()
    for t in np.flatnonzero(np.any(offsets != 0, axis=1)):
        out[t] = ndimage.shift(mips[t], -np.round(offsets[t]), order=0, mode='constant',
                               cval=float(np.median(mips[t])))
    return out


def estimate_tile_motion(mips: np.ndarray, grid: TileGrid, active: np.ndarray, window: int = 5):
    """
    Tile motion per window and per volume: global jumps are removed per volume first (global_offsets_per_volume),
    then the tiles are tracked on window means (track_tiles) and refined per volume (refine_per_volume).

    Returns window_shifts, window_quality, window_starts (in the jump-corrected frame, i.e. without the global
    offsets), per-volume shifts (n_t, n_tiles, 2) in the original frame (global offset included), per-volume quality,
    residual, the global offsets (n_t, 2) and the jump-corrected MIPs.
    """
    offsets = global_offsets_per_volume(mips)
    mips_c = apply_global_offsets(mips, offsets) if np.any(offsets != 0) else mips
    ws, wq, starts = track_tiles(mips_c, grid, active, window=window)
    vs, vq, vr = refine_per_volume(mips_c, grid, active, ws, starts, window=window)
    vs = vs + offsets[:, None, :]
    return ws, wq, starts, vs, vq, vr, offsets, mips_c


def track_tiles(mips: np.ndarray, grid: TileGrid, active: np.ndarray, window: int = 5, alpha: float = 0.1,
                min_quality_update: float = 0.5, upsample: int = 2):
    """
    Follow every active tile through time on window means of the (DoG-filtered) MIPs.
    Each window is searched around the previous window's shift against a slowly updated template. If the image as a
    whole moved by a large step between two windows (`_global_step`, without its every-block check), every tile is
    also searched around its previous shift plus that step, and the better match (NCC) is kept: a field that moved as
    a whole (e.g. a stage move spread over a few volumes, which the per-volume jump removal does not take) is followed
    by every tile, while tiles of a part that did not move (e.g. the head, when only the tail next to it moved) stay.

    Returns window_shifts (n_windows, n_tiles, 2) (y, x), window_quality (n_windows, n_tiles), window_starts.
    """
    tiles, centers = grid.tiles, grid.centers
    starts = np.arange(0, mips.shape[0], window)
    n_w = len(starts)
    shifts = np.full((n_w, len(tiles), 2), np.nan, dtype=np.float32)
    quality = np.full((n_w, len(tiles)), np.nan, dtype=np.float32)
    templates = {}
    d_prev = None
    for k, a in enumerate(starts):
        d = dog2d(mips[a:a + window].astype(np.float32).mean(0))
        g = _global_step(d_prev, d, min_block_fraction=0.0) if k > 0 else np.zeros(2, dtype=np.float32)
        if np.any(g != 0):
            logging.info(f"Global step of {g} px detected at window {k} (volume {a}); searched per tile")
        d_prev = d
        for j in np.flatnonzero(active):
            y0, y1, x0, x1 = tiles[j]
            if k == 0:
                templates[j] = d[y0:y1, x0:x1].copy()
                shifts[0, j] = 0
                quality[0, j] = 1
                continue
            best = None
            for p in [shifts[k - 1, j]] + ([shifts[k - 1, j] + g] if np.any(g != 0) else []):
                ext, valid = _extract2d(d, tiles[j], p)
                r = _residual_shift(templates[j], ext, upsample)
                if np.max(np.abs(r)) > (y1 - y0) / 4:
                    r = np.zeros(2, dtype=np.float32)  # implausible jump between consecutive windows
                s = p + r
                ext, valid = _extract2d(d, tiles[j], s)
                q = _ncc(templates[j], ext, valid)
                if best is None or (not np.isnan(q) and (np.isnan(best[1]) or q > best[1])):
                    best = (s, q)
            shifts[k, j], quality[k, j] = best
        if k > 0:
            shifts[k] = _regularize(shifts[k], quality[k], centers, active)
            for j in np.flatnonzero(active):
                if quality[k, j] >= min_quality_update:
                    ext, valid = _extract2d(d, tiles[j], shifts[k, j])
                    templates[j] = np.where(valid, (1 - alpha) * templates[j] + alpha * ext, templates[j])
    return shifts, quality, starts


def refine_per_volume(mips: np.ndarray, grid: TileGrid, active: np.ndarray, window_shifts: np.ndarray,
                      window_starts: np.ndarray, window: int = 5, max_residual: float = 12.0, upsample: int = 2):
    """
    Per-volume shifts: start from the window shifts interpolated in time, then estimate a residual on the single
    volume against that window's mean (fast motion / twitches). Quality is the NCC against the window mean, so a
    twitch shows up as low quality or a large residual.

    Returns shifts (n_t, n_tiles, 2), quality (n_t, n_tiles), residual (n_t, n_tiles, 2).
    """
    tiles = grid.tiles
    n_t = mips.shape[0]
    centers_t = window_starts + (window - 1) / 2
    shifts = np.full((n_t, len(tiles), 2), np.nan, dtype=np.float32)
    quality = np.full((n_t, len(tiles)), np.nan, dtype=np.float32)
    resid = np.full((n_t, len(tiles), 2), np.nan, dtype=np.float32)
    act = np.flatnonzero(active)
    interp = np.stack([np.stack([np.interp(np.arange(n_t), centers_t, window_shifts[:, j, c]) for c in range(2)], -1)
                       for j in act], 1)
    for k, a in enumerate(window_starts):
        wm = dog2d(mips[a:a + window].astype(np.float32).mean(0))
        for t in range(a, min(a + window, n_t)):
            d = dog2d(mips[t])
            for jj, j in enumerate(act):
                ref, _ = _extract2d(wm, tiles[j], window_shifts[k, j])
                p = interp[t, jj]
                ext, valid = _extract2d(d, tiles[j], p)
                r = _residual_shift(ref, ext, upsample)
                if np.max(np.abs(r)) > max_residual:
                    r = np.zeros(2, dtype=np.float32)
                ext, valid = _extract2d(d, tiles[j], p + r)
                shifts[t, j] = p + r
                resid[t, j] = r
                quality[t, j] = _ncc(ref, ext, valid)
    return shifts, quality, resid


def tile_z_profiles(blocks: np.ndarray, grid: TileGrid, active: np.ndarray, shifts_yx: np.ndarray,
                    block: int) -> np.ndarray:
    """
    z profile of every active tile in every volume: the mean over the tile's blocks (at its xy-shifted position) of the
    per-plane block maximum minus that plane's background (median block maximum of the volume). Block maxima pick out
    the neurons, so the profile is the depth distribution of the tile's neurons; a z movement of that part of the worm
    shifts it.

    blocks: (n_t, z, by, bx) from compute_mips(block=...); shifts_yx: (n_t, n_tiles, 2) per-volume xy shifts.
    Returns (n_t, n_tiles, z), NaN for inactive tiles or tiles shifted out of the field of view.
    """
    n_t, nz, by, bx = blocks.shape
    b = blocks.astype(np.float32)
    b -= np.median(b, axis=(2, 3), keepdims=True)
    out = np.full((n_t, len(grid.tiles), nz), np.nan, dtype=np.float32)
    for j in np.flatnonzero(active):
        y0, y1, x0, x1 = grid.tiles[j]
        for t in range(n_t):
            dy, dx = shifts_yx[t, j]
            if np.isnan(dy):
                continue
            ya, yb = int(np.clip(round((y0 + dy) / block), 0, by)), int(np.clip(round((y1 + dy) / block), 0, by))
            xa, xb = int(np.clip(round((x0 + dx) / block), 0, bx)), int(np.clip(round((x1 + dx) / block), 0, bx))
            if (yb - ya) * (xb - xa) < 4:
                continue
            out[t, j] = b[t, :, ya:yb, xa:xb].mean(axis=(1, 2))
    return out


def profile_z_correlations(template: np.ndarray, profiles: np.ndarray, max_shift: float = 4.0, step: float = 0.1,
                           min_overlap: float = 0.6) -> Tuple[np.ndarray, np.ndarray]:
    """
    Correlation of each profile with the template for a grid of candidate sub-plane shifts s, such that
    profile(z + s) ~ template(z) (the shift convention of this module); linear interpolation, and only the planes
    inside the volume after shifting are compared.

    template: (..., nz) broadcastable against profiles (..., nz).
    Returns (candidates (n_cand,), correlation (*profiles.shape[:-1], n_cand)), NaN where not computable (too little
    overlap, or a flat / missing profile).
    """
    nz = profiles.shape[-1]
    zs = np.arange(nz, dtype=np.float64)
    cand = np.arange(-max_shift, max_shift + step / 2, step)
    corr = np.full(profiles.shape[:-1] + (len(cand),), np.nan)
    tmpl = np.broadcast_to(template, profiles.shape)
    for k, s in enumerate(cand):
        src = zs + s
        g = (src >= 0) & (src <= nz - 1)
        if g.sum() < min_overlap * nz:
            continue
        i0 = np.clip(np.floor(src[g]).astype(int), 0, nz - 2)
        f = src[g] - i0
        p = profiles[..., i0] * (1 - f) + profiles[..., i0 + 1] * f
        a = tmpl[..., g]
        a = a - a.mean(-1, keepdims=True)
        p = p - p.mean(-1, keepdims=True)
        with np.errstate(invalid='ignore', divide='ignore'):
            corr[..., k] = (a * p).sum(-1) / np.sqrt((a * a).sum(-1) * (p * p).sum(-1))
    corr[~np.isfinite(corr)] = np.nan
    return cand, corr


def profile_z_shift(template: np.ndarray, profiles: np.ndarray, max_shift: float = 4.0, step: float = 0.1,
                    min_overlap: float = 0.6) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sub-plane shift s of each profile such that profile(z + s) ~ template(z), by maximizing the correlation over a grid
    of candidate shifts (profile_z_correlations), independently for each profile.

    template: (..., nz) broadcastable against profiles (..., nz). Returns (shift, correlation), both profiles.shape[:-1].
    """
    cand, corr = profile_z_correlations(template, profiles, max_shift=max_shift, step=step, min_overlap=min_overlap)
    has = ~np.all(np.isnan(corr), axis=-1)
    k = np.argmax(np.where(np.isnan(corr), -np.inf, corr), axis=-1)
    best_s = np.where(has, cand[k], np.nan)
    best_c = np.where(has, np.take_along_axis(np.nan_to_num(corr, nan=-np.inf), k[..., None], -1)[..., 0], np.nan)
    return best_s, best_c


def continuous_shift_path(corr: np.ndarray, cand: np.ndarray, jump_penalty: float) -> np.ndarray:
    """
    The sequence of shifts (one per window) that maximizes
        sum_k corr[k, s_k]  -  jump_penalty * sum_k |s_k - s_(k-1)|      (penalty per plane of change)
    (dynamic programming / Viterbi), instead of the best shift of every window on its own.

    A z profile can match the template at more than one shift (layers of neurons about 2 planes apart), so the
    per-window best can flip between two peaks for a few windows although nothing moved. Here a change of the shift
    has to be paid for by a higher correlation over enough windows: brief flips are ignored, while a real, sustained
    movement (also an abrupt one) is followed after a window or two.

    corr: (n_w, n_cand) from profile_z_correlations, NaN = not computable; a window without any value carries no
    information (0 for all candidates). Returns the shift per window (n_w,).
    """
    n_w, n_c = corr.shape
    score = np.where(np.isnan(corr), -1.0, corr)
    score[np.all(np.isnan(corr), axis=1)] = 0.0
    trans = jump_penalty * np.abs(cand[:, None] - cand[None, :])        # (from, to)
    acc = score[0].copy()
    back = np.zeros((n_w, n_c), dtype=np.int32)
    for k in range(1, n_w):
        tot = acc[:, None] - trans
        back[k] = np.argmax(tot, axis=0)
        acc = tot[back[k], np.arange(n_c)] + score[k]
    path = np.zeros(n_w, dtype=np.int32)
    path[-1] = int(np.argmax(acc))
    for k in range(n_w - 1, 0, -1):
        path[k - 1] = back[k, path[k]]
    return cand[path]


def track_tiles_z(blocks: np.ndarray, grid: TileGrid, active: np.ndarray, shifts_yx: np.ndarray,
                  window_starts: np.ndarray, window: int, block: int, max_shift: float = 4.0,
                  min_quality: float = 0.8, max_dev: float = 1.0, n_template_windows: int = 2,
                  jump_penalty: float = 0.15, return_profiles: bool = False, template_start: int = 0):
    """
    Local z motion: for every active tile and window, the z shift of the tile's window-mean z profile against its
    profile at the start of the recording (the reference frame, as for the xy shifts; with template_start > 0 the
    n_template_windows from that window on, e.g. the anchor window of a middle-anchored flow). Being per tile, a z movement of
    only part of the worm (a drooping nose, the tail) moves only the masks there.

    Every window is compared with the template (no accumulation, so no drift), and the shifts of a tile over the whole
    recording are chosen together (continuous_shift_path): a change costs jump_penalty per plane of correlation, so
    that brief flips to a second matching peak are ignored while real movements are followed. Then a tile whose shift
    is NaN, or differs from its neighbours' median by more than max_dev planes with a match below min_quality, takes
    the neighbour median.

    Returns z_window_shifts (n_windows, n_tiles) and z_window_quality (n_windows, n_tiles; the correlation at the
    chosen shift), NaN for inactive tiles; with return_profiles also the window profiles (n_windows, n_tiles, nz) and
    the template (n_tiles, nz), to rerun the matching offline.
    """
    prof = tile_z_profiles(blocks, grid, active, shifts_yx, block)
    n_w = len(window_starts)
    wprof = np.stack([np.nanmean(prof[a:a + window], axis=0) for a in window_starts])   # (n_w, n_tiles, nz)
    t0 = int(np.clip(template_start, 0, max(n_w - n_template_windows, 0)))
    template = np.nanmean(wprof[t0:t0 + n_template_windows], axis=0)                      # (n_tiles, nz)
    zs, zq = z_shifts_from_profiles(wprof, template, active, max_shift=max_shift, jump_penalty=jump_penalty)
    for k in range(n_w):
        zs[k] = _regularize(zs[k][:, None], zq[k], grid.centers, active, max_dev=max_dev,
                            min_quality=min_quality)[:, 0]
    if return_profiles:
        return zs.astype(np.float32), zq.astype(np.float32), wprof.astype(np.float32), template.astype(np.float32)
    return zs.astype(np.float32), zq.astype(np.float32)


def z_shifts_from_profiles(wprof: np.ndarray, template: np.ndarray, active: np.ndarray, max_shift: float = 4.0,
                           jump_penalty: float = 0.15) -> Tuple[np.ndarray, np.ndarray]:
    """
    Per tile, the continuous z shift path (continuous_shift_path) of the window profiles (n_w, n_tiles, nz) against the
    template (n_tiles, nz), and the correlation at the chosen shifts. Windows without a profile and inactive tiles are
    NaN. (The step of track_tiles_z before the spatial regularization; separate so it can be rerun from saved
    profiles.)
    """
    cand, corr = profile_z_correlations(template[None], wprof, max_shift=max_shift)     # (n_w, n_tiles, n_cand)
    n_w, n_tiles = corr.shape[:2]
    zs = np.full((n_w, n_tiles), np.nan)
    zq = np.full((n_w, n_tiles), np.nan)
    for j in np.flatnonzero(active):
        missing = np.all(np.isnan(corr[:, j]), axis=1)
        if missing.all():
            continue
        path = continuous_shift_path(corr[:, j], cand, jump_penalty)
        k = np.clip(np.round((path - cand[0]) / (cand[1] - cand[0])).astype(int), 0, len(cand) - 1)
        zs[:, j] = np.where(missing, np.nan, path)
        zq[:, j] = np.where(missing, np.nan, corr[np.arange(n_w), j, k])
    return zs, zq


def z_shifts_per_volume(z_window_shifts: np.ndarray, z_window_quality: np.ndarray, window_starts: np.ndarray,
                        window: int, n_t: int, centers: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Per-volume z shift of every tile (n_t, n_tiles): interpolated in time between window centres, and filled for
    inactive tiles from their active neighbours."""
    wc = window_starts + (window - 1) / 2
    tt = np.arange(n_t)
    out = np.full((n_t, len(centers)), np.nan, dtype=np.float32)
    for j in np.flatnonzero(active):
        v = z_window_shifts[:, j]
        g = ~np.isnan(v)
        if g.any():
            out[:, j] = np.interp(tt, wc[g], v[g])
    q = np.where(np.isnan(out), np.nan, 1.0)
    filled, _ = fill_tile_shifts(out[..., None], q, centers, active)
    return np.nan_to_num(filled[..., 0]).astype(np.float32)


def z_shifts_at(points_yx: np.ndarray, z_tile_shifts: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Per-volume z shift at each point (n_t, n_points), from the per-volume tile z shifts (n_t, n_tiles)."""
    q = np.ones(z_tile_shifts.shape[1])
    return np.stack([interpolate_shift_at(points_yx, centers, z_tile_shifts[t][:, None], q)[0][:, 0]
                     for t in range(z_tile_shifts.shape[0])]).astype(np.float32)


def _tile_weight(size, nz):
    w = np.hanning(size + 2)[1:-1].astype(np.float32)
    return np.broadcast_to(np.outer(w, w)[None], (nz, size, size))


def _reference_chunk(args):
    video_fname, t0, t1, tiles, shifts, use, window = args
    video = zarr_reader_folder_or_zipstore(video_fname)
    acc, wacc = None, None
    win_acc, win_w, win_max = None, None, None
    n_in_win = 0
    for i, t in enumerate(range(t0, t1)):
        vol, video = _read_volume(video_fname, video, t)
        vol = vol.astype(np.float32)
        if acc is None:
            acc = np.zeros_like(vol)
            wacc = np.zeros_like(vol)
            win_acc, win_w = np.zeros_like(vol), np.zeros_like(vol)
            win_max = np.zeros_like(vol)
            w_tile = _tile_weight(tiles[0][1] - tiles[0][0], vol.shape[0])
        for j, tile in enumerate(tiles):
            if not use[i, j]:
                continue
            y0, y1, x0, x1 = tile
            ext, valid = extract_shifted(vol, tile, shifts[i, j])
            w = w_tile * valid
            acc[:, y0:y1, x0:x1] += ext * w
            wacc[:, y0:y1, x0:x1] += w
            win_acc[:, y0:y1, x0:x1] += ext * w
            win_w[:, y0:y1, x0:x1] += w
        n_in_win += 1
        if n_in_win == window or t == t1 - 1:
            with np.errstate(invalid='ignore', divide='ignore'):
                m = np.where(win_w > 0, win_acc / np.maximum(win_w, 1e-6), 0)
            np.maximum(win_max, m, out=win_max)
            win_acc[:] = 0
            win_w[:] = 0
            n_in_win = 0
    return acc, wacc, win_max


def build_registered_reference(video_fname: str, start: int, end: int, grid: TileGrid, shifts: np.ndarray,
                               use: np.ndarray, n_workers: int = 12, chunk: int = 50, window: int = 10,
                               return_chunks: bool = False):
    """
    Motion-corrected mean and max-of-window-means images in the reference frame.
    shifts: (n_t, n_tiles, 3) with NaN for unusable tiles; use: (n_t, n_tiles) bool.
    return_chunks: also return the weighted sums per chunk of volumes, [(t0, t1, sum, weight), ...], from which
    references of parts of the recording are made without reading the video again (epoch_reference_mips).
    """
    assert chunk % window == 0
    tiles = grid.tiles
    shifts = np.nan_to_num(shifts)
    args = [(video_fname, a, min(a + chunk, end), tiles, shifts[a - start:min(a + chunk, end) - start],
             use[a - start:min(a + chunk, end) - start], window) for a in range(start, end, chunk)]
    acc, wacc, wmax = None, None, None
    chunks = []
    with process_pool(n_workers) as ex:
        for arg, (a, w, m) in zip(args, ex.map(_reference_chunk, args)):
            if return_chunks:
                chunks.append((arg[1], arg[2], a.copy(), w.copy()))
            if acc is None:
                acc, wacc, wmax = a, w, m
            else:
                acc += a
                wacc += w
                np.maximum(wmax, m, out=wmax)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(wacc > 0, acc / np.maximum(wacc, 1e-6), np.nan)
    if return_chunks:
        return mean, wmax, wacc, chunks
    return mean, wmax, wacc


def epoch_reference_mips(chunks, start: int, end: int, epoch_volumes: int = 200, epoch_step: int = 100):
    """
    Max projections (over z) of the motion-corrected references of overlapping epochs of epoch_volumes volumes,
    starting every epoch_step volumes, from the per-chunk sums of build_registered_reference(return_chunks=True).
    A chunk belongs to an epoch if its middle lies in it. The epoch length is fixed in volumes, independent of the
    recording length. Returns (epoch_starts, epoch_ends, mips (n_epochs, y, x)).
    """
    starts = list(range(start, max(end - epoch_volumes, start) + 1, epoch_step))
    if starts[-1] + epoch_volumes < end:
        starts.append(max(end - epoch_volumes, start))
    ends = [min(a + epoch_volumes, end) for a in starts]
    mips = []
    for a, b in zip(starts, ends):
        acc, w = None, None
        inside = [c for c in chunks if a <= (c[0] + c[1]) / 2 < b]
        if not inside:   # epoch shorter than a chunk: the chunk nearest to its middle
            inside = [min(chunks, key=lambda c: abs((c[0] + c[1]) / 2 - (a + b) / 2))]
        for t0, t1, c_acc, c_w in inside:
            acc = c_acc.copy() if acc is None else acc + c_acc
            w = c_w.copy() if w is None else w + c_w
        with np.errstate(invalid='ignore', divide='ignore'):
            mean = np.where(w > 0, acc / np.maximum(w, 1e-6), np.nan)
        mean = np.nan_to_num(mean, nan=float(np.nanmedian(mean)) if np.isfinite(mean).any() else 0.0)
        mips.append(mean.max(0))
    return np.array(starts), np.array(ends), np.array(mips, dtype=np.float32)


def _mask_boxes(centroids_yx, shape_yx, patch, offsets=None):
    """Patch boxes around each mask (moved by the integer offsets, if given), kept inside the image; returns the
    boxes and the offsets actually applied after keeping them inside."""
    ny, nx = shape_yx
    h = patch // 2
    boxes, applied = [], []
    for m, (cy, cx) in enumerate(centroids_yx):
        oy, ox = (0, 0) if offsets is None else (int(round(offsets[m][0])), int(round(offsets[m][1])))
        y00 = int(np.clip(round(cy) - h, 0, ny - patch))
        x00 = int(np.clip(round(cx) - h, 0, nx - patch))
        y0 = int(np.clip(y00 + oy, 0, ny - patch))
        x0 = int(np.clip(x00 + ox, 0, nx - patch))
        boxes.append((y0, y0 + patch, x0, x0 + patch))
        applied.append((y0 - y00, x0 - x00))
    return boxes, np.array(applied, dtype=np.float64).reshape(-1, 2)


def _match(img_d, template, box, guess, R):
    """Best match of template within +-R px of box moved by guess (integer); returns (offset from guess, NCC)."""
    import cv2
    y0, y1, x0, x1 = box
    region, _ = _extract2d(img_d, (y0 - R, y1 + R, x0 - R, x1 + R), guess)
    res = cv2.matchTemplate(region.astype(np.float32), template.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    if not np.isfinite(res).any():
        return None, np.nan
    iy, ix = np.unravel_index(np.nanargmax(np.where(np.isfinite(res), res, -np.inf)), res.shape)
    return np.array([iy - R, ix - R], dtype=np.float64), float(res[iy, ix])


def mask_offsets_per_epoch(ref_mip: np.ndarray, epoch_mips: np.ndarray, centroids_yx: np.ndarray, patch: int = 64,
                           search_radius: int = 4, direct_match: float = 0.7, min_match: float = 0.5):
    """
    Where each mask's neighbourhood is in each epoch reference, relative to its place in the full reference (all in
    the same motion-corrected frame; non-zero where the worm slowly deforms, which a per-tile shift does not follow).

    Per mask: the epoch whose reference matches the full-reference patch best is the anchor. From there, epoch by
    epoch in both directions, the offset is searched within +-search_radius px of the previous epoch's offset:
        - with the full-reference patch as template, if it matches with NCC >= direct_match (no accumulation of
          errors while the shape is unchanged)
        - otherwise with the previous epoch's patch as template (neighbouring epochs overlap and look alike), if
          NCC >= min_match
        - otherwise the previous offset is kept.
    Returns offsets (n_epochs, n_masks, 2) (y, x, integer px), quality (n_epochs, n_masks): NCC of the match used,
    and link (n_epochs, n_masks) int8: how the place was found, EPOCH_DIRECT (matches the full reference, NCC >=
    direct_match; the identity is certain), EPOCH_CHAINED (only via the neighbouring epoch) or EPOCH_KEPT (no match).
    """
    n_e, n_m = len(epoch_mips), len(centroids_yx)
    R = search_radius
    ref_d = dog2d(ref_mip)
    ep_d = [dog2d(m) for m in epoch_mips]
    boxes0, _ = _mask_boxes(centroids_yx, ref_mip.shape, patch)
    offsets = np.zeros((n_e, n_m, 2))
    quality = np.full((n_e, n_m), np.nan)
    link = np.full((n_e, n_m), EPOCH_KEPT, dtype=np.int8)
    for m in range(n_m):
        y0, y1, x0, x1 = boxes0[m]
        t_full = ref_d[y0:y1, x0:x1]
        direct = [_match(ep_d[e], t_full, boxes0[m], (0, 0), R) for e in range(n_e)]
        qs = np.array([q if np.isfinite(q) else -np.inf for _, q in direct])
        e0 = int(np.argmax(qs))
        if direct[e0][0] is not None and qs[e0] >= min_match:
            offsets[e0, m], quality[e0, m] = direct[e0][0], qs[e0]
            link[e0, m] = EPOCH_DIRECT if qs[e0] >= direct_match else EPOCH_CHAINED
        for order in (range(e0 + 1, n_e), range(e0 - 1, -1, -1)):
            prev = e0
            for e in order:
                o_prev = offsets[prev, m]
                d_off, d_q = _match(ep_d[e], t_full, boxes0[m], o_prev, R)
                if d_off is not None and d_q >= direct_match:
                    offsets[e, m], quality[e, m] = o_prev + d_off, d_q
                    link[e, m] = EPOCH_DIRECT
                else:
                    (bp,), (ap,) = _mask_boxes(centroids_yx[m:m + 1], ref_mip.shape, patch, o_prev[None])
                    py0, py1, px0, px1 = bp
                    t_prev = ep_d[prev][py0:py1, px0:px1]
                    c_off, c_q = _match(ep_d[e], t_prev, boxes0[m], ap, R)
                    if c_off is not None and c_q >= min_match:
                        offsets[e, m], quality[e, m] = o_prev + c_off, c_q
                        link[e, m] = EPOCH_CHAINED
                    else:
                        offsets[e, m] = o_prev
                prev = e
    return offsets, quality, link


EPOCH_DIRECT, EPOCH_CHAINED, EPOCH_KEPT = 0, 1, 2


def epoch_split_volumes(epoch_link: np.ndarray, epoch_starts: np.ndarray, epoch_ends: np.ndarray) -> list:
    """
    Per mask, the volumes at which its track should start a new tracklet because the identity across an epoch
    boundary is not certain: either neighbouring epoch was not placed by a direct match to the full reference
    (mask_offsets_per_epoch). The boundary is where the windows switch to the next epoch's template (halfway between
    the epoch middles). The final tracks still join these tracklets; the splits mark where a human should check.
    """
    mid = (np.asarray(epoch_starts) + np.asarray(epoch_ends) - 1) / 2
    bounds = np.ceil((mid[:-1] + mid[1:]) / 2).astype(int)
    uncertain = (epoch_link[1:] != EPOCH_DIRECT) | (epoch_link[:-1] != EPOCH_DIRECT)   # (n_e - 1, n_m)
    return [bounds[uncertain[:, m]].tolist() for m in range(epoch_link.shape[1])]


def active_tiles_from_reference(ref: np.ndarray, grid: TileGrid, min_rel_signal: float = 0.15) -> np.ndarray:
    """Tiles with enough structure (DoG energy) to estimate a shift."""
    d = dog_filter(ref)
    e = np.array([np.std(d[:, y0:y1, x0:x1]) for y0, y1, x0, x1 in grid.tiles])
    return e >= min_rel_signal * e.max()


def interpolate_shift_at(points_yx: np.ndarray, centers: np.ndarray, shifts_t: np.ndarray, quality_t: np.ndarray,
                         min_quality: float = 0.0, k: int = 4, power: float = 4.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Inverse-distance-weighted shift at each point from the k nearest tiles with a valid shift (any shift dim).
    The high power keeps the estimate close to the nearest tile, so that neighbouring tiles that move differently
    are not averaged much. Returns (shift (n_points, dim), quality of the nearest valid tile (n_points,)).
    """
    ok = ~np.isnan(shifts_t[:, 0]) & ~np.isnan(quality_t) & (quality_t >= min_quality)
    out = np.full((len(points_yx), shifts_t.shape[1]), np.nan)
    q_out = np.full(len(points_yx), np.nan)
    if ok.sum() == 0:
        return out, q_out
    c, s, q = centers[ok], shifts_t[ok], quality_t[ok]
    d = np.linalg.norm(points_yx[:, None, :] - c[None], axis=2)
    kk = min(k, len(c))
    idx = np.argsort(d, axis=1)[:, :kk]
    dd = np.take_along_axis(d, idx, axis=1)
    w = 1.0 / np.maximum(dd, 1.0) ** power
    out = (s[idx] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
    q_out = q[idx[:, 0]]
    return out, q_out


def fill_tile_shifts(shifts: np.ndarray, quality: np.ndarray, centers: np.ndarray, active: np.ndarray):
    """Give every tile (also inactive ones) a shift and quality, interpolated from the active tiles per volume."""
    out_s = shifts.copy()
    out_q = quality.copy()
    inactive = np.flatnonzero(~active)
    for t in range(shifts.shape[0]):
        s_t = np.where(active[:, None], shifts[t], np.nan)
        q_t = np.where(active, quality[t], np.nan)
        out_s[t, inactive], out_q[t, inactive] = interpolate_shift_at(centers[inactive], centers, s_t, q_t)
    return out_s, out_q


def mask_shifts_per_window(mips: np.ndarray, window_starts: np.ndarray, window: int, ref_mip: np.ndarray,
                           centroids_yx: np.ndarray, tile_window_shifts: np.ndarray, centers: np.ndarray,
                           active: np.ndarray, patch: int = 64, search_radius: int = 4, min_match: float = 0.3,
                           epoch_mips: Optional[np.ndarray] = None, epoch_centers: Optional[np.ndarray] = None,
                           epoch_offsets: Optional[np.ndarray] = None):
    """
    Local refinement per mask, sequential in time: predict the mask's shift in each window as its previous shift plus
    the local tile motion since the previous window, then search only within +-search_radius px of that prediction
    for the best normalized match between a patch around the mask (DoG of the window-mean MIP) and the same patch of
    the motion-corrected reference MIP. The small search radius prevents hopping to a neighbouring neuron in
    periodic structures (e.g. the ventral cord); the fixed template prevents drift from accumulating.

    Epoch templates (epoch_mips, epoch_centers, epoch_offsets from epoch_reference_mips / mask_offsets_per_epoch):
    each window is matched against the reference of the epoch whose middle is nearest instead of the full reference,
    with the template taken where the mask's neighbourhood is in that epoch (full-reference place + epoch offset).
    The full reference averages all shapes of a slowly deforming worm; an epoch reference has the shape of its time.
    A mask's shift then includes its epoch offset; identities are unchanged (one set of masks).

    Returns shifts (n_windows, n_masks, 2) and quality (n_windows, n_masks) (NCC of the patch after the shift).
    """
    n_w, n_m = len(window_starts), len(centroids_yx)
    use_epochs = epoch_mips is not None
    if use_epochs:
        epoch_d = {}
        wc = np.asarray(window_starts) + (window - 1) / 2
        epoch_of_window = np.argmin(np.abs(wc[:, None] - np.asarray(epoch_centers)[None]), axis=1)
    else:
        epoch_of_window = np.zeros(n_w, dtype=int)
        epoch_offsets = np.zeros((1, n_m, 2))
    shifts = np.full((n_w, n_m, 2), np.nan, dtype=np.float32)
    quality = np.full((n_w, n_m), np.nan, dtype=np.float32)
    R = search_radius
    tile_q = np.where(active[None], 1.0, np.nan) * np.ones(tile_window_shifts.shape[:2])
    prev, prev_tiles, prev_e = None, None, None
    templates, corr = None, None
    # search regions are around the unmoved boxes: the guess p_box below already contains the template's offset
    boxes0, _ = _mask_boxes(centroids_yx, ref_mip.shape, patch)
    for k, a in enumerate(window_starts):
        e = int(epoch_of_window[k])
        if e != prev_e:
            if use_epochs:
                if e not in epoch_d:
                    epoch_d = {e: dog2d(epoch_mips[e])}   # one epoch at a time (windows are in time order)
                img_d = epoch_d[e]
            else:
                img_d = dog2d(ref_mip)
            boxes, applied = _mask_boxes(centroids_yx, ref_mip.shape, patch, epoch_offsets[e])
            templates = [img_d[y0:y1, x0:x1] for y0, y1, x0, x1 in boxes]
            # the template box is moved by `applied` (offset rounded and kept inside the image); the mask is at
            # its epoch offset, so the found position is corrected by the difference
            corr = epoch_offsets[e] - applied
        d = dog2d(mips[a:a + window].astype(np.float32).mean(0))
        s_tiles = np.where(active[:, None], tile_window_shifts[k], np.nan)
        pred_tiles, _ = interpolate_shift_at(centroids_yx, centers, s_tiles, tile_q[k])
        if prev is None:
            pred = pred_tiles + epoch_offsets[e]
        else:
            # Continuity: previous position of this mask plus the local motion of the tiles since then, plus the
            # change of its epoch offset
            step = pred_tiles - prev_tiles + (epoch_offsets[e] - epoch_offsets[prev_e])
            pred = np.where(np.isnan(prev), pred_tiles + epoch_offsets[e], prev + step)
        for m in range(n_m):
            p = pred[m]
            if np.isnan(p[0]):
                continue
            p_box = np.round(p - corr[m])
            off, q = _match(d, templates[m], boxes0[m], p_box, R)
            if off is None:
                shifts[k, m] = p_box + corr[m]
                continue
            # Weak matches (quiet neighbourhood) only follow the tiles
            shifts[k, m] = p_box + off + corr[m] if q >= min_match else p_box + corr[m]
            quality[k, m] = q
        prev, prev_tiles, prev_e = shifts[k].astype(np.float64), pred_tiles, e
    return shifts, quality


def twitch_flags(centroids_yx: np.ndarray, centers: np.ndarray, active: np.ndarray, vol_quality: np.ndarray,
                 vol_residual: np.ndarray, min_quality: float = 0.9, max_residual: float = 1.5) -> np.ndarray:
    """
    (n_t, n_masks) True where the nearest active tile shows fast local motion in that single volume (low match
    quality against its window mean, or a large residual shift): a twitch. Masks are left out there rather than
    placed from the (smoother) window shifts.
    """
    n_t = vol_quality.shape[0]
    out = np.zeros((n_t, len(centroids_yx)), dtype=bool)
    c = centers[active]
    nearest = np.argmin(np.linalg.norm(centroids_yx[:, None] - c[None], axis=2), axis=1)
    q = vol_quality[:, active][:, nearest]
    r = np.linalg.norm(vol_residual[:, active][:, nearest], axis=2)
    out |= (q < min_quality) | (r > max_residual)
    return out


def _moved_voxels(c, shift_yx, dz, shape):
    """Flat indices (in a volume of `shape`) of mask voxels c (n, 3) moved by the rounded shift, inside the volume."""
    dy, dx = int(round(shift_yx[0])), int(round(shift_yx[1]))
    zz, yy, xx = c[:, 0] + dz, c[:, 1] + dy, c[:, 2] + dx
    keep = (zz >= 0) & (zz < shape[0]) & (yy >= 0) & (yy < shape[1]) & (xx >= 0) & (xx < shape[2])
    return np.ravel_multi_index((zz[keep], yy[keep], xx[keep]), shape)


def place_masks_without_overlap(coords_list, labels, shifts_t, ok_t, shape, shifts_z_t=None,
                                max_overlap_fraction: float = 0.5, min_kept_fraction: float = 0.5):
    """
    One volume of the propagated label video, with an overlap check: moved masks can land on each other (where the
    local shifts of neighbouring masks disagree, e.g. head and tail lying next to each other).
        - voxels claimed by more than one mask are assigned to none of them (their intensity is ambiguous)
        - a mask that loses more than max_overlap_fraction of its voxels to overlaps is left out of the volume
          entirely, and the overlaps are then recomputed without it (so the other mask keeps those voxels)
        - a mask that keeps fewer than min_kept_fraction of its voxels in the end (mostly moved out of the volume, or
          out of the volume and overlapping) is left out as well: its few remaining voxels do not measure the neuron
    Returns (label volume, dropped (n_masks,) bool: left out by these checks, n_voxels (n_masks,): voxels of each
    mask in the volume, 0 if left out).
    """
    n_masks = len(labels)
    idx = [None] * n_masks
    for m, c in enumerate(coords_list):
        if ok_t[m]:
            dz = 0 if shifts_z_t is None else int(round(shifts_z_t[m]))
            idx[m] = _moved_voxels(c, shifts_t[m], dz, shape)
    dropped = np.zeros(n_masks, dtype=bool)
    n_vox = np.zeros(n_masks, dtype=np.int64)
    size = int(np.prod(shape))
    for _ in range(2):   # second pass without the dropped masks
        count = np.zeros(size, dtype=np.uint16)
        for m in range(n_masks):
            if idx[m] is not None and not dropped[m]:
                count[idx[m]] += 1
        new_drop = np.zeros(n_masks, dtype=bool)
        for m, c in enumerate(coords_list):
            if idx[m] is None or dropped[m]:
                continue
            shared = int((count[idx[m]] > 1).sum())
            if shared > max_overlap_fraction * len(c):
                new_drop[m] = True
        if not new_drop.any():
            break
        dropped |= new_drop
    vol = np.zeros(size, dtype=np.uint16)
    for m, lab in enumerate(labels):
        if idx[m] is None or dropped[m]:
            continue
        own = idx[m][count[idx[m]] == 1]
        if len(own) < min_kept_fraction * len(coords_list[m]):
            dropped[m] = True   # its voxels stay unassigned (shared ones were not assigned to anyone anyway)
            continue
        vol[own] = lab
        n_vox[m] = len(own)
    return vol.reshape(shape), dropped, n_vox


def remove_contact_voxels(masks: np.ndarray, max_loss: float = 0.5) -> np.ndarray:
    """
    The label volume with a 1-px gap between touching masks: every voxel that has a voxel of another label among its
    8 neighbours in the same plane is removed (from both masks). Propagated masks are moved by rounded per-mask shifts,
    so two touching neighbours whose shifts round differently overlap by a 1-px sliver in some volumes and not in
    others; the overlap check then takes those voxels from both, and the traces step (worm1 flow segment, 2026-12-04:
    voxel count changes in 16.6% of mask-volumes with the StarDist masks, 0.6% with the gap, at 8% fewer voxels per
    mask). The contact voxels are also the ones that mix two neurons. A mask that would lose more than max_loss of its
    voxels keeps all of them.
    """
    from scipy import ndimage
    fp = np.zeros((3, 3, 3), dtype=bool)
    fp[1] = True
    big = np.iinfo(masks.dtype).max
    hi = ndimage.maximum_filter(masks, footprint=fp)
    lo = ndimage.minimum_filter(np.where(masks == 0, big, masks), footprint=fp)
    touch = (masks > 0) & ((hi > masks) | (lo < masks))   # a larger / a smaller (non-zero) label next to it
    labels, n_all = np.unique(masks[masks > 0], return_counts=True)
    n_touch = np.bincount(masks[touch].ravel(), minlength=int(masks.max()) + 1)[labels]
    keep_all = labels[n_touch > max_loss * n_all]
    out = masks.copy()
    out[touch & ~np.isin(masks, keep_all)] = 0
    return out


def _propagate_chunk(args):
    out_fname, t0, t1, coords_list, labels, shifts, ok, shape, shifts_z, max_overlap_fraction, min_kept_fraction = args
    import zarr
    z = zarr.open(out_fname, mode='r+')
    dropped = np.zeros((t1 - t0, len(labels)), dtype=bool)
    n_vox = np.zeros((t1 - t0, len(labels)), dtype=np.int64)
    for i, t in enumerate(range(t0, t1)):
        vol, dropped[i], n_vox[i] = place_masks_without_overlap(
            coords_list, labels, shifts[i], ok[i], shape, None if shifts_z is None else shifts_z[i],
            max_overlap_fraction=max_overlap_fraction, min_kept_fraction=min_kept_fraction)
        z[t] = vol
    return t0, dropped, n_vox


def propagate_masks_to_zarr(masks_ref: np.ndarray, shifts: np.ndarray, ok: np.ndarray, out_fname: str,
                            start: int, n_total: int, n_workers: int = 12, chunk: int = 25,
                            shifts_z: Optional[np.ndarray] = None, max_overlap_fraction: float = 0.5,
                            min_kept_fraction: float = 0.5, coords_list: Optional[list] = None,
                            labels: Optional[list] = None):
    """
    Write a label video (n_total, z, y, x) where volume t contains every reference mask moved rigidly by
    shifts[t - start, m] (y, x) and, if given, shifts_z[t - start, m] planes (rounded); masks with ok == False are
    left out. Overlaps between moved masks are checked (place_masks_without_overlap): shared voxels belong to no
    mask, masks that lose more than max_overlap_fraction of their voxels are left out of that volume, and so are
    masks that keep fewer than min_kept_fraction of their voxels (e.g. moved mostly out of the volume).
    Volumes outside [start, end) stay empty. Labels are the reference labels, identical in all volumes.

    Returns (overlap_dropped, n_voxels), both (n_t, n_masks): masks left out by these checks (use them to update
    ok, e.g. for the tracks), and the number of voxels of each mask in each volume.
    coords_list, labels: the masks as voxel coords (may overlap each other) and their labels, instead of masks_ref's
    masks (masks_ref then only gives the volume shape).
    """
    import zarr
    from skimage.measure import regionprops
    if coords_list is None:
        props = regionprops(masks_ref)
        labels = [p.label for p in props]
        coords_list = [p.coords for p in props]
    zarr.open(out_fname, mode='w', shape=(n_total,) + masks_ref.shape, chunks=(1,) + masks_ref.shape, dtype=np.uint16)
    end = start + shifts.shape[0]
    sl = lambda a: slice(a - start, min(a + chunk, end) - start)
    args = [(out_fname, a, min(a + chunk, end), coords_list, labels, shifts[sl(a)], ok[sl(a)], masks_ref.shape,
             None if shifts_z is None else shifts_z[sl(a)], max_overlap_fraction, min_kept_fraction)
            for a in range(start, end, chunk)]
    dropped = np.zeros(ok.shape, dtype=bool)
    n_vox = np.zeros(ok.shape, dtype=np.int64)
    with process_pool(n_workers) as ex:
        for t0, d, n in ex.map(_propagate_chunk, args):
            dropped[t0 - start:t0 - start + len(d)] = d
            n_vox[t0 - start:t0 - start + len(n)] = n
    return dropped, n_vox


def run_reference_segmentation(video_fname: str, start: int, end: int, out_dir, n_total: Optional[int] = None,
                               stardist_model_name: str = 'students_and_lukas_3d_zarr', max_objects: int = 220,
                               window: int = 5, tile_size: int = 128, tile_stride: int = 64,
                               min_tile_quality: float = 0.7, min_mask_quality: float = 0.5, n_workers: int = 12,
                               masks_out_fname: Optional[str] = None, tracks_out_fname: Optional[str] = None,
                               track_z: bool = True, z_block: int = 16, z_jump_penalty: float = 0.15,
                               max_overlap_fraction: float = 0.5, min_kept_fraction: float = 0.5,
                               epoch_volumes: Optional[int] = None, epoch_step: int = 100,
                               motion_model: str = 'tiles', flow_slabs: int = 6, flow_mask_patch: int = 32,
                               flow_mask_search: int = 0, anchor: str = 'start', contact_gap: bool = False,
                               flow_chain: str = 'time', flow_refine: bool = False,
                               flow_adaptive_step: Optional[float] = None, flow_z_interp: str = 'linear',
                               flow_slab_mode: str = 'chain'):
    """
    Full segmentation-only pipeline (no tracking): motion map -> motion-corrected reference -> StarDist once ->
    per-mask refinement -> propagated label video (labels identical in all volumes, so it doubles as a tracking)
    and the matching final-tracks table. Intermediate results are saved in out_dir; the label video and tracks go to
    masks_out_fname / tracks_out_fname (default: propagated_masks.zarr / tracks_propagated.h5 in out_dir).

    track_z: also follow local z motion per tile (track_tiles_z) and move the masks in z; otherwise masks keep the
    reference planes. z_jump_penalty: cost of a z change per plane (see continuous_shift_path).
    max_overlap_fraction, min_kept_fraction: overlap / edge check of the moved masks (see place_masks_without_overlap).
    epoch_volumes, epoch_step: if set (e.g. 200, 100), the masks are matched against references of overlapping epochs
    (epoch_volumes long, every epoch_step volumes) instead of the full reference, to follow slow deformation
    (mask_shifts_per_window), and tracklets are split where an epoch link is uncertain. Off by default: on two
    recordings (2026-12-03) it did not place the masks better than the full reference (worse in ~58% of the
    mask-windows where the two differ) and made the quality gate less selective; see
    docs/plan_immobilized_segmentation.md.
    motion_model: 'tiles' (rigid xy tiles, track_tiles) or 'flow' (dense optical flow chained over the window means;
    utils_reference_segmentation_flow). With 'flow', the tile grid is still used for the per-volume quality (twitch
    flags, which volumes / regions go into the reference) and the z model, both from the flow of the full MIPs; the xy
    motion of the masks and of the reference is the flow of flow_slabs overlapping slabs of planes (each slab's max
    projection has its own chained flow, interpolated between slab centres per plane: parts of the worm at different
    depths move differently, which one MIP flow cannot represent), or the MIP flow if flow_slabs < 2. The reference is
    built by warping every volume with its fields, and the mask shifts are the field averaged over each mask's voxels,
    with quality = NCC of a flow_mask_patch px patch around the mask between the warped window-mean MIP and the
    reference MIP (gate: min_mask_quality), optionally refined by a search of +-flow_mask_search px (0: no search).
    Epoch templates are not supported with 'flow'.
    anchor ('flow' only): 'start' (default) or 'middle': the window whose frame is the reference frame; the flows are
    chained forward and backward from it and the z template is taken there, so with 'middle' no volume is more than
    half the run away from the reference (half the accumulated drift at the ends).
    contact_gap: propagate the masks with a 1-px gap between touching masks (remove_contact_voxels; saved as
    masks_ref_propagated.npy), so that rounding differences between neighbours do not change their voxels.
    flow_chain ('flow' only): 'time' (default: chain consecutive windows) or 'tree' (chain along a minimum spanning
    tree of the windows by similarity, utils_reference_segmentation_flow.window_tree); flow_refine: then match every
    window directly to the anchor window (refine_to_anchor). Why (2026-12-05, flow_tests/flow_variants.py, MIPs of tail
    runs): worst 10% of volume-tiles, NCC of the warped volume with the reference, time chain -> tree + direct match:
    L24 worm6 run 3 0.43 -> 0.73, L21 worm10 run 1 0.78 -> 0.95, run 4 0.81 -> 0.98, at twice the flow time.
    flow_slab_mode ('flow' only): 'chain' (default: every slab has its own chained flow) or 'residual' (every slab
    follows the common MIP flow plus a small residual of its own against the reference slab,
    utils_reference_segmentation_flow.residual_slab_flows): independent slab chains drift apart and shear neurons
    that span two slabs (L24 worm6 run 4: adjacent slab fields > 1 px apart in 79 of 300 volumes, mostly error).
    flow_z_interp ('flow' only): 'linear' (default) or 'nearest': how the reference applies the z shifts. Most z
    shifts are fractions of a plane (median 0.1 - 0.2), and linear interpolation then mixes neighbouring planes, which
    are far apart compared with the pixels: the reference of L24 worm6 run 4 was 2 - 3% less sharp than without any
    z correction, and as sharp with 'nearest' (2026-12-05, flow_tests/rebuild_ref.py, sharp_single.py).
    flow_adaptive_step ('flow' only; e.g. 2.0): windows of `window` volumes where the field moves less than this many
    px between neighbouring windows, single volumes elsewhere (utils_reference_segmentation_flow.adaptive_nodes),
    chained along the tree and refined; everything after the flow then works per volume (window 1). Same runs: 10th
    percentile 0.97 in all of them (as single volumes everywhere), with half the flow nodes on the tail runs and none
    split in a calm run.
    """
    from pathlib import Path
    from skimage.measure import regionprops
    if motion_model not in ('tiles', 'flow'):
        raise ValueError(f"motion_model must be 'tiles' or 'flow', not {motion_model}")
    if motion_model == 'flow' and epoch_volumes:
        raise NotImplementedError("epoch_volumes is not supported with motion_model='flow'")
    if anchor not in ('start', 'middle'):
        raise ValueError(f"anchor must be 'start' or 'middle', not {anchor}")
    if anchor != 'start' and motion_model != 'flow':
        raise NotImplementedError("anchor='middle' is only implemented for motion_model='flow'")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_total = end if n_total is None else n_total
    n_t = end - start

    if track_z:
        mips, blocks = compute_mips(video_fname, start, end, n_workers=n_workers, block=z_block)
    else:
        mips, blocks = compute_mips(video_fname, start, end, n_workers=n_workers), None
    nz = zarr_reader_folder_or_zipstore(video_fname).shape[1]
    grid = TileGrid((nz,) + mips.shape[1:], size=tile_size, stride=tile_stride)
    active = active_tiles_2d(mips[:20].astype(np.float32).mean(0), grid)
    logging.info(f"{len(grid.tiles)} tiles, {active.sum()} active")
    # Global jumps (stage / sample moves) are removed per volume before the window-based tracking; ws and the mask
    # window shifts below are in that jump-corrected frame, the per-volume shifts include the offsets again
    z_window = window
    if motion_model == 'flow':
        from wbfm.utils.segmentation.util import utils_reference_segmentation_flow as F
        ws, wq, starts, vs, vq, vr, offsets, mips_c, wflows, nodes = F.estimate_flow_motion(
            mips, grid, active, window=window, anchor=anchor, chain=flow_chain, refine=flow_refine,
            adaptive_step=flow_adaptive_step)
        if nodes is not None:
            window = 1   # adaptive time resolution: per-volume fields from here on (the z model keeps z_window)
        slabs, sflows = None, None
        if flow_slabs and flow_slabs >= 2:
            slabs = F.slab_bounds(nz, int(flow_slabs))
            swm = F.slab_window_means(video_fname, start, end, window, slabs, offsets, n_workers=n_workers)
            if flow_slab_mode == 'residual':
                sflows = F.residual_slab_flows(swm, wflows, anchor=anchor, nodes=nodes)
            elif flow_slab_mode == 'chain':
                sflows = F.chained_slab_flows(swm, anchor=anchor, chain=flow_chain, refine=flow_refine, nodes=nodes)
            else:
                raise ValueError(f"Unknown flow_slab_mode {flow_slab_mode!r}; expected 'chain' or 'residual'")
            del swm
            logging.info(f"Chained flows of {len(slabs)} slabs {slabs}")
    else:
        ws, wq, starts, vs, vq, vr, offsets, mips_c = estimate_tile_motion(mips, grid, active, window=window)
        wflows = None
    s_full, q_full = fill_tile_shifts(vs, vq, grid.centers, active)
    if track_z:
        # the z model stays on windows of z_window volumes even with per-volume xy fields (adaptive): its template
        # (n_template_windows windows) and jump penalty are tuned for them; with window 1 the template was 2 single
        # volumes and z steps > 0.5 plane between volumes became 10 - 25x more frequent (2026-12-05)
        z_starts = starts if window == z_window else np.arange(0, n_t, z_window)
        zws, zwq, zprof, ztmpl = track_tiles_z(blocks, grid, active, s_full, z_starts, z_window, z_block,
                                               jump_penalty=z_jump_penalty, return_profiles=True,
                                               template_start=F.anchor_window(len(z_starts), anchor)
                                               if motion_model == 'flow' else 0)
        z_full = z_shifts_per_volume(zws, zwq, z_starts, z_window, n_t, grid.centers, active)
        logging.info(f"z motion per tile: median |dz| {np.nanmedian(np.abs(z_full)):.2f} planes, "
                     f"max {np.nanmax(np.abs(z_full)):.2f}")
    else:
        zws = zwq = np.full(ws.shape[:2], np.nan, dtype=np.float32)
        z_starts = starts
        zprof = ztmpl = np.zeros(0, dtype=np.float32)
        z_full = np.zeros(s_full.shape[:2], dtype=np.float32)
    np.savez(out_dir / 'motion.npz', window_shifts=ws, window_quality=wq, window_starts=starts, shifts=vs,
             quality=vq, residual=vr, active=active, tiles=np.array(grid.tiles), centers=grid.centers,
             start=start, end=end, z_window_shifts=zws, z_window_quality=zwq, z_shifts=z_full,
             z_window_starts=z_starts, z_window=z_window if track_z else window,
             z_window_profiles=zprof, z_template=ztmpl, z_jump_penalty=z_jump_penalty, global_offsets=offsets,
             motion_model=motion_model, anchor=anchor)
    if wflows is not None:
        # the window flows, every 4th pixel (for diagnostics; the full fields are recomputed if needed)
        np.savez_compressed(out_dir / 'flow.npz', window_flows=wflows[:, :, ::4, ::4].astype(np.float16), step=4,
                            window_starts=starts, window=window, slabs=np.array(slabs if slabs else []),
                            slab_flows=(sflows[..., ::4, ::4] if sflows is not None else np.zeros(0, np.float16)))

    use = q_full >= min_tile_quality
    s3 = np.concatenate([z_full[..., None], s_full], axis=2)
    # epochs are built from whole chunks of the reference pass: chunks no longer than the epoch step (multiple of 10)
    chunk = 50 if not epoch_volumes else int(max(10, min(50, epoch_step) // 10 * 10))
    if motion_model == 'flow':
        res = F.build_registered_reference_flow(video_fname, start, end, wflows if slabs is None else sflows, starts,
                                                window, offsets, grid, use, z_tile_shifts=z_full if track_z else None,
                                                n_workers=n_workers, chunk=chunk, slabs=slabs, z_interp=flow_z_interp)
    else:
        res = build_registered_reference(video_fname, start, end, grid, s3, use, n_workers=n_workers, chunk=chunk,
                                         return_chunks=bool(epoch_volumes))
    ref_mean, ref_wmax = res[0], res[1]
    chunks = res[3] if epoch_volumes else None
    ref_mean = np.nan_to_num(ref_mean, nan=float(np.nanmedian(ref_mean)))
    ep_starts, ep_ends = np.zeros(0, int), np.zeros(0, int)
    if epoch_volumes:
        ep_starts, ep_ends, ep_mips = epoch_reference_mips(chunks, start, end, epoch_volumes, epoch_step)
        np.savez(out_dir / 'epoch_references.npz', starts=ep_starts, ends=ep_ends, mips=ep_mips)
    del chunks
    np.save(out_dir / 'ref_mean.npy', ref_mean.astype(np.float32))
    np.save(out_dir / 'ref_wmax.npy', ref_wmax.astype(np.float32))
    if motion_model == 'flow':
        # is the motion fully corrected? max projections of the corrected / uncorrected / middle means + blur map
        from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import maxproj_check
        unc = res[3]
        chk = maxproj_check(ref_mean.max(0), unc['raw'].max(0), unc['middle'].max(0))
        from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import single_volume_sharpness
        t_anchor = start + ((end - start - 1) // 2 if anchor == 'middle' else 0)
        chk.update(single_volume_sharpness(video_fname, ref_mean, t_anchor, start, end, n_mean=end - start,
                                           offsets=offsets))
        np.savez_compressed(out_dir / 'maxproj.npz', corrected=ref_mean.max(0).astype(np.float32),
                            raw=unc['raw'].max(0).astype(np.float32), middle=unc['middle'].max(0).astype(np.float32),
                            middle_range=unc['middle_range'] + 0, start=start, end=end, **chk)
        logging.info(f"Max projection check: neuron-scale structure of the corrected mean / of the middle volumes "
                     f"median {float(chk['corrected_med']):.2f}, 10th percentile {float(chk['corrected_p10']):.2f} "
                     f"(uncorrected mean: {float(chk['raw_med']):.2f}, {float(chk['raw_p10']):.2f}); sharpness of "
                     f"the reference / of single volumes median {float(chk['single_med']):.3f}, 10th percentile "
                     f"{float(chk['single_p10']):.3f} (single volumes among themselves: "
                     f"{float(chk['floor_med']):.3f}, {float(chk['floor_p10']):.3f})")

    from wbfm.utils.segmentation.util.utils_pipeline import initialize_stardist_model, perform_post_processing_3d
    from wbfm.utils.segmentation.util.utils_model import segment_with_stardist_3d
    model = initialize_stardist_model(stardist_model_name, verbose=0)
    masks = segment_with_stardist_3d(ref_mean, model).astype(np.uint16)
    masks = perform_post_processing_3d(masks, ref_mean, to_remove_dim_slices=True, max_number_of_objects=max_objects)
    np.save(out_dir / 'masks_ref.npy', masks)
    props = regionprops(masks)
    labels = np.array([p.label for p in props])
    cents = np.array([p.centroid[1:] for p in props])
    logging.info(f"{len(labels)} masks in the reference")

    ep_kw, ep_off, ep_q = {}, np.zeros((0, len(labels), 2)), np.zeros((0, len(labels)))
    ep_link = np.zeros((0, len(labels)), dtype=np.int8)
    if epoch_volumes:
        ep_off, ep_q, ep_link = mask_offsets_per_epoch(ref_mean.max(0), ep_mips, cents)
        ep_kw = dict(epoch_mips=ep_mips, epoch_centers=(ep_starts + ep_ends - 1) / 2 - start, epoch_offsets=ep_off)
        mag = np.linalg.norm(ep_off, axis=2)
        logging.info(f"{len(ep_starts)} epoch references; mask offsets vs the full reference: median "
                     f"{np.median(mag):.2f} px, 95th percentile {np.percentile(mag, 95):.2f} px, max {mag.max():.1f} px; "
                     f"placed by a direct match {np.mean(ep_link == EPOCH_DIRECT):.3f}, chained "
                     f"{np.mean(ep_link == EPOCH_CHAINED):.3f}, not matched {np.mean(ep_link == EPOCH_KEPT):.3f}")
    if motion_model == 'flow':
        feet = [np.unique(p.coords[:, 1:], axis=0) for p in props]
        mws, mwq = F.mask_shifts_from_flow(mips_c, starts, window, ref_mean.max(0), cents, feet, wflows,
                                           patch=flow_mask_patch, search_radius=flow_mask_search, slab_flows=sflows,
                                           slabs=slabs, mask_coords=[p.coords for p in props], nz=nz)
        del wflows, sflows
    else:
        mws, mwq = mask_shifts_per_window(mips_c, starts, window, ref_mean.max(0), cents, ws, grid.centers, active,
                                          **ep_kw)
    wc = starts + (window - 1) / 2
    tt = np.arange(n_t)
    shifts = np.stack([np.stack([np.interp(tt, wc, mws[:, m, c]) for c in range(2)], -1)
                       for m in range(len(labels))], 1) + offsets[:, None, :]
    # quality of the window whose middle is nearest (searchsorted alone took the next window for the second half)
    nearest_w = np.abs(wc[None, :] - tt[:, None]).argmin(axis=1)
    ok = (mwq[nearest_w] >= min_mask_quality) & ~np.isnan(shifts[..., 0])
    twitch = twitch_flags(cents, grid.centers, active, vq, vr)
    logging.info(f"Twitch flags on {twitch.mean():.4f} of mask-volumes")
    ok &= ~twitch
    # ok already includes the twitch flags; they are also saved separately (why a mask is left out), together with
    # the per-volume quality that becomes the tracks' likelihood
    # z: from the tiles at the mask's xy position in the reference (the local z motion of that part of the worm)
    shifts_z = z_shifts_at(cents, z_full, grid.centers)
    masks_out_fname = str(out_dir / 'propagated_masks.zarr') if masks_out_fname is None else str(masks_out_fname)
    masks_prop = masks
    if contact_gap:
        masks_prop = remove_contact_voxels(masks)
        np.save(out_dir / 'masks_ref_propagated.npy', masks_prop)
        logging.info(f"Contact gap: {int(((masks > 0) & (masks_prop == 0)).sum())} of {int((masks > 0).sum())} mask "
                     f"voxels removed")
    overlap, n_voxels = propagate_masks_to_zarr(masks_prop, shifts, ok, masks_out_fname, start, n_total,
                                                n_workers=n_workers, shifts_z=shifts_z,
                                                max_overlap_fraction=max_overlap_fraction,
                                                min_kept_fraction=min_kept_fraction)
    ok &= ~overlap
    sizes = np.array([p.area for p in regionprops(masks_prop)])
    lost = 1 - n_voxels[ok] / np.broadcast_to(sizes, ok.shape)[ok] if ok.any() else np.zeros(0)
    logging.info(f"Overlap / edge check: {overlap.mean():.4f} of mask-volumes left out, median voxel loss of the others "
                 f"{np.median(lost) if len(lost) else 0:.3f} (95th percentile {np.percentile(lost, 95) if len(lost) else 0:.3f})")
    np.savez(out_dir / 'mask_shifts.npz', labels=labels, centroids=cents, window_shifts=mws, window_quality=mwq,
             shifts=shifts, ok=ok, twitch=twitch, overlap=overlap, n_voxels=n_voxels, quality=mwq[nearest_w],
             window=window, shifts_z=shifts_z, epoch_offsets=ep_off, epoch_quality=ep_q, epoch_link=ep_link,
             epoch_starts=ep_starts, epoch_ends=ep_ends)
    logging.info(f"Propagated {len(labels)} masks; present in {ok.mean():.3f} of mask-volumes")
    df_tracks = tracks_from_propagation(masks_prop, labels, shifts, ok, mwq[nearest_w], start, n_total,
                                        shifts_z=shifts_z, n_voxels=n_voxels)
    tracks_out_fname = out_dir / 'tracks_propagated.h5' if tracks_out_fname is None else Path(tracks_out_fname)
    tracks_out_fname.parent.mkdir(parents=True, exist_ok=True)
    df_tracks.to_hdf(tracks_out_fname, key='df_with_missing')
    return masks_out_fname


def tracks_from_propagation(masks_ref: np.ndarray, labels: np.ndarray, shifts: np.ndarray, ok: np.ndarray,
                            quality: np.ndarray, start: int, n_total: int, shifts_z: Optional[np.ndarray] = None,
                            n_voxels: Optional[np.ndarray] = None, centroids: Optional[dict] = None):
    """
    Final-tracks DataFrame (same layout as 3-tracking/postprocessing/combined_3d_tracks.h5) from propagated masks.

    Every reference mask is one neuron (neuron_001, ... in label order) whose identity is fixed by construction.
    Per volume: z, x, y (pipeline convention: x = image axis 1, y = image axis 2) = reference centroid + shift
    (z: + shifts_z, the same rounded plane shift as in the propagated label video, if given),
    likelihood = local match quality, raw_segmentation_id = the mask label in the propagated label video, and
    volume = mask size (n_voxels[t, m] if given: the voxels left after the overlap check, else the reference size). Volumes where the mask is left out (ok == False) or outside [start, start + n_t) are NaN.
    Use together with the propagated label video as raw segmentation; the traces step then matches by index.

    shifts: (n_t, n_masks, 2) as (axis1, axis2); ok, quality: (n_t, n_masks).
    centroids: label -> reference centroid (z, axis1, axis2), instead of masks_ref's (then n_voxels is required).
    """
    import pandas as pd
    from skimage.measure import regionprops
    props = {} if centroids is not None else {p.label: p for p in regionprops(masks_ref)}
    n_t = shifts.shape[0]
    index = np.arange(n_total)
    cols, data = [], []
    for m, lab in enumerate(labels):
        p = props.get(int(lab))
        cz, c1, c2 = p.centroid if centroids is None else centroids[int(lab)]
        valid = np.zeros(n_total, bool)
        valid[start:start + n_t] = ok[:, m]
        full = lambda v: np.concatenate([np.full(start, np.nan), v, np.full(n_total - start - n_t, np.nan)])
        dz = np.zeros(n_t) if shifts_z is None else np.round(shifts_z[:, m])
        z = np.where(valid, full(cz + dz), np.nan)
        x = np.where(valid, full(c1 + shifts[:, m, 0]), np.nan)
        y = np.where(valid, full(c2 + shifts[:, m, 1]), np.nan)
        lik = np.where(valid, full(quality[:, m]), np.nan)
        seg_id = np.where(valid, float(lab), np.nan)
        size = np.full(n_t, float(p.area)) if n_voxels is None else n_voxels[:, m].astype(float)
        vol = np.where(valid, full(size), np.nan)
        name = f"neuron_{m + 1:03d}"
        for c, v in zip(['z', 'x', 'y', 'likelihood', 'raw_segmentation_id', 'volume'], [z, x, y, lik, seg_id, vol]):
            cols.append((name, c))
            data.append(v)
    df = pd.DataFrame(np.array(data).T, index=index, columns=pd.MultiIndex.from_tuples(cols, names=[None, 'coords']))
    return df


def identity_tracks_from_saved_outputs(refseg_dir, n_total: Optional[int] = None):
    """
    Rebuild the final-tracks table of `run_reference_segmentation` from its saved intermediate results in refseg_dir
    (masks_ref.npy, mask_shifts.npz, motion.npz), i.e. exactly what step 1 wrote as final tracks, independently of
    any later change to the project's final tracks (e.g. after manual correction).

    Older mask_shifts.npz files lack the per-volume quality; it is then recomputed from window_quality and the window
    starts in motion.npz, as run_reference_segmentation did when it wrote them (next window, searchsorted).
    n_total: number of volumes of the table (default: start + number of propagated volumes, as in the pipeline step)
    """
    from pathlib import Path
    import pandas as pd
    refseg_dir = Path(refseg_dir)
    if (refseg_dir / 'segments.npz').exists():   # segment-wise run: the stitched tracks are saved as such
        return pd.read_hdf(refseg_dir / 'tracks_stitched.h5')
    ms = np.load(refseg_dir / 'mask_shifts.npz')
    masks_ref = np.load(refseg_dir / ('masks_ref_propagated.npy' if (refseg_dir / 'masks_ref_propagated.npy').exists()
                                      else 'masks_ref.npy'))
    motion = np.load(refseg_dir / 'motion.npz')
    shifts, ok, labels = ms['shifts'], ms['ok'], ms['labels']
    n_t = shifts.shape[0]
    start = int(motion['start'])
    if 'quality' in ms.files:
        quality = ms['quality']
    else:
        starts = motion['window_starts']
        window = int(ms['window']) if 'window' in ms.files else \
            (int(starts[1] - starts[0]) if len(starts) > 1 else n_t)
        wc = starts + (window - 1) / 2
        nearest_w = np.clip(np.searchsorted(wc, np.arange(n_t)), 0, len(wc) - 1)
        quality = ms['window_quality'][nearest_w]
    n_total = start + n_t if n_total is None else n_total
    shifts_z = ms['shifts_z'] if 'shifts_z' in ms.files else None
    n_voxels = ms['n_voxels'] if 'n_voxels' in ms.files else None   # older outputs: no overlap check
    return tracks_from_propagation(masks_ref, labels, shifts, ok, quality, start, n_total, shifts_z=shifts_z,
                                   n_voxels=n_voxels)


def reference_segmentation_dir(segment_cfg):
    """Folder with the intermediate results of the reference segmentation (<output_folder>/reference_segmentation)."""
    from pathlib import Path
    out_dir = segment_cfg.resolve_relative_path(segment_cfg.config['output_folder'], prepend_subfolder=False)
    return Path(out_dir) / 'reference_segmentation'


def write_reference_tracklets_using_config(project_cfg, df_tracks=None, check_final_tracks: bool = True):
    """
    Tracklets and tracklet matches for a `reference_propagation` project, so that the tracklet machinery (trace
    explorer GUI with tracklets, manual correction, 3b+update_after_manual_annotation.py) works although steps 2 and 3
    are skipped. One tracklet per neuron and run of volumes where its mask is present; it is split wherever the mask
    is left out (mask_shifts.npz `ok` == False: twitches and poorly matched windows), and at epoch boundaries where
    the mask's identity across the boundary is not certain (epoch_split_volumes). Every tracklet is matched to its
    neuron, so final tracks rebuilt from tracklets + matches equal the identity tracks.

    Called at the end of step 1; can be rerun on a finished project (only the step-1 outputs and the segmentation
    metadata are needed, step 1 is not rerun).

    df_tracks: identity tracks (default: rebuilt from the saved step-1 outputs, see identity_tracks_from_saved_outputs)
    check_final_tracks: if df_tracks is rebuilt, compare it with the project's current final tracks and warn if they
        differ (expected only after manual correction)

    Returns (tracklets filename, matches filename); see save_tracklets_and_matches_using_config for the config keys.
    """
    from wbfm.utils.segmentation.util.utils_metadata import DetectedNeurons
    from wbfm.utils.tracklets.utils_identity_tracklets import tracklets_from_identity_tracks, \
        save_tracklets_and_matches_using_config
    segment_cfg = project_cfg.get_segmentation_config()
    if df_tracks is None:
        refseg_dir = reference_segmentation_dir(segment_cfg)
        project_cfg.logger.info(f"Rebuilding the identity tracks from {refseg_dir}")
        df_tracks = identity_tracks_from_saved_outputs(refseg_dir)
        if check_final_tracks:
            _compare_with_final_tracks(project_cfg, df_tracks)
    metadata = DetectedNeurons(segment_cfg.resolve_relative_path_from_config('output_metadata'))
    split_before = None
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import segment_split_volumes
    seg_splits = segment_split_volumes(reference_segmentation_dir(segment_cfg))
    ms_fname = reference_segmentation_dir(segment_cfg) / 'mask_shifts.npz'
    if seg_splits is not None:
        split_before = seg_splits
        project_cfg.logger.info(f"Segment-wise reference segmentation: tracklets split at every segment boundary "
                                f"({len(next(iter(seg_splits.values()), []))} boundaries)")
    elif ms_fname.exists():
        ms = np.load(ms_fname)
        if 'epoch_link' in ms.files and len(ms['epoch_starts']) > 1:
            per_mask = epoch_split_volumes(ms['epoch_link'], ms['epoch_starts'], ms['epoch_ends'])
            split_before = {f"neuron_{m + 1:03d}": v for m, v in enumerate(per_mask)}
            n_split = sum(len(v) for v in per_mask)
            project_cfg.logger.info(f"Splitting tracklets at {n_split} uncertain epoch boundaries "
                                    f"({len(ms['epoch_starts']) - 1} boundaries x {len(per_mask)} masks)")
    df_tracklets, global2tracklet = tracklets_from_identity_tracks(df_tracks, metadata, split_before=split_before)
    return save_tracklets_and_matches_using_config(project_cfg, df_tracklets, global2tracklet)


def _compare_with_final_tracks(project_cfg, df_tracks) -> Optional[bool]:
    import pandas as pd
    from pathlib import Path
    fname = project_cfg.get_tracking_config().resolve_relative_path_from_config('final_3d_tracks_df')
    if fname is None or not Path(fname).exists():
        project_cfg.logger.info("No final tracks to compare the rebuilt identity tracks with")
        return None
    df_final = pd.read_hdf(fname)
    same = df_final.shape[0] == df_tracks.shape[0] and set(df_tracks.columns).issubset(df_final.columns)
    if same:
        a = df_final[df_tracks.columns].to_numpy(dtype=float)
        same = bool(np.allclose(a, df_tracks.to_numpy(dtype=float), equal_nan=True))
    if same:
        project_cfg.logger.info(f"The rebuilt identity tracks equal the final tracks in {fname}")
    else:
        project_cfg.logger.warning(f"The final tracks in {fname} differ from the identity tracks of step 1 (expected "
                                   f"after manual correction); tracklets are made from the step-1 identity tracks")
    return same


def create_project_from_reference_segmentation(src_project_config: str, refseg_dir: str, target_parent: str,
                                               target_suffix: str = '_refseg', num_frames: Optional[int] = None):
    """
    Make a test project whose raw segmentation and final tracks come from run_reference_segmentation, so that the
    normal traces step (step 4) can run on it. Config files are copied with make_project_like; the preprocessed
    videos stay in (and are read from) the source project. Nothing in the source project is modified.

    num_frames: set the project's number of volumes (e.g. to drop a final part without signal); default: all.
    Returns the new project_config.yaml path.
    """
    import shutil
    import zarr
    from pathlib import Path
    from wbfm.utils.projects.project_config_classes import make_project_like, ModularProjectConfig
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.segmentation.util.utils_metadata import calc_metadata_full_video

    refseg_dir = Path(refseg_dir)
    make_project_like(str(src_project_config), str(target_parent), steps_to_keep=['preprocessing'],
                      target_suffix=target_suffix, verbose=0)
    new_dir = Path(target_parent) / (Path(src_project_config).parent.name + target_suffix)
    new_cfg_fname = new_dir / 'project_config.yaml'
    cfg = ModularProjectConfig(str(new_cfg_fname))
    if num_frames is not None:
        cfg.config.setdefault('deprecated_dataset_params', {})['num_frames'] = int(num_frames)
        cfg.update_self_on_disk()

    # Raw segmentation = propagated label video (labels are identities)
    seg_cfg = cfg.get_segmentation_config()
    masks_fname = Path(seg_cfg.resolve_relative_path_from_config('output_masks'))
    if masks_fname.exists():
        shutil.rmtree(masks_fname)
    shutil.copytree(refseg_dir / 'propagated_masks.zarr', masks_fname)

    # Segmentation metadata, computed like the normal segmentation step (on the red channel)
    p = ProjectData.load_final_project_data(str(new_cfg_fname))
    masks = zarr.open(str(masks_fname), mode='r')
    n = masks.shape[0] if num_frames is None else min(int(num_frames), masks.shape[0])
    calc_metadata_full_video(list(range(n)), masks, p.red_data,
                             seg_cfg.resolve_relative_path_from_config('output_metadata'))

    # Final tracks (highest precedence 'automatic' slot)
    track_cfg = cfg.get_tracking_config()
    tracks_fname = Path(track_cfg.resolve_relative_path_from_config('final_3d_tracks_df'))
    tracks_fname.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(refseg_dir / 'tracks_propagated.h5', tracks_fname)
    return new_cfg_fname


def dense_shift_field(shifts_t: np.ndarray, centers: np.ndarray, active: np.ndarray, shape_yx, step: int = 16,
                      power: float = 4.0) -> np.ndarray:
    """
    Smooth per-pixel shift field (2, ny, nx) (axis1, axis2) for one volume, interpolated from the active tiles'
    shifts (inverse-distance weighting on a coarse grid, then bilinear upsampling). Unlike blending rigid tiles,
    every pixel gets one shift, so tiles moving differently do not produce double images.
    """
    ny, nx = shape_yx
    gy = np.arange(0, ny + step, step, dtype=np.float64)
    gx = np.arange(0, nx + step, step, dtype=np.float64)
    pts = np.stack(np.meshgrid(gy, gx, indexing='ij'), -1).reshape(-1, 2)
    s = np.where(active[:, None], shifts_t, np.nan)
    q = np.where(active, 1.0, np.nan)
    coarse, _ = interpolate_shift_at(pts, centers, s, q, power=power)
    coarse = np.nan_to_num(coarse).reshape(len(gy), len(gx), 2)
    out = np.empty((2, ny, nx), dtype=np.float32)
    from wbfm.utils.segmentation.util.utils_reference_segmentation_flow import upsample_grid
    for c in range(2):
        out[c] = upsample_grid(coarse[..., c], step, (ny, nx))
    return out


def _correct_chunk(args):
    video_fname, out_fname, t0, t1, shifts, centers, active, start = args
    import zarr
    video = zarr_reader_folder_or_zipstore(video_fname)
    out = zarr.open(out_fname, mode='r+')
    ny, nx = video.shape[2:]
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float32), np.arange(nx, dtype=np.float32), indexing='ij')
    for t in range(t0, t1):
        vol, video = _read_volume(video_fname, video, t)
        field = dense_shift_field(shifts[t - t0], centers, active, (ny, nx))
        coords = np.stack([yy + field[0], xx + field[1]])
        bg = float(np.median(vol))
        corrected = np.empty_like(vol)
        for z in range(vol.shape[0]):
            corrected[z] = np.round(ndimage.map_coordinates(vol[z].astype(np.float32), coords, order=1,
                                                            mode='constant', cval=bg)).astype(vol.dtype)
        out[t - start] = corrected
    return t0


def write_motion_corrected_video(video_fname: str, start: int, end: int, shifts: np.ndarray, centers: np.ndarray,
                                 active: np.ndarray, out_fname: str, n_workers: int = 12, chunk: int = 25):
    """
    Warp every volume in [start, end) into the reference frame: corrected_t(r) = volume_t(r + s_t(r)) with the dense
    field from the per-volume tile shifts (n_t, n_tiles, 2). z is not corrected. Written as a zarr (n_t, z, y, x).
    """
    import zarr
    video = zarr_reader_folder_or_zipstore(video_fname)
    zarr.open(out_fname, mode='w', shape=(end - start,) + video.shape[1:], chunks=(1,) + video.shape[1:],
              dtype=video.dtype)
    args = [(video_fname, out_fname, a, min(a + chunk, end), shifts[a - start:min(a + chunk, end) - start],
             centers, active, start) for a in range(start, end, chunk)]
    with process_pool(n_workers) as ex:
        list(ex.map(_correct_chunk, args))
    return out_fname


def segment_video_using_reference(preprocessing_cfg, segment_cfg, project_cfg, continue_from_frame=None,
                                  DEBUG: bool = False) -> None:
    """
    Pipeline step 1 for segment_config `segmentation_type: reference_propagation` (immobilized recordings).

    Writes the propagated label video to `output_masks` and its metadata to `output_metadata` (same files and
    metadata calculation as the 3d segmentation), intermediate results to `<output_folder>/reference_segmentation`,
    and, if `write_identity_tracks` (default True), the matching final tracks to the tracking config's
    `final_3d_tracks_df`, so that steps 2-3 can be skipped and step 4 run directly. In that case tracklets and
    tracklet matches are written as well (`write_reference_tracklets_using_config`), for the GUI and manual
    correction.

    Optional settings in segment_config, under `reference_segmentation_params` (defaults in brackets):
        window [5], tile_size [128], tile_stride [64], min_tile_quality [0.7], min_mask_quality [0.5],
        n_workers [12], write_identity_tracks [True], track_z [True] (follow local z motion), z_block [16],
        z_jump_penalty [0.15] (cost per plane of a z change; see continuous_shift_path),
        max_number_of_objects [220] (masks kept in the reference; immobilized recordings including the tail),
        max_overlap_fraction [0.5] (overlap check; see place_masks_without_overlap),
        Defaults = the final pipeline (2026-12-06, all 561 and 488 / 505 recordings): flow motion model, middle-anchored
        runs of 150 volumes overlapping by 150, adaptive time resolution, residual slab fields, contact gap.
        motion_model ['flow'] (dense optical flow; 'tiles': rigid tiles, the first model; see
        run_reference_segmentation), flow_slabs [6], flow_mask_patch [32], flow_mask_search [0],
        anchor ['middle'] ('start': reference frame at the first window),
        contact_gap [True] (1-px gap between touching masks, see remove_contact_voxels),
        flow_chain ['tree'] ('time': chain the window flows in time), flow_refine [True] (match every window
        directly to the reference window after the chain; both only used when flow_adaptive_step is null, which always
        uses tree + refine; see run_reference_segmentation),
        flow_adaptive_step [2.0] (time resolution adapted to the motion, single volumes where the field moves more
        than this many px between windows; null: fixed windows; see run_reference_segmentation),
        flow_z_interp ['linear'] ('nearest': the reference takes the nearest plane for the z shifts instead of mixing
        neighbouring planes; see run_reference_segmentation),
        flow_slab_mode ['residual'] (slab fields = the common MIP field + a small per-slab residual against the
        reference slab; 'chain': an independent chain per slab; see run_reference_segmentation),
        segment_volumes [150] (one reference per run of that many volumes, linked; null: one reference for the whole
        recording; see utils_reference_segmentation_segments), segment_overlap [150] (= segment_volumes: every volume
        is in two runs, which the traces step crossfades), segment_min_iou [0.3],
        segment_link_volumes [30] (overlap volumes used for the links, evenly spaced),
        segment_link_reid [None] (e.g. ['superglue', 'barlow']: re-ID check of the links, see
        utils_reference_segmentation_reid), segment_mask_shapes ['shared'] (one mask shape per neuron in all
        segments; 'per_segment': each segment's own masks, the traces step at the segment switches),
        segment_shared_overlap ['reference'] (conflicts of the shared shapes resolved in each segment's reference;
        'volume': in each moved volume), segment_shared_max_dev [[1, 1, 1]] ((z, y, x) px: how far the continuous
        placement of a shared shape may be from the segment's own mask before the mask is re-anchored on it),
        segment_link_gated [True] (link IoU only over the volumes where both masks pass their run's gate),
        segment_shared_cut_overlaps [True] (cut the overlaps of the shared shapes in any segment from all segments),
        segment_blend_traces [True] (shared masks over each whole run; the traces step crossfades the runs,
        utils_reference_segmentation_segments.blend_segment_traces),
        segment_carry_runs [0] (carry every neuron with the flow into up to this many runs on each side of the runs
        that segmented it, where the flow agrees with the neighbouring landmarks; carry_unlinked_masks),
        segment_carry_max_landmark_error [1.0] (px),
        segment_carry_rescue_prob [None] (e.g. 0.3: place a carried neuron on a StarDist object of the run's reference
        down to this probability where one lies at the carried place; stardist_candidates)
    postprocessing_params.max_number_of_objects is not used here: its default (180) is meant for moving recordings.
    """
    from pathlib import Path
    import zarr
    from wbfm.utils.segmentation.util.utils_config_files import _unpack_config_file
    from wbfm.utils.segmentation.util.utils_metadata import calc_metadata_full_video
    from wbfm.utils.projects.finished_project_data import ProjectData

    if continue_from_frame is not None:
        raise NotImplementedError("continue_from_frame is not supported for reference_propagation")
    (mask_fname, metadata_fname, stardist_model_name, verbose, video_path, _, _, sum_red_and_green,
     segment_on_green) = _unpack_config_file(preprocessing_cfg, segment_cfg, project_cfg, DEBUG)
    if sum_red_and_green:
        raise NotImplementedError("sum_red_and_green_channels is not supported for reference_propagation")
    params = segment_cfg.config.get('reference_segmentation_params', None) or {}
    max_objects = params.get('max_number_of_objects', 220) or 220

    preprocessing = project_cfg.get_preprocessing_class()
    video_fname = preprocessing.get_path_to_preprocessed_data(red_not_green=not segment_on_green)
    video_fname = str(Path(project_cfg.project_dir) / video_fname) if not Path(video_fname).is_absolute() \
        else str(video_fname)
    num_frames = zarr_reader_folder_or_zipstore(video_fname).shape[0]
    if project_cfg.num_frames is not None:
        num_frames = min(num_frames, int(project_cfg.num_frames))
    if DEBUG:
        num_frames = min(num_frames, 50)

    out_dir = Path(segment_cfg.resolve_relative_path(segment_cfg.config['output_folder'], prepend_subfolder=False))
    out_dir = out_dir / 'reference_segmentation'
    abs_mask_fname = segment_cfg.resolve_relative_path(mask_fname, prepend_subfolder=False)
    tracks_fname = None
    if params.get('write_identity_tracks', True):
        tracking_cfg = project_cfg.get_tracking_config()
        if not tracking_cfg.config.get('final_3d_tracks_df', None):
            # Fresh projects have no final tracks yet; use the same name as the usual tracking pipeline
            tracking_cfg.config['final_3d_tracks_df'] = '3-tracking/postprocessing/combined_3d_tracks.h5'
            tracking_cfg.update_self_on_disk()
        tracks_fname = tracking_cfg.resolve_relative_path_from_config('final_3d_tracks_df')
    project_cfg.logger.info(f"Reference segmentation of {video_fname} (volumes 0-{num_frames}); "
                            f"intermediate results in {out_dir}")
    run_kw = dict(stardist_model_name=stardist_model_name, max_objects=max_objects,
                  window=params.get('window', 5), tile_size=params.get('tile_size', 128),
                  tile_stride=params.get('tile_stride', 64),
                  min_tile_quality=params.get('min_tile_quality', 0.7),
                  min_mask_quality=params.get('min_mask_quality', 0.5),
                  n_workers=params.get('n_workers', 12),
                  track_z=params.get('track_z', True), z_block=params.get('z_block', 16),
                  z_jump_penalty=params.get('z_jump_penalty', 0.15),
                  max_overlap_fraction=params.get('max_overlap_fraction', 0.5),
                  min_kept_fraction=params.get('min_kept_fraction', 0.5),
                  epoch_volumes=params.get('epoch_volumes', None),
                  epoch_step=params.get('epoch_step', 100),
                  motion_model=params.get('motion_model', 'flow') or 'flow',
                  flow_slabs=params.get('flow_slabs', 6),
                  flow_mask_patch=params.get('flow_mask_patch', 32),
                  flow_mask_search=params.get('flow_mask_search', 0),
                  anchor=params.get('anchor', 'middle') or 'middle',
                  contact_gap=bool(params.get('contact_gap', True)),
                  flow_chain=params.get('flow_chain', 'tree') or 'tree',
                  flow_refine=bool(params.get('flow_refine', True)),
                  flow_adaptive_step=params.get('flow_adaptive_step', 2.0),
                  flow_z_interp=params.get('flow_z_interp', 'linear') or 'linear',
                  flow_slab_mode=params.get('flow_slab_mode', 'residual') or 'residual',
                  masks_out_fname=abs_mask_fname, tracks_out_fname=tracks_fname)
    if params.get('segment_volumes', 150):
        # one reference per segment of the recording, linked by mask overlap (utils_reference_segmentation_segments)
        from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import \
            run_reference_segmentation_in_segments
        run_reference_segmentation_in_segments(video_fname, 0, num_frames, out_dir, n_total=num_frames,
                                               segment_volumes=int(params.get('segment_volumes', 150)),
                                               overlap=int(params.get('segment_overlap', 150)),
                                               min_iou=float(params.get('segment_min_iou', 0.3)),
                                               link_volumes=params.get('segment_link_volumes', 30),
                                               link_reid=params.get('segment_link_reid', None),
                                               mask_shapes=params.get('segment_mask_shapes', 'shared') or 'shared',
                                               shared_overlap=params.get('segment_shared_overlap', 'reference') or 'reference',
                                               shared_max_dev=params.get('segment_shared_max_dev', None) or (1, 1, 1),
                                               link_gated=bool(params.get('segment_link_gated', True)),
                                               shared_cut_overlaps=bool(params.get('segment_shared_cut_overlaps', True)),
                                               blend_traces=bool(params.get('segment_blend_traces', True)),
                                               carry_runs=int(params.get('segment_carry_runs', 0) or 0),
                                               carry_kwargs=dict(max_landmark_error=float(params.get(
                                                   'segment_carry_max_landmark_error', 1.0)),
                                                   rescue_prob=params.get('segment_carry_rescue_prob', None)),
                                               reid_kwargs=dict(alpha=float(preprocessing_cfg.config.get(
                                                   'alpha_red', None) or 0.0236)), **run_kw)
    else:
        run_reference_segmentation(video_fname, 0, num_frames, out_dir, n_total=num_frames, **run_kw)
    segment_cfg.update_self_on_disk()
    try:
        from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import save_maxproj_diagnostic
        save_maxproj_diagnostic(out_dir, title=Path(project_cfg.project_dir).name)
    except Exception as e:   # a diagnostic only: never fail the segmentation for it
        project_cfg.logger.warning(f"Max projection check failed: {e!r}")

    # Metadata exactly as for the 3d segmentation (on the red channel)
    project_dat = ProjectData.load_final_project_data_from_config(project_cfg)
    masks_zarr = zarr.open(abs_mask_fname, mode='r')
    calc_metadata_full_video(list(range(num_frames)), masks_zarr, project_dat.red_data,
                             segment_cfg.resolve_relative_path(metadata_fname, prepend_subfolder=False))

    # Tracklets + matches for the GUI and manual correction (they need the metadata written just above)
    if tracks_fname is not None:
        import pandas as pd
        write_reference_tracklets_using_config(project_cfg, df_tracks=pd.read_hdf(tracks_fname))
    project_cfg.logger.info(f"Done with reference segmentation: {abs_mask_fname}"
                            + (f"; identity tracks and tracklets: {tracks_fname}" if tracks_fname else ""))
