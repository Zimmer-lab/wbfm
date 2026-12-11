"""
Reference segmentation of (nearly) immobilized recordings without a static reference channel: the volumes are
registered to a motion-corrected reference image, StarDist segments that reference once, and the masks are moved into
every volume. Labels are identical in all volumes, so the result is also a tracking (no tracklets / matching needed).

With segmentation_params.sum_red_and_green_channels enabled, motion is estimated on the voxel-wise sum of the two
preprocessed channels and StarDist segments the registered mean of that sum. Step 4 measures each channel separately.

The pipeline step (segment_video_using_reference; its defaults are what all final 561 and 488 / 505 projects ran with):
    1. The recording is cut into overlapping runs (segment_volumes 150, overlap 150: runs of 300 volumes every 150),
       each processed by run_reference_segmentation with its reference frame in its middle (anchor 'middle'), so no
       volume is more than ~half a run from its reference (utils_reference_segmentation_segments).
    2. Per run, the motion (utils_reference_segmentation_flow, motion_model 'flow'): whole-field jumps are removed per
       volume (global_offsets_per_volume); dense optical flow (Farneback) on z max projections, with a time resolution
       adapted to the motion (flow_adaptive_step 2.0: blocks of `window` volumes where the field moves little, single
       volumes elsewhere), chained along a similarity tree from the anchor and refined by a direct match to it; per
       slab of planes a small residual field on top of the common one (flow_slab_mode 'residual', flow_slabs 6). A
       grid of overlapping xy tiles gives the per-volume match quality (twitch flags, reference weights) and the local
       z motion (track_tiles_z, track_z).
    3. Reference: every volume warped into the anchor frame with its fields, averaged with the tile quality weights;
       StarDist once on it (the brightest max_objects masks).
    4. Each mask is moved by the field averaged over its voxels (and the z shift at its centroid); it is left out of a
       volume where the patch around it matches the reference poorly (min_mask_quality), its tile twitches, or it
       overlaps other moved masks too much (place_masks_without_overlap). Touching masks get a 1-px gap first
       (contact_gap).
    5. The runs are linked by the IoU of their masks in the shared volumes (only where both pass their gate);
       every neuron gets one mask shape in all runs (shared shapes, placed continuously at the switches) and the runs
       are propagated again with them. The stitched label video and identity tracks switch run half-way between the
       run middles; tracklets are split at every switch for checking in the GUI.
    6. Step 4 (traces) crossfades the two runs that cover a volume and measures each run's masks at their continuous
       (sub-pixel) place with all their voxels (blend_segment_traces; traces config reference_traces).

Alternatives kept as options (reference_segmentation_params; see segment_video_using_reference):
    - motion_model 'tiles': rigid 128 px tiles followed through window means (track_tiles, refine_per_volume,
      mask_shifts_per_window, build_registered_reference). Cheaper than the flow; enough for near-rigid motion, but a
      tile cannot follow a head that bends or compresses within it. Only with anchor 'start'.
    - segment_volumes null: one reference for the whole recording (short recordings; in 15 - 20 min recordings masks
      drift off their neurons late in the recording because the worm slowly deforms).
    - flow_adaptive_step null: fixed windows of `window` volumes, chained in time (flow_chain 'time', half the flow
      time) or along the tree (flow_chain 'tree', flow_refine); flow_slab_mode 'chain' (an independent chain per slab,
      for layers that move very differently; otherwise they shear neurons that span two slabs); flow_z_interp
      'nearest'; flow_mask_search (a local search per mask after the flow; no gain here); contact_gap false.
    - Segment runs: carrying neurons into runs that did not segment them (segment_carry_runs) and a re-ID check of the
      links (segment_link_reid); see utils_reference_segmentation_segments / _reid.
    - Gates added 2026-12-07, off by default until tested on noisy recordings: z_support_min_quality (unreliable z
      matches leave tiles out of the reference and masks out of volumes) and mask_depth_min_corr (each mask's patch
      in its own plane vs the moved volume); flow_z_edge 'drop' (no weight for z samples outside the volume); see
      run_reference_segmentation. Step 4: traces config reference_traces blend_gate (blend_segment_traces).

Shift convention: s[t, tile] (z, y, x) such that volume_t(r + s) ~ reference(r) for r in the tile (fields likewise).

The "Why" notes cite experiment scripts as flow_tests/...: these are in the git history under
experiments/immobilized_segmentation/ (commit ea3edca3, removed again in the next commit).
"""
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from tempfile import TemporaryDirectory
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation

from wbfm.utils.external.utils_zarr import SummedZarrVideos, ZarrVideoSource, zarr_reader_folder_or_zipstore
from wbfm.utils.general.utils_filenames import atomic_output_path


class StageTimer:
    """Report each stage to the same project log as the run progress."""

    def __init__(self, logger):
        self.logger = logger
        self.stage = None

    def start(self, stage):
        self.finish()
        self.stage = stage
        self.started = time.monotonic()
        self.logger.info(f"{stage} started")

    def finish(self):
        if self.stage is not None:
            self.logger.info(f"{self.stage} complete ({time.monotonic() - self.started:.1f}s)")
            self.stage = None


@dataclass
class TileGrid:
    shape: Tuple[int, int, int]  # (z, y, x) of the full volume
    size: int = 128
    stride: int = 64

    def __post_init__(self):
        self.size = min(self.size, *self.shape[1:])
        if self.size <= 0 or self.stride <= 0:
            raise ValueError("The tile size, stride and image dimensions must be positive")
        self.stride = min(self.stride, self.size)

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


def _ncc(a, b, valid=None):
    if valid is not None:
        a, b = a[valid], b[valid]
        if a.size < min(100, valid.size):  # small tiles need their entire area in bounds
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


def compute_mips(video_fname: ZarrVideoSource, start: int, end: int, n_workers: int = 12, chunk: int = 25,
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
    ret = phase_cross_correlation(template, ext, upsample_factor=upsample, normalization=None)
    ret = ret[0] if isinstance(ret, tuple) else ret
    return -np.asarray(ret, dtype=np.float32)


def active_tiles_2d(mean_mip: np.ndarray, grid: TileGrid, min_peaks: int = 2, k_noise: float = 8.0,
                    k_raw: float = 10.0, border: int = 16, intensity_unit: float = 1.0) -> np.ndarray:
    """
    Tiles with enough structure to track: at least min_peaks neuron-like local maxima in the DoG-filtered image
    (above k_noise robust noise levels). Counting peaks rather than bright area keeps thin, sparse structures such as
    the ventral cord trackable.
    """
    from skimage.feature import peak_local_max
    d = dog2d(mean_mip)
    noise = 1.4826 * np.median(np.abs(d - np.median(d)))
    peaks = peak_local_max(d, min_distance=4, threshold_abs=k_noise * max(noise, 1e-6 * intensity_unit),
                           exclude_border=border)
    # Peaks must also be clearly above background in the raw image (rejects alignment-padding edges, fixed pattern)
    bg = np.median(mean_mip)
    raw_noise = 1.4826 * np.median(np.abs(mean_mip - bg))
    peaks = peaks[mean_mip[peaks[:, 0], peaks[:, 1]] > bg + k_raw * max(raw_noise, intensity_unit)]
    if len(peaks) < min_peaks and len(grid.tiles) == 1:
        # A crop filled by the animal has no background-dominated intensity distribution. Estimate
        # pixel noise from high-frequency residuals and ask for resolved neuron-scale peaks above it.
        residual = mean_mip - ndimage.gaussian_filter(mean_mip.astype(np.float32), 1)
        pixel_noise = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        peaks = peak_local_max(d, min_distance=4, threshold_abs=k_noise * max(pixel_noise, intensity_unit),
                               exclude_border=min(border, min(mean_mip.shape) // 8))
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


def window_centers(starts, window: int, n_t: Optional[int]) -> np.ndarray:
    """Midpoints of the included volumes. A run can end partway through its last window."""
    starts = np.asarray(starts)
    ends = starts + window
    if n_t is not None:
        ends = np.minimum(ends, n_t)
    return (starts + ends - 1) / 2


def frame_neighbourhood(t, n_t, size=5):
    """Keep a full neighbourhood at either end of the run if enough frames exist."""
    lo, hi = max(0, t - size // 2), min(n_t, t + size // 2 + 1)
    if hi - lo < size:
        lo, hi = (0, min(n_t, size)) if lo == 0 else (max(0, n_t - size), n_t)
    return range(lo, hi)


def refine_per_volume(mips: np.ndarray, grid: TileGrid, active: np.ndarray, window_shifts: np.ndarray,
                      window_starts: np.ndarray, window: int = 5, max_residual: float = 12.0, upsample: int = 2):
    """
    Per-volume shifts: start from the window shifts interpolated in time, then estimate a residual on the single
    volume against that window's mean (fast motion / twitches). Quality is the NCC against the window mean, so a
    twitch shows up as low quality or a large residual. A one-frame window is checked against registered neighbours.

    Returns shifts (n_t, n_tiles, 2), quality (n_t, n_tiles), residual (n_t, n_tiles, 2).
    """
    tiles = grid.tiles
    n_t = mips.shape[0]
    centers_t = window_centers(window_starts, window, n_t)
    shifts = np.full((n_t, len(tiles), 2), np.nan, dtype=np.float32)
    quality = np.full((n_t, len(tiles)), np.nan, dtype=np.float32)
    resid = np.full((n_t, len(tiles), 2), np.nan, dtype=np.float32)
    act = np.flatnonzero(active)
    if not len(act):
        return shifts, quality, resid
    interp = np.stack([np.stack([np.interp(np.arange(n_t), centers_t, window_shifts[:, j, c]) for c in range(2)], -1)
                       for j in act], 1)
    singletons = []
    for k, a in enumerate(window_starts):
        if min(window, n_t - a) == 1 and n_t > 1:
            shifts[a, act] = interp[a]
            singletons.append(a)
            continue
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

    @lru_cache(maxsize=5)
    def filtered(t):
        return dog2d(mips[t])

    # A singleton already has a measured displacement. Check it against other registered
    # frames once their shifts are known, using the residual only to flag twitches.
    for t in singletons:
        neighbours = [s for s in frame_neighbourhood(t, n_t) if s != t]
        for j in act:
            patches, masks = zip(*[_extract2d(filtered(s), tiles[j], shifts[s, j]) for s in neighbours])
            count = np.sum(masks, axis=0)
            ref = np.sum(patches, axis=0) / np.maximum(count, 1)
            ext, valid = _extract2d(filtered(t), tiles[j], shifts[t, j])
            r = _residual_shift(ref, ext, upsample)
            resid[t, j] = r if np.max(np.abs(r)) <= max_residual else 0
            quality[t, j] = _ncc(ref, ext, valid & (count > 0))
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
    # Keep exact plane shifts on the grid, so roundoff cannot exclude either boundary plane.
    integers = np.rint(cand)
    cand = np.where(np.isclose(cand, integers, rtol=0, atol=1e-12), integers, cand)
    corr = np.full(profiles.shape[:-1] + (len(cand),), np.nan)
    tmpl = np.broadcast_to(np.asarray(template, dtype=np.float64), profiles.shape)
    for k, s in enumerate(cand):
        src = zs + s
        g = (src >= 0) & (src <= nz - 1)
        # Two nonconstant pairs always give an absolute Pearson correlation of one.
        if g.sum() < max(3, min_overlap * nz):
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
    return cand, np.clip(corr, -1, 1)


def _first_best_score(scores, axis):
    """First maximum within floating-point roundoff, with candidates ordered by displacement."""
    best = np.max(scores, axis=axis, keepdims=True)
    tolerance = 8 * np.finfo(np.float64).eps * np.maximum(1., np.abs(best))
    return np.argmax(scores >= best - tolerance, axis=axis)


def profile_z_shift(template: np.ndarray, profiles: np.ndarray, max_shift: float = 4.0, step: float = 0.1,
                    min_overlap: float = 0.6) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sub-plane shift s of each profile such that profile(z + s) ~ template(z), by maximizing the correlation over a grid
    of candidate shifts (profile_z_correlations), independently for each profile.

    template: (..., nz) broadcastable against profiles (..., nz). Returns (shift, correlation), both profiles.shape[:-1].
    """
    cand, corr = profile_z_correlations(template, profiles, max_shift=max_shift, step=step, min_overlap=min_overlap)
    order = np.argsort(np.abs(cand), kind='stable')  # prefer the smallest displacement on ties
    scores = np.where(np.isnan(corr), -np.inf, corr)
    k = order[_first_best_score(scores[..., order], axis=-1)]
    best_c = np.take_along_axis(corr, k[..., None], -1)[..., 0]
    return np.where(np.isnan(best_c), np.nan, cand[k]), best_c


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
    # Put small displacements first so argmax prefers them when paths tie.
    order = np.argsort(np.abs(cand), kind='stable')
    cand, corr = cand[order], corr[:, order]
    score = np.where(np.isnan(corr), -np.inf, corr)
    score[np.all(np.isnan(corr), axis=1)] = 0.0
    trans = jump_penalty * np.abs(cand[:, None] - cand[None, :])        # (from, to)
    acc = score[0].copy()
    back = np.zeros((n_w, n_c), dtype=np.int32)
    for k in range(1, n_w):
        tot = acc[:, None] - trans
        back[k] = _first_best_score(tot, axis=0)
        acc = tot[back[k], np.arange(n_c)] + score[k]
    path = np.zeros(n_w, dtype=np.int32)
    path[-1] = _first_best_score(acc, axis=0)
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
                        window: int, n_t: int, centers: np.ndarray, active: np.ndarray, return_support: bool = False,
                        min_quality: Optional[float] = None, max_shift: float = 4.0):
    """Per-volume z shift of every tile (n_t, n_tiles): interpolated in time between window centres, and filled for
    inactive tiles from their active neighbours.
    min_quality (the z-support gate; reference_segmentation_params z_support_min_quality): None (default, the
    behaviour before 2026-12-07): every window with a z shift is used. A number (e.g. 0.8): only windows whose z match
    quality is at least this and whose shift is inside the search range (|dz| < max_shift) are interpolated.
    With return_support, also return a boolean array (n_t, n_tiles): whether the nearest measured window of each
    active tile passes that test (all True with min_quality None)."""
    wc = window_centers(window_starts, window, n_t)
    tt = np.arange(n_t)
    if min_quality is None:
        passes = np.isfinite(z_window_shifts)
    else:
        passes = (np.isfinite(z_window_shifts) & (z_window_quality >= min_quality)
                  & (np.abs(z_window_shifts) < max_shift - 1e-4))
    out = np.full((n_t, len(centers)), np.nan, dtype=np.float32)
    for j in np.flatnonzero(active):
        v = z_window_shifts[:, j]
        g = passes[:, j]
        if g.any():
            out[:, j] = np.interp(tt, wc[g], v[g])
    for t in range(n_t):
        missing = ~np.isfinite(out[t])
        if missing.any() and not missing.all():
            out[t, missing] = interpolate_shift_at(centers[missing], centers, out[t, :, None],
                                                    np.ones(len(centers)))[0][:, 0]
    shifts = np.nan_to_num(out)
    if return_support:
        if min_quality is None:
            return shifts, np.ones((n_t, len(centers)), dtype=bool)
        nearest = np.abs(tt[:, None] - wc).argmin(axis=1)
        return shifts, passes[nearest] & active
    return shifts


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


def build_registered_reference(video_fname: ZarrVideoSource, start: int, end: int, grid: TileGrid, shifts: np.ndarray,
                               use: np.ndarray, n_workers: int = 12, chunk: int = 50, window: int = 10):
    """
    Motion-corrected mean and max-of-window-means images in the reference frame (tile motion model): every tile of
    every volume read at its shifted place, Hann-blended. shifts: (n_t, n_tiles, 3) with NaN for unusable tiles;
    use: (n_t, n_tiles) bool. Returns mean (NaN where no tile contributed), max of window means, weight sum.
    """
    assert chunk % window == 0
    tiles = grid.tiles
    shifts = np.nan_to_num(shifts)
    args = [(video_fname, a, min(a + chunk, end), tiles, shifts[a - start:min(a + chunk, end) - start],
             use[a - start:min(a + chunk, end) - start], window) for a in range(start, end, chunk)]
    acc, wacc, wmax = None, None, None
    with process_pool(n_workers) as ex:
        for a, w, m in ex.map(_reference_chunk, args):
            if acc is None:
                acc, wacc, wmax = a, w, m
            else:
                acc += a
                wacc += w
                np.maximum(wmax, m, out=wmax)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(wacc > 0, acc / np.maximum(wacc, 1e-6), np.nan)
    return mean, wmax, wacc


def _mask_boxes(centroids_yx, shape_yx, patch, offsets=None):
    """Patch boxes around each mask (moved by the integer offsets, if given), kept inside the image; returns the
    boxes and the offsets actually applied after keeping them inside."""
    ny, nx = shape_yx
    height, width = min(patch, ny), min(patch, nx)
    boxes, applied = [], []
    for m, (cy, cx) in enumerate(centroids_yx):
        oy, ox = (0, 0) if offsets is None else (int(round(offsets[m][0])), int(round(offsets[m][1])))
        y00 = int(np.clip(round(cy) - height // 2, 0, ny - height))
        x00 = int(np.clip(round(cx) - width // 2, 0, nx - width))
        y0 = int(np.clip(y00 + oy, 0, ny - height))
        x0 = int(np.clip(x00 + ox, 0, nx - width))
        boxes.append((y0, y0 + height, x0, x0 + width))
        applied.append((y0 - y00, x0 - x00))
    return boxes, np.array(applied, dtype=np.float64).reshape(-1, 2)


def _match(img_d, template, box, guess, R):
    """Best match of template within +-R px of box moved by guess (integer); returns (offset from guess, NCC)."""
    import cv2
    if np.ptp(template) == 0:  # OpenCV reports a perfect match everywhere for a flat template
        return None, np.nan
    y0, y1, x0, x1 = box
    region, _ = _extract2d(img_d, (y0 - R, y1 + R, x0 - R, x1 + R), guess)
    res = cv2.matchTemplate(region.astype(np.float32), template.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    if not np.isfinite(res).any():
        return None, np.nan
    iy, ix = np.unravel_index(np.nanargmax(np.where(np.isfinite(res), res, -np.inf)), res.shape)
    return np.array([iy - R, ix - R], dtype=np.float64), float(res[iy, ix])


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
                           active: np.ndarray, patch: int = 64, search_radius: int = 4, min_match: float = 0.3):
    """
    Local refinement per mask (tile motion model), sequential in time: predict the mask's shift in each window as its
    previous shift plus the local tile motion since the previous window, then search only within +-search_radius px
    of that prediction for the best normalized match between a patch around the mask (DoG of the window-mean MIP) and
    the same patch of the motion-corrected reference MIP. The small search radius prevents hopping to a neighbouring
    neuron in periodic structures (e.g. the ventral cord); the fixed template prevents drift from accumulating.

    Returns shifts (n_windows, n_masks, 2) and quality (n_windows, n_masks) (NCC of the patch after the shift).
    """
    n_w, n_m = len(window_starts), len(centroids_yx)
    shifts = np.full((n_w, n_m, 2), np.nan, dtype=np.float32)
    quality = np.full((n_w, n_m), np.nan, dtype=np.float32)
    R = search_radius
    tile_q = np.where(active[None], 1.0, np.nan) * np.ones(tile_window_shifts.shape[:2])
    ref_d = dog2d(ref_mip)
    boxes, _ = _mask_boxes(centroids_yx, ref_mip.shape, patch)
    templates = [ref_d[y0:y1, x0:x1] for y0, y1, x0, x1 in boxes]
    prev, prev_tiles = None, None
    for k, a in enumerate(window_starts):
        d = dog2d(mips[a:a + window].astype(np.float32).mean(0))
        s_tiles = np.where(active[:, None], tile_window_shifts[k], np.nan)
        pred_tiles, _ = interpolate_shift_at(centroids_yx, centers, s_tiles, tile_q[k])
        if prev is None:
            pred = pred_tiles
        else:
            # Continuity: previous position of this mask plus the local motion of the tiles since then
            pred = np.where(np.isnan(prev), pred_tiles, prev + (pred_tiles - prev_tiles))
        for m in range(n_m):
            p = pred[m]
            if np.isnan(p[0]):
                continue
            p_box = np.round(p)
            off, q = _match(d, templates[m], boxes[m], p_box, R)
            if off is None:
                shifts[k, m] = p_box
                continue
            # Weak matches (quiet neighbourhood) only follow the tiles
            shifts[k, m] = p_box + off if q >= min_match else p_box
            quality[k, m] = q
        prev, prev_tiles = shifts[k].astype(np.float64), pred_tiles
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
    if not len(c):
        return np.ones_like(out)
    nearest = np.argmin(np.linalg.norm(centroids_yx[:, None] - c[None], axis=2), axis=1)
    q = vol_quality[:, active][:, nearest]
    r = np.linalg.norm(vol_residual[:, active][:, nearest], axis=2)
    out |= ~np.isfinite(q) | ~np.isfinite(r) | (q < min_quality) | (r > max_residual)
    return out


def mask_depth_quality(video_fname, start, reference, centroids, shifts, shifts_z, ok, half_patch: int = 7):
    """Local intensity correlation in the plane of each mask at its actual propagated position (the depth gate;
    reference_segmentation_params mask_depth_min_corr).

    The full z maximum projection can be dominated by a different, brighter neuron. Sample the neighbourhood of the
    mask centroid in its own plane in the reference and the moved volume (a (2 * half_patch + 1)^2 px patch), and
    return the Pearson correlation (n_t, n_masks) where ok, NaN elsewhere and where a patch is flat.
    Near the xy border the patch is moved inwards (the same amount in the reference and the volume), so that it lies
    inside both images whenever the image is large enough; the z coordinate is clamped to the volume. Without this a
    mask within ~1 px of the border, or in the top / bottom plane with a z shift outwards, lacked a full patch and
    always failed (2026-12-07).
    """
    quality = np.full(ok.shape, np.nan, np.float32)
    if not ok.any():
        return quality
    nz, ny, nx = reference.shape
    image = zarr_reader_folder_or_zipstore(video_fname)
    hy, hx = min(half_patch, (ny - 1) // 2), min(half_patch, (nx - 1) // 2)
    yy, xx = np.mgrid[-hy:hy + 1, -hx:hx + 1]
    offsets_yx = np.stack([yy.ravel(), xx.ravel()]).astype(np.float32)          # (2, n_px)
    centroids = np.asarray(centroids, np.float64).reshape(-1, 3)
    lim = np.array([[hy, ny - 1 - hy], [hx, nx - 1 - hx]], dtype=np.float64)    # allowed patch centres per axis

    def patch_centres(c_yx, d_yx):
        # centre p of the reference patch: inside [h, n - 1 - h] and so that p + d is, too; if no such p exists
        # (a displacement larger than the image allows), only the reference patch is kept inside
        a, b = lim[:, :1], lim[:, 1:]
        lo, hi = np.maximum(a, a - d_yx), np.minimum(b, b - d_yx)
        return np.where(lo <= hi, np.clip(c_yx, lo, hi), np.clip(c_yx, a, b))

    n_px = offsets_yx.shape[1]
    for i in np.flatnonzero(ok.any(1)):
        masks = np.flatnonzero(ok[i])
        vol, image = _read_volume(video_fname, image, start + i)
        d_yx = np.asarray(shifts[i, masks], np.float64).T                      # (2, n)
        p_yx = patch_centres(centroids[masks, 1:].T, d_yx)
        ref_pts = np.empty((3, len(masks), n_px), np.float32)
        ref_pts[0] = centroids[masks, 0][:, None]
        ref_pts[1:] = p_yx[:, :, None] + offsets_yx[:, None, :]
        vol_pts = ref_pts.copy()
        vol_pts[0] = np.clip(ref_pts[0] + np.asarray(shifts_z[i, masks], np.float32)[:, None], 0, nz - 1)
        vol_pts[1:] += d_yx[:, :, None].astype(np.float32)
        template = ndimage.map_coordinates(reference, ref_pts, order=1, mode='constant', cval=np.nan,
                                           output=np.float32)
        sampled = ndimage.map_coordinates(vol, vol_pts, order=1, mode='constant', cval=np.nan, output=np.float32)
        valid = np.isfinite(template) & np.isfinite(sampled)
        count = valid.sum(1)
        a = np.where(valid, template, 0)
        b = np.where(valid, sampled, 0)
        a = np.where(valid, a - (a.sum(1) / np.maximum(count, 1))[:, None], 0)
        b = np.where(valid, b - (b.sum(1) / np.maximum(count, 1))[:, None], 0)
        den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
        usable = (count >= min(100, n_px)) & (den > 0)
        quality[i, masks[usable]] = (a[usable] * b[usable]).sum(1) / den[usable]
    return quality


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
            dz = 0 if shifts_z_t is None or np.isnan(shifts_z_t[m]) else int(round(shifts_z_t[m]))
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
    z = zarr.open(out_fname, mode='r+') if out_fname is not None else None
    dropped = np.zeros((t1 - t0, len(labels)), dtype=bool)
    n_vox = np.zeros((t1 - t0, len(labels)), dtype=np.int64)
    for i, t in enumerate(range(t0, t1)):
        vol, dropped[i], n_vox[i] = place_masks_without_overlap(
            coords_list, labels, shifts[i], ok[i], shape, None if shifts_z is None else shifts_z[i],
            max_overlap_fraction=max_overlap_fraction, min_kept_fraction=min_kept_fraction)
        if z is not None:
            z[t] = vol
    return t0, dropped, n_vox


def propagate_masks_to_zarr(masks_ref: np.ndarray, shifts: np.ndarray, ok: np.ndarray, out_fname: str,
                            start: int, n_total: int, n_workers: int = 12, chunk: int = 25,
                            shifts_z: Optional[np.ndarray] = None, max_overlap_fraction: float = 0.5,
                            min_kept_fraction: float = 0.5):
    """
    Write a label video (n_total, z, y, x) where volume t contains every reference mask moved rigidly by
    shifts[t - start, m] (y, x) and, if given, shifts_z[t - start, m] planes (rounded); masks with ok == False are
    left out. Overlaps between moved masks are checked (place_masks_without_overlap): shared voxels belong to no
    mask, masks that lose more than max_overlap_fraction of their voxels are left out of that volume, and so are
    masks that keep fewer than min_kept_fraction of their voxels (e.g. moved mostly out of the volume).
    Volumes outside [start, end) stay empty. Labels are the reference labels, identical in all volumes.

    Returns (overlap_dropped, n_voxels), both (n_t, n_masks): masks left out by these checks (use them to update
    ok, e.g. for the tracks), and the number of voxels of each mask in each volume. out_fname None: only these (no
    label video is written).
    """
    import zarr
    from skimage.measure import regionprops
    props = regionprops(masks_ref)
    labels = [p.label for p in props]
    coords_list = [p.coords for p in props]
    if out_fname is not None:
        zarr.open(out_fname, mode='w', shape=(n_total,) + masks_ref.shape, chunks=(1,) + masks_ref.shape,
                  dtype=np.uint16)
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


def reference_labels_path(path: Path) -> Path:
    """Prefer the compressed label volume, falling back to an existing legacy NumPy array."""
    archive = path.with_suffix('.npz')
    legacy = path.with_suffix('.npy')
    return legacy if not archive.is_file() and legacy.is_file() else archive


def load_reference_labels(path: Path) -> np.ndarray:
    path = reference_labels_path(path)
    if path.suffix == '.npy':
        return np.load(path, mmap_mode='r')
    with np.load(path) as archive:
        return archive['labels']


def save_reference_labels(path: Path, labels: np.ndarray) -> None:
    path = path.with_suffix('.npz')
    partial = path.with_suffix('.npz.partial')
    try:
        with partial.open('wb') as stream:
            np.savez_compressed(stream, labels=labels)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def reference_stardist_kwargs(nz: int, model=None) -> dict:
    """Relax the axial border only if it would exclude every in-volume score."""
    axes = 'ZYX'
    if hasattr(model, '_axes_div_by'):
        axes = model.config.axes.replace('C', '')
        grid_z = model.config.grid[axes.index('Z')]
        div_z, = model._axes_div_by('Z')
        # StarDist pads at the far end, applies the border on the score grid, then crops points.
        padded_scores = (nz + (-nz % div_z)) // grid_z
        if padded_scores > 4 and 2 * grid_z < nz:
            return {}
    elif nz >= 3:  # predictors without model geometry retain the input-depth rule
        return {}
    border = tuple((0, 0) if axis == 'Z' else (2, 2) for axis in axes)
    return {'predict_kwargs': {'b': border}}


def run_reference_segmentation(video_fname: ZarrVideoSource, start: int, end: int, out_dir, n_total: Optional[int] = None,
                               stardist_model_name: str = 'students_and_lukas_3d_zarr', max_objects: int = 220,
                               window: int = 5, tile_size: int = 128, tile_stride: int = 64,
                               min_tile_quality: float = 0.7, min_mask_quality: float = 0.5, n_workers: int = 12,
                               masks_out_fname=None, tracks_out_fname: Optional[str] = None,
                               track_z: bool = True, z_block: int = 16, z_jump_penalty: float = 0.15,
                               max_overlap_fraction: float = 0.5, min_kept_fraction: float = 0.5,
                               motion_model: str = 'tiles', flow_slabs: int = 6, flow_mask_patch: int = 32,
                               flow_mask_search: int = 0, anchor: str = 'start', contact_gap: bool = False,
                               flow_chain: str = 'time', flow_refine: bool = False,
                               flow_adaptive_step: Optional[float] = None, flow_z_interp: str = 'linear',
                               flow_slab_mode: str = 'chain', flow_z_edge: str = 'clamp',
                               z_support_min_quality: Optional[float] = None,
                               mask_depth_min_corr: Optional[float] = None, intensity_unit: float = 1.0, logger=None):
    """
    Full segmentation-only pipeline (no tracking): motion map -> motion-corrected reference -> StarDist once ->
    per-mask refinement -> propagated label video (labels identical in all volumes, so it doubles as a tracking)
    and the matching final-tracks table. Intermediate results are saved in out_dir; the label video and tracks go to
    masks_out_fname / tracks_out_fname (default: propagated_masks.zarr / tracks_propagated.h5 in out_dir;
    masks_out_fname False: no label video, e.g. for the runs in segments, which are propagated again).

    track_z: also follow local z motion per tile (track_tiles_z) and move the masks in z; otherwise masks keep the
    reference planes. z_jump_penalty: cost of a z change per plane (see continuous_shift_path).
    max_overlap_fraction, min_kept_fraction: overlap / edge check of the moved masks (see place_masks_without_overlap).
    motion_model: 'tiles' (rigid xy tiles, track_tiles) or 'flow' (dense optical flow chained over the window means;
    utils_reference_segmentation_flow). With 'flow', the tile grid is still used for the per-volume quality (twitch
    flags, which volumes / regions go into the reference) and the z model, both from the flow of the full MIPs; the xy
    motion of the masks and of the reference is the flow of flow_slabs overlapping slabs of planes (each slab's max
    projection has its own chained flow, interpolated between slab centres per plane: parts of the worm at different
    depths move differently, which one MIP flow cannot represent), or the MIP flow if flow_slabs < 2. The reference is
    built by warping every volume with its fields, and the mask shifts are the field averaged over each mask's voxels,
    with quality = NCC of a flow_mask_patch px patch around the mask between the warped window-mean MIP and the
    reference MIP (gate: min_mask_quality), optionally refined by a search of +-flow_mask_search px (0: no search).
    One- and two-plane acquisitions use XY motion alone (track_z is switched off).
    Two optional gates (both off by default, as before 2026-12-07; whether they help is to be tested on noisy
    recordings, e.g. dual_E40_L27 worm5, where up to 18% of the tile-windows would fail the z-support gate):
    z_support_min_quality (e.g. 0.8; track_z only): z shifts are interpolated only from windows whose z match quality
    is at least this and whose shift is inside the search range (z_shifts_per_volume), and tile-volumes whose nearest
    window fails are left out of the reference and their masks out of those volumes (motion.npz z_support).
    mask_depth_min_corr (e.g. 0.5; more than one plane): a mask is also left out of a volume where the patch around its
    centroid, in its own plane, correlates less than this with the moved volume (mask_depth_quality; the window-mean
    MIP patch can be dominated by a brighter neuron at another depth); saved as mask_shifts.npz depth_quality, the
    tracks' likelihood stays the flow / tile quality.
    flow_z_edge ('flow' only): 'clamp' (default) or 'drop': z samples outside the volume (see warp_volume).
    Epoch templates are not supported with 'flow'.
    anchor ('flow' only): 'start' (default) or 'middle': the window whose frame is the reference frame; the flows are
    chained forward and backward from it and the z template is taken there, so with 'middle' no volume is more than
    half the run away from the reference (half the accumulated drift at the ends).
    contact_gap: propagate the masks with a 1-px gap between touching masks (remove_contact_voxels; saved as
    masks_ref_propagated.npz), so that rounding differences between neighbours do not change their voxels.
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
    from skimage.measure import regionprops
    if motion_model not in ('tiles', 'flow'):
        raise ValueError(f"motion_model must be 'tiles' or 'flow', not {motion_model}")
    from wbfm.utils.segmentation.util import utils_reference_segmentation_flow as F
    if flow_z_edge not in F.FLOW_Z_EDGES:
        raise ValueError(f"flow_z_edge must be one of {F.FLOW_Z_EDGES}, not {flow_z_edge!r}")
    if anchor not in ('start', 'middle'):
        raise ValueError(f"anchor must be 'start' or 'middle', not {anchor}")
    if anchor != 'start' and motion_model != 'flow':
        raise NotImplementedError("anchor='middle' is only implemented for motion_model='flow'")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_total = end if n_total is None else n_total
    n_t = end - start

    logger = logger or logging.getLogger(__name__)
    nz, ny, nx = zarr_reader_folder_or_zipstore(video_fname).shape[1:]
    if track_z and nz < 3:
        logging.info("With fewer than three planes, axial profile motion cannot be measured; using XY motion only")
        track_z = False
    timer = StageTimer(logger)
    timer.start("MIP and active tiles")
    if track_z:
        # A tile needs at least four blocks for its axial profile. On small crops the usual
        # block size can leave a single block that is also the entire plane's background.
        tile_extent = min(tile_size, ny, nx)
        if tile_extent < 2 * z_block:
            z_block = max(1, tile_extent // 4)
        mips, blocks = compute_mips(video_fname, start, end, n_workers=n_workers, block=z_block)
    else:
        mips, blocks = compute_mips(video_fname, start, end, n_workers=n_workers), None
    grid = TileGrid((nz,) + mips.shape[1:], size=tile_size, stride=tile_stride)
    registered = None
    active = active_tiles_2d(mips[:20].astype(np.float32).mean(0), grid, intensity_unit=intensity_unit)
    if anchor == 'middle' and not active.all():
        # A dim opening can hide tiles that are bright in the flow's reference frame.
        width = 1 if flow_adaptive_step else window
        starts = range(0, n_t, width)
        first = starts[F.anchor_window(len(starts), anchor)]
        registered = F.register_flow_mips(mips)
        anchor_mip = registered[1][first:first + width].mean(0, dtype=np.float32)
        active |= active_tiles_2d(anchor_mip, grid, intensity_unit=intensity_unit)
    logging.info(f"{len(grid.tiles)} tiles, {active.sum()} active")
    # Global jumps (stage / sample moves) are removed per volume before the window-based tracking; ws and the mask
    # window shifts below are in that jump-corrected frame, the per-volume shifts include the offsets again
    timer.start("motion estimation")
    z_window = window
    if motion_model == 'flow':
        flow_threads = min(8, n_workers)
        ws, wq, starts, vs, vq, vr, offsets, mips_c, wflows, nodes = F.estimate_flow_motion(
            mips, grid, active, window=window, anchor=anchor, chain=flow_chain, refine=flow_refine,
            adaptive_step=flow_adaptive_step, n_threads=flow_threads, registered=registered)
        if nodes is not None:
            window = 1   # adaptive time resolution: per-volume fields from here on (the z model keeps z_window)
        slabs, sflows = None, None
        if flow_slabs and flow_slabs >= 2:
            slabs = F.slab_bounds(nz, int(flow_slabs))
            swm = F.slab_window_means(video_fname, start, end, window, slabs, offsets, n_workers=n_workers)
            if flow_slab_mode == 'residual':
                sflows = F.residual_slab_flows(swm, wflows, anchor=anchor, nodes=nodes, n_threads=flow_threads)
            elif flow_slab_mode == 'chain':
                sflows = F.chained_slab_flows(swm, anchor=anchor, chain=flow_chain, refine=flow_refine,
                                              nodes=nodes, n_threads=flow_threads)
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
        z_full, z_support = z_shifts_per_volume(zws, zwq, z_starts, z_window, n_t, grid.centers, active,
                                                return_support=True, min_quality=z_support_min_quality)
        logging.info(f"z motion per tile: median |dz| {np.nanmedian(np.abs(z_full)):.2f} planes, "
                     f"max {np.nanmax(np.abs(z_full)):.2f}")
    else:
        zws = zwq = np.full(ws.shape[:2], np.nan, dtype=np.float32)
        z_starts = starts
        zprof = ztmpl = np.zeros(0, dtype=np.float32)
        z_full = np.zeros(s_full.shape[:2], dtype=np.float32)
        z_support = np.ones(z_full.shape, dtype=bool)
    if track_z and active.any():
        nearest = np.argmin(np.linalg.norm(grid.centers[:, None] - grid.centers[active], axis=2), axis=1)
        z_support = z_support[:, active][:, nearest]
    np.savez(out_dir / 'motion.npz', window_shifts=ws, window_quality=wq, window_starts=starts, shifts=vs,
             quality=vq, residual=vr, active=active, tiles=np.array(grid.tiles), centers=grid.centers,
             start=start, end=end, z_window_shifts=zws, z_window_quality=zwq, z_shifts=z_full,
             z_window_starts=z_starts, z_window=z_window if track_z else window,
             z_window_profiles=zprof, z_template=ztmpl, z_jump_penalty=z_jump_penalty, global_offsets=offsets,
             motion_model=motion_model, motion_convention_version=1, anchor=anchor,
             flow_z_interp=flow_z_interp, flow_z_edge=flow_z_edge,
             z_support=z_support, min_tile_quality=min_tile_quality,
             z_support_min_quality=np.nan if z_support_min_quality is None else float(z_support_min_quality))
    if wflows is not None:
        # the window flows, every 4th pixel (for diagnostics; the full fields are recomputed if needed)
        np.savez_compressed(out_dir / 'flow.npz', window_flows=wflows[:, :, ::4, ::4].astype(np.float16), step=4,
                            window_starts=starts, window=window, slabs=np.array(slabs if slabs else []),
                            slab_flows=(sflows[..., ::4, ::4] if sflows is not None else np.zeros(0, np.float16)))

    timer.start("registered reference and diagnostics")
    use = (q_full >= min_tile_quality) & z_support
    s3 = np.concatenate([z_full[..., None], s_full], axis=2)
    chunk = 50
    if motion_model == 'flow':
        res = F.build_registered_reference_flow(video_fname, start, end, wflows if slabs is None else sflows, starts,
                                                window, offsets, grid, use, z_tile_shifts=z_full if track_z else None,
                                                n_workers=n_workers, chunk=chunk, slabs=slabs, z_interp=flow_z_interp,
                                                z_edge=flow_z_edge)
    else:
        res = build_registered_reference(video_fname, start, end, grid, s3, use, n_workers=n_workers, chunk=chunk)
    ref_mean = res[0]
    has_reference = np.isfinite(ref_mean).any()
    fill_value = float(np.nanmedian(ref_mean)) if has_reference else float(np.median(mips))
    ref_mean = np.nan_to_num(ref_mean, nan=fill_value)
    np.save(out_dir / 'ref_mean.npy', ref_mean.astype(np.float32))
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
    timer.start("StarDist detection")
    detections_before_cap = 0
    if has_reference:
        model = initialize_stardist_model(stardist_model_name, verbose=0)
        masks = segment_with_stardist_3d(ref_mean, model, **reference_stardist_kwargs(nz, model)).astype(np.uint16)
        detections_before_cap = np.count_nonzero(np.bincount(masks.ravel())[1:])
        masks = perform_post_processing_3d(masks, ref_mean, to_remove_dim_slices=True, max_number_of_objects=max_objects)
    else:
        logging.warning("No usable tiles contributed to this reference; recording an empty run")
        masks = np.zeros(ref_mean.shape, np.uint16)
    save_reference_labels(out_dir / 'masks_ref', masks)
    props = regionprops(masks)
    labels = np.array([p.label for p in props], dtype=int)
    cents_zyx = np.array([p.centroid for p in props], dtype=float).reshape(-1, 3)
    cents = cents_zyx[:, 1:]
    logging.info(f"{len(labels)} masks in the reference")

    timer.start("mask propagation")
    if motion_model == 'flow':
        feet = [np.unique(p.coords[:, 1:], axis=0) for p in props]
        mws, mwq = F.mask_shifts_from_flow(mips_c, starts, window, ref_mean.max(0), cents, feet, wflows,
                                           patch=flow_mask_patch, search_radius=flow_mask_search, slab_flows=sflows,
                                           slabs=slabs, mask_coords=[p.coords for p in props], nz=nz, n_threads=flow_threads)
        del wflows, sflows
    else:
        mws, mwq = mask_shifts_per_window(mips_c, starts, window, ref_mean.max(0), cents, ws, grid.centers, active)
    wc = window_centers(starts, window, n_t)
    tt = np.arange(n_t)
    shifts = np.empty((n_t, len(labels), 2), dtype=float)
    for m in range(len(labels)):
        for c in range(2):
            shifts[:, m, c] = np.interp(tt, wc, mws[:, m, c]) + offsets[:, c]
    # quality of the window whose middle is nearest (searchsorted alone took the next window for the second half)
    nearest_w = np.abs(wc[None, :] - tt[:, None]).argmin(axis=1)
    quality = mwq[nearest_w].copy()
    ok = (quality >= min_mask_quality) & ~np.isnan(shifts[..., 0])
    twitch = twitch_flags(cents, grid.centers, active, vq, vr)
    logging.info(f"Twitch flags on {twitch.mean():.4f} of mask-volumes")
    ok &= ~twitch
    # ok already includes the twitch flags; they are also saved separately (why a mask is left out), together with
    # the per-volume quality that becomes the tracks' likelihood
    # z: from the tiles at the mask's xy position in the reference (the local z motion of that part of the worm)
    shifts_z = z_shifts_at(cents, z_full, grid.centers)
    if track_z and z_support_min_quality is not None and len(labels) and active.any():
        nearest_tile = np.argmin(np.linalg.norm(cents[:, None] - grid.centers[active], axis=2), axis=1)
        ok &= z_support[:, active][:, nearest_tile]
        logging.info(f"z-support gate (z match quality >= {z_support_min_quality}): {(~z_support[:, active]).mean():.4f} "
                     f"of the active tile-volumes unsupported")
    depth_quality = np.full(ok.shape, np.nan, np.float32)
    if mask_depth_min_corr is not None and nz > 1:
        # Tile registration and nearest-plane flow both apply an integer axial displacement.
        depth_z = np.rint(shifts_z) if motion_model == 'tiles' or flow_z_interp == 'nearest' else shifts_z
        depth_quality = mask_depth_quality(video_fname, start, ref_mean, cents_zyx, shifts, depth_z, ok)
        depth_ok = depth_quality >= float(mask_depth_min_corr)
        logging.info(f"Depth gate (patch correlation >= {mask_depth_min_corr}): {(ok & ~depth_ok).mean():.4f} of "
                     f"mask-volumes left out")
        ok &= depth_ok
    if masks_out_fname is None:
        masks_out_fname = str(out_dir / 'propagated_masks.zarr')
    masks_out_fname = None if masks_out_fname is False else str(masks_out_fname)
    masks_prop = masks
    if contact_gap:
        masks_prop = remove_contact_voxels(masks)
        save_reference_labels(out_dir / 'masks_ref_propagated', masks_prop)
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
             shifts=shifts, ok=ok, twitch=twitch, overlap=overlap, n_voxels=n_voxels, quality=quality,
             detections_before_cap=detections_before_cap,
             window=window, shifts_z=shifts_z, depth_quality=depth_quality)
    logging.info(f"Propagated {len(labels)} masks; present in {ok.mean():.3f} of mask-volumes")
    df_tracks = tracks_from_propagation(masks_prop, labels, shifts, ok, quality, start, n_total,
                                        shifts_z=shifts_z, n_voxels=n_voxels)
    tracks_out_fname = out_dir / 'tracks_propagated.h5' if tracks_out_fname is None else Path(tracks_out_fname)
    tracks_out_fname.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output_path(tracks_out_fname) as staged:
        df_tracks.to_hdf(staged, key='df_with_missing', mode='w', complevel=5, complib='zlib')
    timer.finish()
    obsolete = ['segments.npz']
    if not contact_gap:
        obsolete.extend(['masks_ref_propagated.npy', 'masks_ref_propagated.npz'])
    if motion_model != 'flow':
        obsolete.extend(['flow.npz', 'maxproj.npz'])
    for name in obsolete:
        (out_dir / name).unlink(missing_ok=True)
    return masks_out_fname


def tracks_from_propagation(masks_ref: np.ndarray, labels: np.ndarray, shifts: np.ndarray, ok: np.ndarray,
                            quality: np.ndarray, start: int, n_total: int, shifts_z: Optional[np.ndarray] = None,
                            n_voxels: Optional[np.ndarray] = None):
    """
    Final-tracks DataFrame (same layout as 3-tracking/postprocessing/combined_3d_tracks.h5) from propagated masks.

    Every reference mask is one neuron (neuron_001, ... in label order) whose identity is fixed by construction.
    Per volume: z, x, y (pipeline convention: x = image axis 1, y = image axis 2) = reference centroid + shift
    (z: + shifts_z, the same rounded plane shift as in the propagated label video, if given),
    likelihood = local match quality, raw_segmentation_id = the mask label in the propagated label video, and
    volume = mask size (n_voxels[t, m] if given: the voxels left after the overlap check, else the reference size). Volumes where the mask is left out (ok == False) or outside [start, start + n_t) are NaN.
    Use together with the propagated label video as raw segmentation; the traces step then matches by index.

    shifts: (n_t, n_masks, 2) as (axis1, axis2); ok, quality: (n_t, n_masks).
    """
    import pandas as pd
    from skimage.measure import regionprops
    props = {p.label: p for p in regionprops(masks_ref)}
    n_t = shifts.shape[0]
    index = np.arange(n_total)
    cols, data = [], []
    for m, lab in enumerate(labels):
        p = props[int(lab)]
        cz, c1, c2 = p.centroid
        valid = np.zeros(n_total, bool)
        valid[start:start + n_t] = ok[:, m]
        full = lambda v: np.concatenate([np.full(start, np.nan), v, np.full(n_total - start - n_t, np.nan)])
        dz = np.zeros(n_t) if shifts_z is None else np.round(np.nan_to_num(shifts_z[:, m], nan=0.))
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
    df = pd.DataFrame(np.column_stack(data) if data else None, index=index,
                      columns=pd.MultiIndex.from_tuples(cols, names=[None, 'coords']))
    return df


def identity_tracks_from_saved_outputs(refseg_dir, n_total: Optional[int] = None):
    """
    Rebuild the final-tracks table of `run_reference_segmentation` from its saved intermediate results in refseg_dir
    (masks_ref.npz, mask_shifts.npz, motion.npz), i.e. exactly what step 1 wrote as final tracks, independently of
    any later change to the project's final tracks (e.g. after manual correction).

    Older mask_shifts.npz files lack the per-volume quality; it is then recomputed from window_quality and the window
    starts in motion.npz, as run_reference_segmentation did when it wrote them (next window, searchsorted).
    n_total: number of volumes of the table (default: start + number of propagated volumes, as in the pipeline step)
    """
    import pandas as pd
    refseg_dir = Path(refseg_dir)
    check_reference_step1_marker(refseg_dir)
    if (refseg_dir / 'segments.npz').exists():   # segment-wise run: the stitched tracks are saved as such
        return pd.read_hdf(refseg_dir / 'tracks_stitched.h5')
    ms = np.load(refseg_dir / 'mask_shifts.npz')
    propagated = reference_labels_path(refseg_dir / 'masks_ref_propagated')
    masks_ref = load_reference_labels(propagated if propagated.is_file() else refseg_dir / 'masks_ref')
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


STEP1_INCOMPLETE = 'step1.incomplete'


def check_reference_step1_marker(refdir):
    if (refdir / STEP1_INCOMPLETE).exists():
        raise ValueError(f"Incomplete reference segmentation at {refdir}; rerun step 1 before using its outputs")


def reference_segmentation_dir(segment_cfg):
    """Reference results live under output_folder, or beside borrowed masks when using the default folder."""
    from wbfm.utils.external.utils_zarr import resolve_zarr_path
    from wbfm.utils.segmentation.util.utils_paths import project_owns_path
    folder = segment_cfg.config.get('output_folder') or '1-segmentation'
    out_dir = segment_cfg.resolve_relative_path(folder, prepend_subfolder=False)
    if Path(folder) == Path('1-segmentation') and segment_cfg.config.get('output_masks'):
        masks = resolve_zarr_path(segment_cfg.resolve_relative_path_from_config('output_masks')).resolve()
        if not project_owns_path(segment_cfg.project_dir, masks):
            out_dir = masks.parent
    return Path(out_dir) / 'reference_segmentation'


def restore_reference_tracks_using_config(project_cfg, outputs):
    """Build the automatic tracking products from a finished, possibly borrowed, segmentation."""
    from wbfm.utils.tracklets.utils_identity_tracklets import (
        DEFAULT_IDENTITY_TRACKS_FNAME, select_automatic_output_if_unset,
    )
    tracks = identity_tracks_from_saved_outputs(reference_segmentation_dir(project_cfg.get_segmentation_config()))
    tracking_cfg = project_cfg.get_tracking_config()
    if tracking_cfg.resolve_relative_path(DEFAULT_IDENTITY_TRACKS_FNAME) in outputs:
        tracking_cfg.save_data_in_local_project(tracks, DEFAULT_IDENTITY_TRACKS_FNAME)
        select_automatic_output_if_unset(tracking_cfg, 'final_3d_tracks_df', DEFAULT_IDENTITY_TRACKS_FNAME)
    write_reference_tracklets_using_config(project_cfg, df_tracks=tracks, outputs=outputs)


def write_reference_tracklets_using_config(project_cfg, df_tracks=None, check_final_tracks: bool = True,
                                          manifest_name='segments.npz', outputs=None, metadata_fname=None):
    """
    Tracklets and tracklet matches for a `reference_propagation` project, so that the tracklet machinery (trace
    explorer GUI with tracklets, manual correction, 3b+update_after_manual_annotation.py) works although steps 2 and 3
    are skipped. One tracklet per neuron and run of volumes where its mask is present; it is split wherever the mask
    is left out (mask_shifts.npz `ok` == False: twitches and poorly matched windows), and, for runs in segments, at
    every switch between runs (segment_split_volumes), so a human checks the links there. Every tracklet is matched to its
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
    if metadata_fname is None:
        metadata_fname = segment_cfg.resolve_relative_path_from_config('output_metadata')
    metadata = DetectedNeurons(metadata_fname)
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import segment_split_volumes
    split_before = segment_split_volumes(reference_segmentation_dir(segment_cfg), manifest_name)
    if split_before is not None:
        project_cfg.logger.info(f"Segment-wise reference segmentation: tracklets split at every segment boundary "
                                f"({len(next(iter(split_before.values()), []))} boundaries)")
    df_tracklets, global2tracklet = tracklets_from_identity_tracks(df_tracks, metadata, split_before=split_before)
    return save_tracklets_and_matches_using_config(project_cfg, df_tracklets, global2tracklet, outputs=outputs)


def _compare_with_final_tracks(project_cfg, df_tracks) -> Optional[bool]:
    import pandas as pd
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


# Runs of the pipeline step (segment_volumes); the traces step reads the same default
DEFAULT_SEGMENT_VOLUMES = 150

def has_reference_runs(segment_config):
    """The project configuration determines which step-1 products step 4 needs.

    Old single-reference configs can explicitly disable runs with zero. New step-1 runs require null instead.
    """
    if segment_config.get('segmentation_type') != 'reference_propagation':
        return False
    params = segment_config.get('reference_segmentation_params') or {}
    size = params.get('segment_volumes', DEFAULT_SEGMENT_VOLUMES)
    if size is None:
        return False
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError(f"segment_volumes must be null or a positive integer, got {size!r}")
    return size != 0


# Options of earlier versions that were removed: their only remaining behaviour (missing / null is fine too)
REMOVED_PARAMS = dict(epoch_volumes=None, segment_mask_shapes='shared', segment_shared_overlap='reference',
                      segment_link_gated=True, segment_blend_traces=True)


def check_removed_params(params: dict):
    """A ValueError if reference_segmentation_params asks for an option that was removed (rather than silently running
    something else)."""
    for key, kept in REMOVED_PARAMS.items():
        v = params.get(key, None)
        if v is not None and v != kept and not (kept is None and not v):
            raise ValueError(f"reference_segmentation_params {key}: {v!r} is no longer supported (only {kept!r})")
        if isinstance(kept, bool) and v is not None and not isinstance(v, bool):
            raise ValueError(f"{key} must be a YAML boolean (true or false), got {v!r}")


def _reference_preprocessed_filenames(project_cfg):
    """Preserve the spelling of absolute paths used in existing run signatures."""
    prep = project_cfg.get_preprocessing_class()
    paths = {}
    for color in ('red', 'green'):
        fname = prep.get_path_to_preprocessed_data(red_not_green=color == 'red')
        if fname and not Path(fname).is_absolute():
            fname = Path(project_cfg.project_dir) / fname
        paths[color] = str(fname) if fname else None
    if project_cfg.is_single_channel:
        for color, other in [('red', 'green'), ('green', 'red')]:
            if paths[color] is None or not Path(paths[color]).exists():
                paths[color] = paths[other]
    return paths


def reference_preprocessed_paths(project_cfg):
    """On-disk stores step 1 needs, including the other channel's alias on a single-channel project."""
    names = _reference_preprocessed_filenames(project_cfg)
    return {color: Path(name) if name else None for color, name in names.items()}


def _reference_channel(segment_cfg, project_cfg):
    segment = segment_cfg.config.get('segmentation_params', {})
    dataset = project_cfg.config.get('dataset_params', {})
    flags = [('sum_red_and_green_channels', segment), ('segment_and_track_on_green_channel', dataset),
             ('segment_on_green', segment), ('segment_on_green', dataset), ('single_channel', dataset)]
    for key, section in flags:
        if key in section and not isinstance(section[key], bool):
            raise ValueError(f"{key} must be a YAML boolean (true or false)")
    green = (dataset.get('segment_and_track_on_green_channel', False) or segment.get('segment_on_green', False)
             or dataset.get('segment_on_green', False))
    summed = segment.get('sum_red_and_green_channels', False)
    if summed and green:
        raise ValueError("Choose one reference channel mode: sum_red_and_green_channels conflicts with "
                         "segment_and_track_on_green_channel / segment_on_green. Turn one off.")
    if summed:
        return 'red + green'
    return 'green' if green else 'red'


def reference_video_inputs(segment_cfg, project_cfg):
    """Select the reference signal while retaining the individual paths for channel-specific consumers."""
    channel = _reference_channel(segment_cfg, project_cfg)
    paths = _reference_preprocessed_filenames(project_cfg)
    if channel == 'red + green':
        return channel, SummedZarrVideos(paths['red'], paths['green']), paths
    return channel, paths[channel], paths


def preflight_reference_segmentation(segment_cfg, project_cfg, debug=False):
    """Validate the step 1/4 contract before preparing any output. Read at most three reference volumes."""
    from difflib import get_close_matches
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import DEFAULT_SHARED_CENTRE, SHARED_CENTRE_MODES

    params = segment_cfg.config.get('reference_segmentation_params')
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ValueError("reference_segmentation_params must be a mapping")
    check_removed_params(params)
    params = dict(params)
    params.pop('epoch_step', None)  # epoch_volumes has already been checked to be inactive
    null_defaults = dict(motion_model='flow', max_number_of_objects=220, anchor='middle', flow_chain='tree',
                         flow_z_interp='linear', flow_slab_mode='residual', flow_z_edge='clamp',
                         segment_shared_centre=DEFAULT_SHARED_CENTRE, segment_carry_runs=0)
    for key, default in null_defaults.items():
        if key in params and params[key] is None:
            params[key] = default
    boolean = {'write_identity_tracks', 'track_z', 'contact_gap', 'flow_refine', 'segment_shared_cut_overlaps'}
    positive = {'segment_volumes', 'max_number_of_objects', 'window', 'tile_size', 'tile_stride', 'n_workers',
                'z_block', 'flow_mask_patch'}
    nonnegative = {'segment_overlap', 'flow_slabs', 'flow_mask_search', 'segment_carry_runs', 'segment_link_volumes'}
    enums = dict(motion_model=('flow', 'tiles'), anchor=('middle', 'start'), flow_chain=('tree', 'time'),
                 flow_z_interp=('nearest', 'linear'), flow_slab_mode=('chain', 'residual'),
                 flow_z_edge=('drop', 'clamp'), segment_shared_centre=SHARED_CENTRE_MODES)
    # Inclusive bounds, except that a non-null adaptive step must be positive.
    ranges = dict(min_tile_quality=(-1, 1), min_mask_quality=(-1, 1), z_jump_penalty=(0, np.inf),
                  max_overlap_fraction=(0, 1), min_kept_fraction=(0, 1), flow_adaptive_step=(0, np.inf),
                  z_support_min_quality=(-1, 1), mask_depth_min_corr=(-1, 1), segment_min_iou=(0, 1),
                  segment_shared_centre_tol=(0, np.inf), segment_carry_max_landmark_error=(0, np.inf),
                  segment_carry_rescue_prob=(0, 1), segment_blend_max_dist=(0, np.inf))
    nullable = {'segment_volumes', 'segment_link_volumes', 'flow_adaptive_step', 'z_support_min_quality',
                'mask_depth_min_corr', 'segment_carry_rescue_prob', 'segment_link_reid',
                'segment_link_reid_barlow_networks', 'segment_shared_max_dev', 'segment_shared_centre_tol',
                'segment_parallel_runs'}
    from wbfm.utils.segmentation.util.reference_run_scheduler import validate_parallel_runs
    validate_parallel_runs(params.get('segment_parallel_runs'))
    known = (boolean | positive | nonnegative | set(enums) | set(ranges) | nullable | set(REMOVED_PARAMS))
    unknown = [key for key in params if key not in known]
    if unknown:
        matches = {key: get_close_matches(str(key), sorted(known)) for key in unknown}
        raise ValueError(f"Unknown reference_segmentation_params keys {unknown}. Close matches: {matches}. "
                         f"Known keys: {', '.join(sorted(known))}")
    for key, value in params.items():
        if value is None and key in nullable:
            continue
        if key in boolean and not isinstance(value, bool):
            raise ValueError(f"{key} must be a YAML boolean (true or false), got {value!r}")
        if key in positive | nonnegative:
            lower = int(key in positive)
            if isinstance(value, bool) or not isinstance(value, int) or value < lower:
                raise ValueError(f"{key} must be an integer >= {lower}, got {value!r}")
        if key in enums and value not in enums[key]:
            raise ValueError(f"{key} must be one of {enums[key]}, got {value!r}")
        if key in ranges:
            low, high = ranges[key]
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value)
                    or not low <= value <= high or (key == 'flow_adaptive_step' and value == 0)):
                raise ValueError(f"Invalid {key}: {value!r} (range {low} to {high})")
        if key == 'segment_shared_max_dev' and not (
                isinstance(value, (list, tuple)) and len(value) == 3 and
                all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in value)):
            raise ValueError(f"{key} must contain three nonnegative pixel distances (z, y, x)")
        if key in ('segment_link_reid', 'segment_link_reid_barlow_networks') and not (
                isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value)):
            raise ValueError(f"{key} must be a list of strings")
    if set(params.get('segment_link_reid') or []) - {'barlow', 'superglue'}:
        raise ValueError("segment_link_reid methods must be barlow or superglue")
    networks = params.get('segment_link_reid_barlow_networks')
    if 'barlow' in (params.get('segment_link_reid') or []) and networks is not None and not networks:
        raise ValueError("segment_link_reid_barlow_networks must contain at least one network when Barlow is enabled")
    if params.get('motion_model') == 'tiles' and (params.get('anchor', 'middle') != 'start'
                                                  or params.get('segment_carry_runs', 0)):
        raise ValueError("motion_model tiles requires anchor: start and segment_carry_runs: 0")

    channel, source, paths = reference_video_inputs(segment_cfg, project_cfg)
    single = project_cfg.is_single_channel and not isinstance(source, SummedZarrVideos)
    for color in ((channel,) if single else paths):
        if paths[color] is None or not Path(paths[color]).exists():
            raise FileNotFoundError(f"Missing preprocessed {color} channel ({paths[color]}); check "
                                    f"dat/preprocessing_config.yaml preprocessed_{color}_fname")
    video = zarr_reader_folder_or_zipstore(source)
    if len(video.shape) != 4 or min(video.shape) <= 0:
        raise ValueError(f"{channel} video must have nonempty (t, z, y, x) dimensions, got {video.shape}")
    patch = params.get('flow_mask_patch', 32)
    if params.get('motion_model') != 'tiles' and min(patch, video.shape[2]) * min(patch, video.shape[3]) < 2:
        raise ValueError("flow_mask_patch must cover at least two pixels in the input image for correlation")
    if not project_cfg.is_single_channel and not isinstance(source, SummedZarrVideos):
        other = zarr_reader_folder_or_zipstore(paths['red' if channel == 'green' else 'green'])
        if other.shape != video.shape:
            raise ValueError(f"Preprocessed red and green channel shapes differ: {video.shape} vs {other.shape}. "
                             "Check channel files.")
    # Check both config locations: older preprocessing accessors can mask a deprecated nonzero start.
    dataset = project_cfg.config['dataset_params']
    if project_cfg.start_volume != 0 or any(section.get('start_volume') not in (0, None)
                                            for section in (dataset, project_cfg.config.get('deprecated_dataset_params', {}))):
        raise ValueError("Set start_volume to 0 in project_config.yaml (dataset_params / deprecated_dataset_params). "
                         "Crop the preprocessed videos first if a different start is needed.")
    count = project_cfg.num_frames
    if count is None:
        count = video.shape[0]
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= video.shape[0]:
        raise ValueError(f"Set num_frames in project_config.yaml (dataset_params / deprecated_dataset_params) "
                         f"to null or an integer from 1 to {video.shape[0]}; got {count!r}")

    if debug and count > 50:
        raise ValueError("DEBUG would shorten step 1 to 50 volumes while step 4 uses the configured range. "
                         "Disable DEBUG or set dataset_params.num_frames to 50 or fewer in project_config.yaml.")

    scales = []
    for t in np.unique(np.linspace(0, count - 1, min(count, 3), dtype=int)):
        volume = np.asarray(video[t])
        if not np.isfinite(volume).all():
            raise ValueError(f"Nonfinite intensity in {channel} volume {t}; repair the preprocessed video")
        blank = np.all(volume == volume[:, :1, :1], axis=(1, 2))
        if blank.all():
            project_cfg.logger.warning(f"Blank sampled {channel} volume {t}; inspect the preprocessed video")
        elif blank[1:-1].any():
            project_cfg.logger.warning(f"Blank interior z plane(s) {np.flatnonzero(blank[1:-1]) + 1} "
                                       f"in sampled {channel} volume {t}")
        mip = volume.max(axis=0)
        background, bright = np.percentile(mip, [50, 99.9])
        if bright <= background or (video.dtype.kind in 'iu' and bright - background < 10):
            project_cfg.logger.warning(f"Near-empty {channel} reference signal in sampled volume {t}; "
                                       "inspect the channel and neuron contrast")
        scales.append(bright - background if bright > background else float(mip.max()) - background)
    # Floating point data have arbitrary units. Use a robust bright-to-background range from the sampled MIPs.
    # Integer input retains its historical one-count noise floor and its original run cache signature.
    unit = max(float(np.median(scales)) / 255, np.finfo(np.float32).tiny) if video.dtype.kind == 'f' else None
    return params, source, count, unit


def _optional_float(value) -> Optional[float]:
    return None if value is None else float(value)


def _reference_run_kwargs(params, stardist_model_name, intensity_unit):
    run_kw = dict(stardist_model_name=stardist_model_name, max_objects=params.get('max_number_of_objects', 220),
                  window=params.get('window', 5), tile_size=params.get('tile_size', 128),
                  tile_stride=params.get('tile_stride', 64),
                  min_tile_quality=params.get('min_tile_quality', 0.7),
                  min_mask_quality=params.get('min_mask_quality', 0.5),
                  n_workers=params.get('n_workers', 12),
                  track_z=params.get('track_z', True), z_block=params.get('z_block', 16),
                  z_jump_penalty=params.get('z_jump_penalty', 0.15),
                  max_overlap_fraction=params.get('max_overlap_fraction', 0.5),
                  min_kept_fraction=params.get('min_kept_fraction', 0.5),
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
                  flow_z_edge=params.get('flow_z_edge', 'clamp') or 'clamp',
                  z_support_min_quality=_optional_float(params.get('z_support_min_quality', None)),
                  mask_depth_min_corr=_optional_float(params.get('mask_depth_min_corr', None)))
    if intensity_unit is not None:
        run_kw['intensity_unit'] = intensity_unit
    return run_kw


def check_reference_run_cache(segment_cfg, project_cfg):
    """Preflight a scheduled segmentation before Snakemake removes the previous outputs."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import plan_reference_runs
    params, video, count, unit = preflight_reference_segmentation(segment_cfg, project_cfg)
    size = params.get('segment_volumes', DEFAULT_SEGMENT_VOLUMES)
    if size:
        model = segment_cfg.config['segmentation_params']['stardist_model_name']
        plan_reference_runs(video, 0, count, reference_segmentation_dir(segment_cfg), size,
                            params.get('segment_overlap', size), params.get('segment_link_volumes', 30),
                            params.get('segment_carry_runs'), params.get('segment_link_reid'),
                            params.get('segment_carry_rescue_prob'), _reference_run_kwargs(params, model, unit))


@contextmanager
def _reference_mask_output(segment_cfg, mask_zip):
    """Keep the previous masks readable while restitching from the persistent run cache."""
    from wbfm.utils.external.utils_zarr import get_unzipped_zarr_path, zip_raw_data_zarr
    from wbfm.utils.projects.utils_snakemake_compatibility import raise_if_project_snakefile_is_outdated
    from wbfm.utils.segmentation.util.utils_pipeline import (
        _prepare_unzipped_mask_folder, _select_zipped_masks_and_remove_folder,
        update_output_masks_in_config, zip_mask_folder_and_update_config,
    )
    previous_dir = Path(get_unzipped_zarr_path(mask_zip))
    if not mask_zip.exists() and not previous_dir.is_dir():
        mask_dir = _prepare_unzipped_mask_folder(segment_cfg, str(mask_zip), None)
        yield mask_dir
        zip_mask_folder_and_update_config(segment_cfg, mask_dir)
        return

    raise_if_project_snakefile_is_outdated(segment_cfg.project_dir)
    with TemporaryDirectory(dir=mask_zip.parent, prefix='.reference-masks-') as staging:
        mask_dir = Path(staging) / previous_dir.name
        yield str(mask_dir)
        # zip_raw_data_zarr verifies the store keys and ZIP CRCs before returning.
        verified = zip_raw_data_zarr(mask_dir)
        # Both stores can exist after an interruption. Keep the persisted selection through the install.
        verified.replace(mask_zip)
        if previous_dir.is_dir():
            _select_zipped_masks_and_remove_folder(segment_cfg, str(previous_dir), str(mask_zip))
        else:
            update_output_masks_in_config(segment_cfg, str(mask_zip))


def segment_video_using_reference(preprocessing_cfg, segment_cfg, project_cfg, continue_from_frame=None,
                                  DEBUG: bool = False, cpu_limit=None, outputs=None) -> None:
    """
    Pipeline step 1 for segment_config `segmentation_type: reference_propagation` (immobilized recordings).

    Writes the propagated label video to `output_masks` and its metadata to `output_metadata` (same files and
    metadata calculation as the 3d segmentation), intermediate results to `<output_folder>/reference_segmentation`,
    and, if `write_identity_tracks` (default True), the matching final tracks to the tracking config's
    `final_3d_tracks_df`, so that steps 2-3 can be skipped and step 4 run directly. In that case tracklets and
    tracklet matches are written as well (`write_reference_tracklets_using_config`), for the GUI and manual
    correction. Snakemake passes its declared tracking outputs in `outputs` to restrict these writes.

    segmentation_params.sum_red_and_green_channels [False] uses the unscaled red + green sum for motion and
    StarDist. Turn off green-only segmentation and tracking when selecting the sum.

    Optional settings in segment_config, under `reference_segmentation_params` (defaults in brackets). The defaults are
    the final pipeline (2026-12-06, all 561 and 488 / 505 recordings): flow motion model, middle-anchored runs of 150
    volumes overlapping by 150, adaptive time resolution, residual slab fields, contact gap. See the module docstring
    for when the alternatives make sense.
        window [5], tile_size [128], tile_stride [64], min_tile_quality [0.7], min_mask_quality [0.5],
        n_workers [12], write_identity_tracks [True], track_z [True] (follow local z motion), z_block [16],
        z_jump_penalty [0.15] (cost per plane of a z change; see continuous_shift_path),
        max_number_of_objects [220] (masks kept in the reference; immobilized recordings including the tail),
        max_overlap_fraction [0.5], min_kept_fraction [0.5] (overlap / edge check; see place_masks_without_overlap),
        motion_model ['flow'] (dense optical flow; 'tiles': rigid tiles, cheaper, for near-rigid motion; needs
        anchor 'start'; see run_reference_segmentation), flow_slabs [6], flow_mask_patch [32], flow_mask_search [0],
        anchor ['middle'] ('start': reference frame at the first window),
        contact_gap [True] (1-px gap between touching masks, see remove_contact_voxels),
        flow_adaptive_step [2.0] (time resolution adapted to the motion, single volumes where the field moves more
        than this many px between windows; null: fixed windows; see run_reference_segmentation),
        flow_chain ['tree'] ('time': chain the window flows in time), flow_refine [True] (match every window
        directly to the reference window after the chain; both only used when flow_adaptive_step is null, which always
        uses tree + refine),
        flow_z_interp ['linear'] ('nearest': the reference takes the nearest plane for the z shifts instead of mixing
        neighbouring planes),
        flow_slab_mode ['residual'] (slab fields = the common MIP field + a small per-slab residual against the
        reference slab; 'chain': an independent chain per slab),
        flow_z_edge ['clamp'] (z samples outside the volume take the edge plane when building the reference; 'drop':
        they get no weight, which can leave parts of the top / bottom planes without any volume; see warp_volume),
        z_support_min_quality [null] (off; e.g. 0.8: the z-support gate, see run_reference_segmentation),
        mask_depth_min_corr [null] (off; e.g. 0.5: the depth gate per mask and volume, see mask_depth_quality),
        segment_volumes [150] (one reference per run of that many volumes, linked; null: one reference for the whole
        recording; see utils_reference_segmentation_segments), segment_overlap [150] (= segment_volumes: every volume
        is in two runs, which the traces step crossfades), segment_min_iou [0.3],
        segment_link_volumes [30] (overlap volumes used for the links, evenly spaced),
        segment_shared_max_dev [[1, 1, 1]] ((z, y, x) px: how far the continuous placement of a shared shape may be
        from the segment's own mask before the mask is re-anchored on it),
        segment_shared_cut_overlaps [True] (cut the overlaps of the shared shapes in any segment from all segments),
        segment_shared_centre ['chain_tight'] (how each run places a neuron's shared shape: 'chain' chains the placement
        from the previous run, which lets it drift by up to ~1 plane over the runs (6.5% of the neuron x boundary
        pairs of the 40 final projects differ by >= 1 plane between neighbouring runs); 'own': every run centres
        the shape on its own mask (sub-plane centroid); 'chain_tight': chained only within
        segment_shared_centre_tol [0.75] planes of the own mask, else 'own'. Steps 1 + 4 on 4 recordings, placement
        >= 1 plane from the consensus of both runs' own masks: 18.4% ('chain') / 2.5% ('own') / 3.2%
        ('chain_tight'); see shared_mask_shapes. Changing them reuses the cached runs (only the shared shapes, their
        propagation and the stitching are recomputed)),
        segment_link_reid [None] (e.g. ['superglue', 'barlow']: re-ID check of the links, see
        utils_reference_segmentation_reid), segment_link_reid_barlow_networks [None] (paths of the Barlow networks'
        resnet50.pth; default: the Zimmer lab networks, BARLOW_NETWORK_FOLDER),
        segment_carry_runs [0] (carry every neuron with the flow into up to this many runs on each side of the runs
        that segmented it, where the flow agrees with the neighbouring landmarks; carry_unlinked_masks),
        segment_carry_max_landmark_error [1.0] (px),
        segment_carry_rescue_prob [None] (e.g. 0.3: place a carried neuron on a StarDist object of the run's reference
        down to this probability where one lies at the carried place; stardist_candidates)
    Removed options (REMOVED_PARAMS) are refused unless set to the behaviour that remains.
    postprocessing_params.max_number_of_objects is not used here: its default (180) is meant for moving recordings.
    """
    from wbfm.utils.segmentation.util.utils_paths import check_owned_segmentation_outputs, segmentation_output_paths
    from wbfm.utils.tracklets.utils_identity_tracklets import (
        DEFAULT_IDENTITY_TRACKS_FNAME, reference_tracking_outputs, select_automatic_output_if_unset)
    from wbfm.utils.segmentation.util.utils_metadata import calc_metadata_full_video
    from wbfm.utils.general.compute_resources import usable_cpus

    if continue_from_frame is not None:
        raise NotImplementedError("continue_from_frame is not supported for reference_propagation")
    params, video_fname, num_frames, intensity_unit = preflight_reference_segmentation(segment_cfg, project_cfg, debug=DEBUG)
    out_dir = reference_segmentation_dir(segment_cfg)
    mask_dir, mask_zip, metadata_fname = segmentation_output_paths(segment_cfg)
    check_owned_segmentation_outputs(project_cfg.project_dir, segment_cfg, (mask_dir, mask_zip, metadata_fname, out_dir))
    mask_zip = Path(mask_zip)
    segment_cfg.config['output_metadata'] = segment_cfg.unresolve_absolute_path(metadata_fname)
    stardist_model_name = segment_cfg.config['segmentation_params']['stardist_model_name']
    tracks_fname = None
    owned = []
    if params.get('write_identity_tracks', True):
        products, owned = reference_tracking_outputs(project_cfg)
        if outputs is not None:
            owned = [path for path in owned if path in outputs]
        if products[0] in owned:
            tracks_fname = products[0]
    project_cfg.logger.info(f"Reference segmentation of {video_fname} (volumes 0-{num_frames - 1}); "
                            f"intermediate results in {out_dir}")
    run_kw = _reference_run_kwargs(params, stardist_model_name, intensity_unit)
    segment_volumes = params.get('segment_volumes', DEFAULT_SEGMENT_VOLUMES)
    if not segment_volumes:
        from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import (
            run_provenance, write_run_provenance, write_single_run_qc,
        )
        provenance = run_provenance(video_fname, 0, num_frames, run_kw)
    run_kw['tracks_out_fname'] = tracks_fname
    run_kw['logger'] = project_cfg.logger
    manifest_name = 'segments.pending.npz'
    cpus = usable_cpus()
    if cpu_limit is not None:
        cpus = min(cpu_limit, cpus)
    if cpus < 1:
        raise ValueError("The allocated CPU count must be positive")
    incomplete = out_dir / STEP1_INCOMPLETE
    with _reference_mask_output(segment_cfg, mask_zip) as abs_mask_fname:
        run_kw['masks_out_fname'] = abs_mask_fname
        if segment_volumes:
            # one reference per segment of the recording, linked by mask overlap (utils_reference_segmentation_segments)
            from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import (
                DEFAULT_SHARED_CENTRE, DEFAULT_SHARED_CENTRE_TOL, run_reference_segmentation_in_segments,
            )
            run_kw['n_workers'] = params.get('n_workers')
            channel = _reference_channel(segment_cfg, project_cfg)
            if channel == 'red + green':
                # Only integer sums have a historical camera gain. Float sums have their own intensity range.
                alpha = preprocessing_cfg.config.get('alpha_red') if intensity_unit is None else None
            else:
                alpha = preprocessing_cfg.config.get(f'alpha_{channel}')
            run_reference_segmentation_in_segments(video_fname, 0, num_frames, out_dir, n_total=num_frames,
                                                   manifest_name=manifest_name, incomplete_marker=incomplete,
                                                   segment_volumes=int(segment_volumes),
                                                   segment_parallel_runs=params.get('segment_parallel_runs'),
                                                   cpu_limit=cpu_limit,
                                                   overlap=int(params.get('segment_overlap', segment_volumes)),
                                                   min_iou=float(params.get('segment_min_iou', 0.3)),
                                                   link_volumes=params.get('segment_link_volumes', 30),
                                                   link_reid=params.get('segment_link_reid', None),
                                                   shared_max_dev=params.get('segment_shared_max_dev', None) or (1, 1, 1),
                                                   shared_cut_overlaps=bool(params.get('segment_shared_cut_overlaps', True)),
                                                   shared_centre=params.get('segment_shared_centre', DEFAULT_SHARED_CENTRE),
                                                   shared_centre_tol=float(params.get('segment_shared_centre_tol')
                                                                           if params.get('segment_shared_centre_tol')
                                                                           is not None else DEFAULT_SHARED_CENTRE_TOL),
                                                   carry_runs=int(params.get('segment_carry_runs', 0) or 0),
                                                   carry_kwargs=dict(max_landmark_error=float(params.get(
                                                       'segment_carry_max_landmark_error', 1.0)),
                                                       rescue_prob=params.get('segment_carry_rescue_prob', None)),
                                                   reid_kwargs=dict(alpha=alpha,
                                                       networks=params.get('segment_link_reid_barlow_networks', None)),
                                                   **run_kw)
        else:
            run_kw['tracks_out_fname'] = tracks_fname or out_dir / 'tracks_propagated.h5'
            from wbfm.utils.segmentation.util.reference_run_scheduler import limit_native_threads
            workers = min(run_kw['n_workers'], cpus)
            run_kw['n_workers'] = workers
            with limit_native_threads(workers):
                out_dir.mkdir(parents=True, exist_ok=True)
                incomplete.touch()
                run_reference_segmentation(video_fname, 0, num_frames, out_dir, n_total=num_frames, **run_kw)
        # Metadata exactly as for the 3d segmentation (on the red channel)
        if isinstance(video_fname, SummedZarrVideos):
            red_fname = video_fname.red
        elif project_cfg.is_single_channel:
            red_fname = video_fname
        else:
            red_fname = project_cfg.get_preprocessing_class().get_path_to_preprocessed_data(red_not_green=True)
        red_data = zarr_reader_folder_or_zipstore(Path(project_cfg.project_dir) / red_fname)
        masks_zarr = zarr_reader_folder_or_zipstore(abs_mask_fname)
        calc_metadata_full_video(list(range(num_frames)), masks_zarr, red_data, metadata_fname, max_workers=min(4, cpus))

        # Tracklets + matches for the GUI and manual correction (they need the metadata written just above)
        if tracks_fname is not None:
            select_automatic_output_if_unset(project_cfg.get_tracking_config(), 'final_3d_tracks_df',
                                             DEFAULT_IDENTITY_TRACKS_FNAME)
        if owned:
            import pandas as pd
            source = tracks_fname or out_dir / ('tracks_stitched.h5' if segment_volumes else 'tracks_propagated.h5')
            write_reference_tracklets_using_config(project_cfg, df_tracks=pd.read_hdf(source), outputs=owned,
                                                  metadata_fname=metadata_fname,
                                                  manifest_name=manifest_name if segment_volumes else 'segments.npz')
    if segment_volumes:
        # Publish only after masks, metadata and the requested automatic tracks/tracklets are all on disk.
        (out_dir / manifest_name).replace(out_dir / 'segments.npz')
    else:
        write_single_run_qc(out_dir, 0, num_frames, run_kw['max_objects'])
        write_run_provenance(out_dir, provenance)
    incomplete.unlink(missing_ok=True)
    try:
        from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import save_maxproj_diagnostic
        save_maxproj_diagnostic(out_dir, title=Path(project_cfg.project_dir).name)
    except Exception as e:   # a diagnostic only: never fail the segmentation for it
        project_cfg.logger.warning(f"Max projection check failed: {e!r}")

    project_cfg.logger.info(f"Done with reference segmentation: {mask_zip}"
                            + (f"; identity tracks and tracklets: {tracks_fname}" if tracks_fname else ""))
