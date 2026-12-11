"""
Diagnostic images of the motion-corrected reference of the reference segmentation (run_reference_segmentation).

The reference is the mean of the whole recording after the tile motion model (xy per tile and volume, z per tile)
moves every volume into the reference frame. If the model were perfect, a reference built from only part of the
recording (an "epoch") would be the same image as the full one, up to bleaching and noise. Errors of the model show up
as:
    - residual shifts between the epoch references and the full reference (the model drifts slowly), per tile
    - tiles whose content does not match between epochs at all (deformation, neurons leaving the tile)
    - color fringes in an overlay of the first / middle / last epoch
    - masks that sit on the neurons in the reference but not in the volumes: the mask / surrounding-shell intensity
      ratio of the propagated masks over time

The masks are not moved with the tile shifts but with their own per-mask shifts (mask_shifts_per_window), so the
placement check is the most direct test of what the traces see; the epoch references test the tile motion model.

    maxproj_check / save_maxproj_diagnostic (flow model): max projections of the corrected mean, the uncorrected mean
    and the middle volumes of every run, and a blur map (written by step 1 into <refseg_dir>/diagnostics/maxproj.png).

    save_reference_diagnostics(refseg_dir, video_fname, masks_fname)
writes into <refseg_dir>/diagnostics: reference_epochs.png (xy), reference_residual_shifts.png,
reference_z_views.png, mask_placement.png, summary.csv / per_tile.csv / mask_placement.csv, and the epoch
references in references.npz (reused when the function is called again with the same epochs).
"""
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pandas as pd
from scipy import ndimage

from wbfm.utils.external.utils_zarr import (
    SummedZarrVideos, ZarrVideoSource, resolve_zarr_path, zarr_reader_folder_or_zipstore,
)
from wbfm.utils.segmentation.util.utils_paths import project_owns_path
from wbfm.utils.segmentation.util.utils_reference_segmentation import (
    build_registered_reference, dog_filter, fill_tile_shifts, load_reference_labels, reference_segmentation_dir,
    reference_video_inputs,
)


def load_motion_model(refseg_dir, min_tile_quality: Optional[float] = None):
    """Per-volume tile shifts (z, y, x) and the usable tiles exactly as run_reference_segmentation built the reference."""
    m = np.load(Path(refseg_dir) / 'motion.npz')
    active, centers = m['active'], m['centers']
    s_full, q_full = fill_tile_shifts(m['shifts'], m['quality'], centers, active)
    z = m['z_shifts'] if 'z_shifts' in m.files else np.zeros(s_full.shape[:2], dtype=np.float32)
    s3 = np.concatenate([np.nan_to_num(z)[..., None], s_full], axis=2)
    if min_tile_quality is None:
        min_tile_quality = float(m['min_tile_quality']) if 'min_tile_quality' in m else 0.7
    use = q_full >= min_tile_quality
    if 'z_support' in m:
        use &= m['z_support']
    grid = SimpleNamespace(tiles=[tuple(int(v) for v in t) for t in m['tiles']])
    return dict(shifts=s3, use=use, grid=grid, active=active, centers=centers, start=int(m['start']),
                end=int(m['end']), motion_model=str(m['motion_model']) if 'motion_model' in m else 'tiles',
                min_tile_quality=min_tile_quality)


def _fill(ref):
    return np.nan_to_num(ref, nan=float(np.nanmedian(ref)) if np.isfinite(ref).any() else 0.)


def tile_signal(ref: np.ndarray, tiles) -> np.ndarray:
    """Band-pass energy of the reference per tile; tiles with little of it give unreliable residual shifts."""
    d = dog_filter(ref)
    return np.array([float((d[:, y0:y1, x0:x1] ** 2).mean()) for y0, y1, x0, x1 in tiles])


def tile_residuals(ref: np.ndarray, other: np.ndarray, tiles, active, upsample: int = 4):
    """Per tile: shift (z, y, x) that registers `other` onto `ref` (DoG-filtered), and their NCC after the DoG."""
    from skimage.registration import phase_cross_correlation
    a_all, b_all = dog_filter(ref), dog_filter(other)
    shifts = np.full((len(tiles), 3), np.nan)
    ncc = np.full(len(tiles), np.nan)
    for j, (y0, y1, x0, x1) in enumerate(tiles):
        if not active[j]:
            continue
        a, b = a_all[:, y0:y1, x0:x1], b_all[:, y0:y1, x0:x1]
        try:
            shifts[j] = phase_cross_correlation(a, b, upsample_factor=upsample, normalization=None)[0]
        except Exception:
            continue
        a0, b0 = a - a.mean(), b - b.mean()
        den = np.sqrt((a0 ** 2).sum() * (b0 ** 2).sum())
        ncc[j] = (a0 * b0).sum() / den if den > 0 else np.nan
    return shifts, ncc


def mask_placement_contrast(video_fname: ZarrVideoSource, masks_fname: str, times, shell: int = 2) -> pd.DataFrame:
    """
    For each sampled volume: per mask, the mean intensity inside the propagated mask over the mean in a shell of
    `shell` px around it (xy, excluding all masks). A mask on its neuron gives a clearly higher ratio than a mask next to
    it; the ratio falling over time means that the masks drift off the neurons.
    """
    video = zarr_reader_folder_or_zipstore(video_fname)
    masks = zarr_reader_folder_or_zipstore(resolve_zarr_path(masks_fname))
    rows = []
    fp = np.ones((1, 2 * shell + 1, 2 * shell + 1), dtype=bool)
    for t in times:
        lab = np.asarray(masks[t])
        if lab.max() == 0:
            continue
        vol = np.asarray(video[t]).astype(np.float32)
        ids = np.unique(lab)
        ids = ids[ids > 0]
        ring = ndimage.grey_dilation(lab, footprint=fp)
        ring[lab > 0] = 0
        inside = ndimage.mean(vol, lab, ids)
        around = ndimage.mean(vol, ring, ids)
        bg = float(np.percentile(vol, 5))
        with np.errstate(invalid='ignore', divide='ignore'):
            ratio = (np.asarray(inside) - bg) / (np.asarray(around) - bg)
        rows.append(dict(time=t, n_masks=len(ids), median_ratio=float(np.nanmedian(ratio)),
                         q25_ratio=float(np.nanpercentile(ratio, 25)),
                         fraction_below_1_2=float(np.nanmean(ratio < 1.2))))
    return pd.DataFrame(rows)


def _norm(img, lo=1, hi=99.7):
    a, b = np.nanpercentile(img, [lo, hi])
    return np.clip((img - a) / max(b - a, 1e-6), 0, 1)


def save_reference_diagnostics(refseg_dir, video_fname: ZarrVideoSource, masks_fname: Optional[str] = None, n_epochs: int = 4,
                               short_window: int = 10, n_placement_volumes: int = 60, n_workers: int = 12,
                               min_tile_quality: Optional[float] = None, out_dir=None, title: str = '',
                               min_match_ncc: float = 0.5) -> pd.DataFrame:
    """
    See the module docstring. Returns the per-epoch summary table.
    min_match_ncc: a tile whose epoch image correlates less than this with the other reference (after the DoG) does
    not match at all (deformation, neurons moved out of the tile, or no structure); its phase-correlation shift is
    arbitrary, so it is counted as 'no match' instead of as a residual shift.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries

    refseg_dir = Path(refseg_dir)
    out_dir = refseg_dir / 'diagnostics' if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mm = load_motion_model(refseg_dir, min_tile_quality)
    min_tile_quality = mm['min_tile_quality']
    s3, use, grid, active, start, end = mm['shifts'], mm['use'], mm['grid'], mm['active'], mm['start'], mm['end']
    tiles = grid.tiles
    ref_full = _fill(np.load(refseg_dir / 'ref_mean.npy'))
    masks_ref = load_reference_labels(refseg_dir / 'masks_ref')

    def ref_of(a, b, shifts=None, use_=None):
        sh = s3[a - start:b - start] if shifts is None else shifts
        u = use[a - start:b - start] if use_ is None else use_
        if mm['motion_model'] == 'flow' and shifts is None:
            from wbfm.utils.traces.cnmf_demixing import registered_run_volumes
            from wbfm.utils.segmentation.util.utils_reference_segmentation_flow import _use_weight
            from wbfm.utils.segmentation.util.utils_reference_segmentation import _tile_weight
            w_tile = _tile_weight(tiles[0][1] - tiles[0][0], 1)[0]
            hann_sum = np.zeros(ref_full.shape[1:], np.float32)
            for y0, y1, x0, x1 in tiles:
                hann_sum[y0:y1, x0:x1] += w_tile
            acc = np.zeros_like(ref_full)
            total = np.zeros_like(ref_full)
            video = zarr_reader_folder_or_zipstore(video_fname)
            for i, vol in enumerate(registered_run_volumes(refseg_dir, video, start=a, end=b)):
                w = _use_weight(u[i], tiles, hann_sum, w_tile) * np.isfinite(vol)
                acc += np.nan_to_num(vol) * w
                total += w
            return _fill(np.divide(acc, total, out=np.full_like(acc, np.nan), where=total > 0))
        return _fill(build_registered_reference(video_fname, a, b, grid, sh, u, n_workers=n_workers)[0])

    n_epochs = min(max(int(n_epochs), 1), end - start)
    edges = np.linspace(start, end, n_epochs + 1).round().astype(int)
    epochs = [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]
    logging.info(f"Epoch references {epochs}")
    cache = out_dir / 'references.npz'
    c = np.load(cache) if cache.exists() else None
    sources = [refseg_dir / 'motion.npz', refseg_dir / 'ref_mean.npy']
    if mm['motion_model'] == 'flow':
        sources.append(refseg_dir / 'flow.npz')
    version = [f.stat().st_mtime_ns for f in sources]
    if (c is not None and 'sources' in c and c['sources'].tolist() == version
            and str(c['video']) == str(video_fname) and float(c['min_quality']) == min_tile_quality
            and c['epochs'].tolist() == [list(e) for e in epochs] and int(c['short_window']) == short_window):
        refs, shorts, uncorrected = list(c['refs']), list(c['shorts']), c['uncorrected']
    else:
        refs = [ref_of(a, b) for a, b in epochs]
        # references of a few volumes (no averaging over slow model errors) in the middle of each epoch
        shorts = []
        for a, b in epochs:
            m = max(a, (a + b) // 2 - short_window // 2)
            shorts.append(ref_of(m, min(m + short_window, b)))
        # without any correction (all tiles, zero shift)
        n_t = end - start
        uncorrected = ref_of(start, end, np.zeros_like(s3), np.broadcast_to(active, (n_t, len(tiles))).copy())
        np.savez(cache, epochs=np.array(epochs), short_window=short_window, refs=np.array(refs, dtype=np.float32),
                 shorts=np.array(shorts, dtype=np.float32), uncorrected=uncorrected.astype(np.float32),
                 sources=version, video=str(video_fname), min_quality=min_tile_quality)

    # per-tile residuals of each epoch vs the full reference, and first vs last epoch. The summary uses only the
    # tiles with the most structure (top half of the active tiles by band-pass energy): in dim tiles the phase
    # correlation fails and gives arbitrary shifts of tens of px
    energy = tile_signal(ref_full, tiles)
    signal = active & (energy >= np.median(energy[active]))
    rows, tile_rows = [], []
    res_all, ncc_all = [], []
    for k, (r, (a, b)) in enumerate(zip(refs, epochs)):
        sh, ncc = tile_residuals(ref_full, r, tiles, active)
        res_all.append(sh)
        ncc_all.append(ncc)
        for j in np.flatnonzero(active):
            tile_rows.append(dict(compare=f'epoch {k} vs full', start=a, end=b, tile=j, signal_tile=signal[j],
                                  energy=energy[j], dz=sh[j, 0], dy=sh[j, 1], dx=sh[j, 2], ncc=ncc[j]))
        matched = signal & (ncc >= min_match_ncc)
        xy = np.linalg.norm(sh[matched, 1:], axis=1)
        rows.append(dict(epoch=k, start=a, end=b, signal_tiles=int(signal.sum()),
                         no_match_fraction=float(1 - matched.sum() / max(signal.sum(), 1)),
                         median_xy_residual_px=np.nanmedian(xy) if len(xy) else np.nan,
                         p90_xy_residual_px=np.nanpercentile(xy, 90) if len(xy) else np.nan,
                         max_xy_residual_px=np.nanmax(xy) if len(xy) else np.nan,
                         median_abs_z_residual_planes=np.nanmedian(np.abs(sh[matched, 0])) if len(xy) else np.nan,
                         median_ncc_vs_full=np.nanmedian(ncc[signal])))
    sh_fl, ncc_fl = tile_residuals(refs[0], refs[-1], tiles, active)
    for j in np.flatnonzero(active):
        tile_rows.append(dict(compare=f'epoch {n_epochs - 1} vs epoch 0', start=epochs[-1][0], end=epochs[-1][1],
                              tile=j, signal_tile=signal[j], energy=energy[j], dz=sh_fl[j, 0], dy=sh_fl[j, 1],
                              dx=sh_fl[j, 2], ncc=ncc_fl[j]))
    summary = pd.DataFrame(rows)
    m_fl = signal & (ncc_fl >= min_match_ncc)
    xy_fl = np.linalg.norm(sh_fl[m_fl, 1:], axis=1)
    summary['first_vs_last_no_match_fraction'] = float(1 - m_fl.sum() / max(signal.sum(), 1))
    summary['first_vs_last_median_xy_px'] = np.nanmedian(xy_fl) if len(xy_fl) else np.nan
    summary['first_vs_last_p90_xy_px'] = np.nanpercentile(xy_fl, 90) if len(xy_fl) else np.nan
    summary['first_vs_last_median_ncc'] = np.nanmedian(ncc_fl[signal])

    # mask placement over time
    placement = None
    if masks_fname is not None and resolve_zarr_path(masks_fname).exists() and np.any(masks_ref):
        times = np.linspace(start, end - 1, n_placement_volumes).round().astype(int)
        placement = mask_placement_contrast(video_fname, str(masks_fname), times)
        placement.to_csv(out_dir / 'mask_placement.csv', index=False)
        for k, (a, b) in enumerate(epochs):
            sel = placement[(placement.time >= a) & (placement.time < b)] if len(placement) else placement
            summary.loc[k, 'mask_placement_median_ratio'] = sel.median_ratio.median() if len(sel) else np.nan
            summary.loc[k, 'mask_placement_q25_ratio'] = sel.q25_ratio.median() if len(sel) else np.nan
            summary.loc[k, 'masks_present'] = sel.n_masks.median() if len(sel) else np.nan
        # the same ratio for the reference masks on the reference (upper bound of what placement can reach)
        lab = masks_ref
        ids = np.unique(lab)[1:]
        ring = ndimage.grey_dilation(lab, footprint=np.ones((1, 5, 5), dtype=bool))
        ring[lab > 0] = 0
        bg = float(np.percentile(ref_full, 5))
        r_ref = (np.asarray(ndimage.mean(ref_full, lab, ids)) - bg) / (np.asarray(ndimage.mean(ref_full, ring, ids)) - bg)
        summary['mask_ratio_on_reference'] = float(np.nanmedian(r_ref))
        summary['mask_q25_ratio_on_reference'] = float(np.nanpercentile(r_ref, 25))
        summary['masks_in_reference'] = len(ids)
    summary.to_csv(out_dir / 'summary.csv', index=False)
    pd.DataFrame(tile_rows).to_csv(out_dir / 'per_tile.csv', index=False)

    # ---- figure 1: xy
    mip = lambda v: v.max(0)
    fig, axs = plt.subplots(2, max(n_epochs, 4), figsize=(5 * max(n_epochs, 4), 10.5))
    for k, (r, (a, b)) in enumerate(zip(refs, epochs)):
        axs[0, k].imshow(_norm(mip(r)), cmap='gray')
        axs[0, k].set_title(f'epoch {k}: volumes {a}-{b - 1}', fontsize=10)
    for k in range(n_epochs, axs.shape[1]):
        axs[0, k].axis('off')
    mid = n_epochs // 2
    rgb = np.stack([_norm(mip(refs[0])), _norm(mip(refs[mid])), _norm(mip(refs[-1]))], -1)
    axs[1, 0].imshow(rgb)
    axs[1, 0].set_title(f'red: epoch 0, green: epoch {mid}, blue: epoch {n_epochs - 1}\n'
                        f'(white = consistent; color fringes = residual motion)', fontsize=10)
    axs[1, 1].imshow(_norm(mip(ref_full)), cmap='gray')
    axs[1, 1].set_title('full reference', fontsize=10)
    axs[1, 2].imshow(_norm(mip(uncorrected)), cmap='gray')
    axs[1, 2].set_title('full mean without correction', fontsize=10)
    ov = np.stack([_norm(mip(ref_full))] * 3, -1)
    ov[find_boundaries(mip(masks_ref), mode='inner')] = [1, 0.3, 0]
    axs[1, 3].imshow(ov)
    axs[1, 3].set_title(f'reference masks ({len(np.unique(masks_ref)) - 1}) on the full reference', fontsize=10)
    for k in range(4, axs.shape[1]):
        axs[1, k].axis('off')
    for ax in axs.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f'{title}  motion-corrected reference: max projections over z', fontsize=14)
    fig.tight_layout()
    fig.savefig(out_dir / 'reference_epochs.png', dpi=90)
    plt.close(fig)

    # ---- figure 2: residual shifts per tile
    centers = mm['centers']
    ny_, nx_ = ref_full.shape[1:]
    fig, axs = plt.subplots(1, n_epochs + 1, figsize=(6.5 * (n_epochs + 1), 6.5 * ny_ / nx_ + 1.6))
    pairs = [(f'epoch {k} vs full', res_all[k], ncc_all[k]) for k in range(n_epochs)] + \
            [(f'epoch {n_epochs - 1} vs epoch 0', sh_fl, ncc_fl)]
    scale = 10.0
    for ax, (lab, sh, ncc) in zip(axs, pairs):
        ax.imshow(_norm(mip(ref_full)), cmap='gray', alpha=0.6)
        ok = signal & np.isfinite(sh[:, 1]) & (ncc >= min_match_ncc)
        bad = signal & ~ok
        mag = np.linalg.norm(sh[:, 1:], axis=1)
        ax.plot(centers[bad, 1], centers[bad, 0], 'x', color='magenta', ms=12, mew=2.5)
        q = ax.quiver(centers[ok, 1], centers[ok, 0], sh[ok, 2] * scale, sh[ok, 1] * scale, mag[ok],
                      angles='xy', scale_units='xy', scale=1, cmap='autumn_r', clim=(0, 4), width=0.006)
        for j in np.flatnonzero(ok):
            ax.text(centers[j, 1], centers[j, 0] + 14, f'{mag[j]:.1f}|{sh[j, 0]:+.1f}', fontsize=6, ha='center',
                    color='cyan')
        txt = f'median {np.nanmedian(mag[ok]):.2f} px, max {np.nanmax(mag[ok]):.2f} px' if ok.any() else 'no matched tile'
        ax.set_title(f'{lab}\n{txt}\nno match (x): {bad.sum()} of {signal.sum()} tiles', fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(q, ax=axs, shrink=0.7, label='xy residual (px)')
    fig.suptitle(f'{title}\nresidual shift per tile (tiles with the most structure; arrows x{scale:.0f}; labels: '
                 f'|xy| px | z planes; x: correlation < {min_match_ncc} = the tile content does not match)', fontsize=12)
    fig.savefig(out_dir / 'reference_residual_shifts.png', dpi=90, bbox_inches='tight')
    plt.close(fig)

    # ---- figure 3: z views (max over y: x-z; max over x: y-z), planes stretched for display
    nz = ref_full.shape[0]
    stretch = max(1, int(round(ref_full.shape[2] / nz / 4)))
    imgs = [('full reference', ref_full), ('without correction', uncorrected)] + \
           [(f'epoch {k}', r) for k, r in enumerate(refs)]
    fig, axs = plt.subplots(len(imgs), 2, figsize=(16, 2.0 * len(imgs) * stretch * nz / 128 + 2),
                            gridspec_kw=dict(width_ratios=[ref_full.shape[2], ref_full.shape[1]]))
    for (lab, v), row in zip(imgs, axs):
        row[0].imshow(_norm(np.repeat(v.max(1), stretch, 0)), cmap='gray', aspect='auto')
        row[1].imshow(_norm(np.repeat(v.max(2), stretch, 0)), cmap='gray', aspect='auto')
        row[0].set_ylabel(lab, fontsize=9)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
    axs[0, 0].set_title('x-z (max over y)')
    axs[0, 1].set_title('y-z (max over x)')
    fig.suptitle(f'{title}  z views ({nz} planes, each shown {stretch}x)', fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / 'reference_z_views.png', dpi=90)
    plt.close(fig)

    # ---- figure 4: mask placement over time
    if placement is not None and len(placement):
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(placement.time, placement.median_ratio, 'k.-', label='median over masks')
        ax.plot(placement.time, placement.q25_ratio, '.-', color='tab:orange', label='25th percentile')
        if 'mask_ratio_on_reference' in summary:
            ax.axhline(summary.mask_ratio_on_reference.iloc[0], color='black', ls='--',
                       label='reference masks on the reference: median')
            ax.axhline(summary.mask_q25_ratio_on_reference.iloc[0], color='tab:orange', ls='--',
                       label='reference masks on the reference: 25th percentile')
        ax.axhline(1, color='grey', lw=0.8)
        for a, _ in epochs[1:]:
            ax.axvline(a, color='grey', ls=':', lw=0.8)
        ax.set_xlabel('volume')
        ax.set_ylabel('mask / surrounding shell intensity')
        ax2 = ax.twinx()
        ax2.plot(placement.time, placement.n_masks, color='tab:blue', alpha=0.4, lw=1)
        ax2.set_ylabel('masks present', color='tab:blue')
        ax.legend(fontsize=8, loc='lower left')
        ax.set_title(f'{title}  placement of the propagated masks (background-subtracted, 2 px shell)')
        fig.tight_layout()
        fig.savefig(out_dir / 'mask_placement.png', dpi=90)
        plt.close(fig)
    else:
        (out_dir / 'mask_placement.png').unlink(missing_ok=True)
        if placement is None:
            (out_dir / 'mask_placement.csv').unlink(missing_ok=True)
    return summary


def _dog(m):
    return ndimage.gaussian_filter(m, 1) - ndimage.gaussian_filter(m, 3)


def maxproj_check(corrected: np.ndarray, raw: np.ndarray, middle: np.ndarray, block: int = 16,
                  min_signal: float = 0.06) -> dict:
    """
    Is the motion fully corrected? Compares max projections (y, x) of the corrected mean (every volume warped into
    the reference), the uncorrected mean (the motion the model has to correct) and the uncorrected mean of a few
    volumes around the middle (little motion: as sharp as the data allow). Per block of block x block px with signal:
    neuron-scale structure (std of the difference of Gaussians, sigma 1 - 3) relative to the block's signal above
    background. ratio = corrected / middle: ~1 where the motion is corrected, < 1 where the corrected mean is blurred
    (e.g. 0.8: a moving tail). Caveat: where the middle volumes themselves move, the ratio can exceed 1.
    Returns dict(ratio (blocks; NaN without signal), ratio_raw (uncorrected / middle), block, corrected_med,
    corrected_p10, raw_med, raw_p10).
    """
    corrected, raw, middle = (np.asarray(x, dtype=np.float64) for x in (corrected, raw, middle))
    bg = float(np.percentile(middle, 20))
    sig = ndimage.uniform_filter(middle, block)[block // 2::block, block // 2::block]
    has = sig > bg + min_signal * (np.percentile(middle, 99.5) - bg)

    def score(m):
        d = _dog(m)
        out = np.full(has.shape, np.nan)
        for i, j in zip(*np.nonzero(has)):
            sl = (slice(i * block, (i + 1) * block), slice(j * block, (j + 1) * block))
            out[i, j] = d[sl].std() / max(m[sl].mean() - bg, 1e-6)
        return out

    sm = score(middle)
    ratio, ratio_raw = score(corrected) / sm, score(raw) / sm
    stat = lambda r, q: float(np.nanpercentile(r, q)) if np.isfinite(r).any() else np.nan
    return dict(ratio=ratio.astype(np.float32), ratio_raw=ratio_raw.astype(np.float32), block=block,
                corrected_med=stat(ratio, 50), corrected_p10=stat(ratio, 10), raw_med=stat(ratio_raw, 50),
                raw_p10=stat(ratio_raw, 10))


def _block_stats(x: np.ndarray, block: int):
    nz, ny, nx = x.shape
    xb = x[:, :ny // block * block, :nx // block * block].reshape(nz, ny // block, block, nx // block, block)
    return xb.mean(axis=(0, 2, 4)), xb.var(axis=(0, 2, 4))


def _dog_planes(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float32)
    return np.stack([ndimage.gaussian_filter(p, 1) - ndimage.gaussian_filter(p, 3) for p in v])


def single_volume_sharpness(video_fname: ZarrVideoSource, ref: np.ndarray, t_anchor: int, start: int, end: int,
                            n_mean: int, block: int = 16, n_noise: int = 10, n_single: int = 2,
                            min_signal: float = 0.06, offsets: Optional[np.ndarray] = None, load=None) -> dict:
    """
    Is the reference as sharp as one volume? Per block of block x block px (all planes): neuron-scale structure =
    std of the per-plane difference of Gaussians (sigma 1 - 3) with the noise part removed, relative to the block's
    signal above background:
        sqrt(max(var_DoG - noise_var(mean) / n_averaged, 0)) / (mean - background),
    where noise_var(mean) = a + b * mean is fitted (median per intensity bin) on half the DoG variance of differences
    of consecutive volumes around t_anchor (per block its median over the pairs, so that motion in some pairs
    does not count as noise). Single volumes: t_anchor +- n_single (in the reference frame at the anchor,
    little motion), median per block. ratio = reference (a mean of n_mean volumes) / single volumes: 1 = as sharp as
    one volume. The floor: other single volumes (t_anchor +- (n_single + 1), + n_single + 2) against the same median,
    what an image exactly as sharp as one volume scores (noise of the measure; lower where the anchor volumes move).
    load: optional callable t -> volume (e.g. volumes already warped into the reference frame) instead of reading
    video_fname. offsets: the whole-field jump offsets (end - start, 2) of the run (global_offsets_per_volume); the volumes are moved
    into the reference frame with them first (without, a jump near the anchor reads as blur: 2026-12-05, dual worm10
    run 4, a stage jump one volume before the anchor gave p10 0.63 against a floor of 0.88).
    Returns dict(ratio_single (blocks), single_med, single_p10, floor_med, floor_p10, single_block).
    """
    from wbfm.utils.segmentation.util.utils_reference_segmentation_flow import shift_volume_xy
    lo, hi = max(start, t_anchor - n_noise), min(end - 1, t_anchor + n_noise)
    if load is None:
        video = zarr_reader_folder_or_zipstore(video_fname)
        load = lambda t: np.asarray(video[t])
    vols = {t: np.asarray(load(t)).astype(np.float32) for t in range(lo, hi + 1)}
    covered = None
    if offsets is not None:
        vols = {t: shift_volume_xy(v, offsets[t - start]) for t, v in vols.items()}
        # blocks every shifted volume covers, one block away from where pixels moved in from outside the image (the
        # frame edge moves with a jump; dual worm10 run 4 had a bright band at the shifted frame edge)
        off = np.round(np.asarray(offsets[lo - start:hi + 1 - start], dtype=float))
        ny, nx = next(iter(vols.values())).shape[1:]
        cov = np.ones((ny, nx), bool)
        for dy, dx in np.unique(off, axis=0):
            if dy == 0 and dx == 0:
                continue
            my = (abs(int(dy)) + block) if dy else 0
            mx = (abs(int(dx)) + block) if dx else 0
            c = np.zeros((ny, nx), bool)
            c[my if dy < 0 else 0:ny - (my if dy > 0 else 0), mx if dx < 0 else 0:nx - (mx if dx > 0 else 0)] = True
            cov &= c
        nby, nbx = ny // block, nx // block
        covered = cov[:nby * block, :nbx * block].reshape(nby, block, nbx, block).all((1, 3))
    mean_i, var_n = [], []
    for t in range(lo, hi):
        m, _ = _block_stats((vols[t] + vols[t + 1]) / 2, block)
        _, v = _block_stats(_dog_planes(vols[t + 1] - vols[t]), block)
        mean_i.append(m.ravel())
        var_n.append(v.ravel() / 2)
    # per block, the median over the volume pairs: motion between two volumes adds structure to their difference in
    # some pairs only, noise is in all (pooling all pairs overestimated the noise in moving recordings, and single
    # volumes were corrected too much: ratios of 1.1 - 1.25 in dual 4_9 worm5, 2026-12-05; the lower quartile is
    # biased low for pure noise)
    if not mean_i or not mean_i[0].size:
        return dict(ratio_single=np.full((ref.shape[1] // block, ref.shape[2] // block), np.nan, np.float32),
                    single_med=np.nan, single_p10=np.nan, floor_med=np.nan, floor_p10=np.nan, single_block=block)
    mean_i = np.median(np.stack(mean_i), axis=0)
    var_n = np.median(np.stack(var_n), axis=0)
    edges = np.quantile(mean_i, np.linspace(0, 1, 21))
    ib = np.clip(np.digitize(mean_i, edges) - 1, 0, 19)
    xs = np.array([np.median(mean_i[ib == j]) for j in range(20) if np.any(ib == j)])
    ys = np.array([np.median(var_n[ib == j]) for j in range(20) if np.any(ib == j)])
    coef = np.polyfit(xs, ys, 1) if len(np.unique(xs)) >= 2 else np.array([0., np.median(ys)])
    m_mid, _ = _block_stats(np.mean([vols[t] for t in vols], 0), block)
    bg = float(np.percentile(m_mid, 20))
    has = m_mid > bg + min_signal * (np.percentile(m_mid, 99.5) - bg)
    if covered is not None and covered.shape == has.shape:
        has &= covered

    def sharp(img, n_avg):
        m, _ = _block_stats(img, block)
        _, v = _block_stats(_dog_planes(img), block)
        return np.sqrt(np.maximum(v - np.maximum(np.polyval(coef, m), 0) / n_avg, 0)) / np.maximum(m - bg, 1e-6)

    single_t = [t for t in range(t_anchor - n_single, t_anchor + n_single + 1) if t in vols]
    s_single = np.median(np.stack([sharp(vols[t], 1) for t in single_t]), 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = np.where(has, sharp(np.asarray(ref, dtype=np.float32), max(n_mean, 1)) / s_single, np.nan)
        held = [np.where(has, sharp(vols[t], 1) / s_single, np.nan)
                for t in (t_anchor + n_single + 1, t_anchor + n_single + 2, t_anchor - n_single - 1) if t in vols]
    stat = lambda r, q: float(np.nanpercentile(r, q)) if np.isfinite(r).any() else np.nan
    return dict(ratio_single=ratio.astype(np.float32), single_med=stat(ratio, 50), single_p10=stat(ratio, 10),
                floor_med=float(np.median([stat(h, 50) for h in held])) if held else np.nan,
                floor_p10=float(np.median([stat(h, 10) for h in held])) if held else np.nan, single_block=block)


def _manifest_run_masks(root):
    with np.load(root / 'segments.npz') as s:
        if 'segment_masks' in s:
            return [root / str(name) for name in s['segment_masks']]
        return [root / f'segment_{k:02d}' / 'masks_shared.zarr' for k in range(len(s['bounds']))]


def save_maxproj_diagnostic(refseg_dir, title: str = '') -> Optional[pd.DataFrame]:
    """
    Figure and table of the max-projection check (maxproj_check) of a reference segmentation: one row per run
    (segment_XX/maxproj.npz, or the single maxproj.npz of refseg_dir) with the uncorrected mean, the corrected mean,
    the middle volumes and the blur map. Writes <refseg_dir>/diagnostics/maxproj.png and maxproj_summary.csv;
    returns the table (None without maxproj.npz files, e.g. the tile model).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    refseg_dir = Path(refseg_dir).resolve()
    # A direct call on one segment uses its position in the same manifest as the project report.
    manifest_root = refseg_dir if (refseg_dir / 'segments.npz').exists() else refseg_dir.parent
    numbers = {}
    if (manifest_root / 'segments.npz').exists():
        numbers = {mask.parent: k for k, mask in enumerate(_manifest_run_masks(manifest_root), 1)}
    if manifest_root == refseg_dir:
        files = [d / 'maxproj.npz' for d in numbers if (d / 'maxproj.npz').is_file()]
    elif (refseg_dir / 'motion.npz').exists():
        files = list(refseg_dir.glob('maxproj.npz'))
    else:
        files = sorted(refseg_dir.glob('segment_*/maxproj.npz')) or list(refseg_dir.glob('maxproj.npz'))
    out = refseg_dir / 'diagnostics'
    if not files:
        for name in ('maxproj.png', 'maxproj_summary.csv'):
            (out / name).unlink(missing_ok=True)
        return None
    out.mkdir(exist_ok=True)
    runs = [dict(np.load(f)) for f in files]
    # Keep the QC run number even when an earlier segment has no max-projection check.
    def run_number(folder):
        if folder in numbers:
            return numbers[folder]
        prefix, _, index = folder.name.rpartition('_')
        return int(index) + 1 if prefix == 'segment' and index.isdigit() else 1
    run_numbers = [run_number(f.parent) for f in files]
    rows = [dict(run=number, start=int(r['start']), end=int(r['end']), n_blocks=int(np.isfinite(r['ratio']).sum()),
                 corrected_med=float(r['corrected_med']), corrected_p10=float(r['corrected_p10']),
                 raw_med=float(r['raw_med']), raw_p10=float(r['raw_p10']),
                 **({key: float(r[key]) for key in ('single_med', 'single_p10', 'floor_med', 'floor_p10')}
                    if 'single_med' in r else {})) for number, r in zip(run_numbers, runs)]
    df = pd.DataFrame(rows)
    df.to_csv(out / 'maxproj_summary.csv', index=False)
    # crop to the worm
    allm = np.max([r['middle'] for r in runs], 0)
    lo = np.percentile(allm, 20)
    ys, xs = np.nonzero(ndimage.uniform_filter(allm, 9) > lo + 0.08 * (np.percentile(allm, 99.5) - lo))
    if len(ys) == 0:
        ys, xs = np.array([0, allm.shape[0] - 1]), np.array([0, allm.shape[1] - 1])
    y0, y1 = max(0, ys.min() - 15), min(allm.shape[0], ys.max() + 15)
    x0, x1 = max(0, xs.min() - 15), min(allm.shape[1], xs.max() + 15)
    h = 5.0
    fig, axes = plt.subplots(len(runs), 4, figsize=(4 * h * (x1 - x0) / max(y1 - y0, 1) + 2, len(runs) * (h + 0.4)),
                             squeeze=False)
    im = None
    for k, r in enumerate(runs):
        for c, (key, name) in enumerate((('raw', 'uncorrected mean'), ('corrected', 'corrected mean'),
                                         ('middle', 'middle volumes'))):
            img = r[key]
            axes[k, c].imshow(img[y0:y1, x0:x1], cmap='gray', vmin=np.percentile(img, 1),
                              vmax=np.percentile(img, 99.7))
            axes[k, c].set_title(f"run {run_numbers[k]} ({int(r['start'])}-{int(r['end'])}) {name}", fontsize=10)
        if 'ratio_single' in r:
            b = int(r['single_block'])
            ratio = np.kron(r['ratio_single'], np.ones((b, b)))
            im = axes[k, 3].imshow(ratio[y0:y1, x0:x1], cmap='RdYlGn', vmin=0.7, vmax=1.05)
            axes[k, 3].set_title(f"sharpness vs one volume: median {float(r['single_med']):.3f}, p10 "
                                 f"{float(r['single_p10']):.3f} (floor {float(r['floor_p10']):.3f})", fontsize=10)
        else:
            b = int(r['block'])
            ratio = np.kron(r['ratio'], np.ones((b, b)))
            im = axes[k, 3].imshow(ratio[y0:y1, x0:x1], cmap='RdYlGn', vmin=0.4, vmax=1.1)
            axes[k, 3].set_title(f"blur map (corrected / middle): median {float(r['corrected_med']):.2f}, "
                                 f"p10 {float(r['corrected_p10']):.2f}", fontsize=10)
        for ax in axes[k]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.colorbar(im, ax=axes[:, 3], shrink=0.3)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.savefig(out / 'maxproj.png', dpi=55, bbox_inches='tight')
    plt.close(fig)
    key = 'single_p10' if 'single_p10' in df else 'corrected_p10'
    worst = df.sort_values(key).iloc[0]
    logging.info(f"Max projection check ({out / 'maxproj.png'}): worst run {int(worst.run)}, {key} "
                 f"{worst[key]:.3f}" + (f" (floor {worst.floor_p10:.3f})" if key == 'single_p10' else ''))
    return df


def save_reference_diagnostics_of_project(project_dir, **kwargs) -> pd.DataFrame:
    """save_reference_diagnostics with the paths of a project whose step 1 was the reference segmentation."""
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import recorded_video_paths
    cfg = ModularProjectConfig(str(Path(project_dir) / 'project_config.yaml'))
    seg = cfg.get_segmentation_config()
    masks = seg.resolve_relative_path(seg.config['output_masks'], prepend_subfolder=False)
    kwargs.setdefault('title', Path(project_dir).name)
    root = reference_segmentation_dir(seg)
    local_root = root if project_owns_path(project_dir, root) else Path(project_dir) / '1-segmentation' / root.name

    def diagnose(run_dir, run_mask):
        opts = kwargs.copy()
        if opts.get('out_dir') is None:
            opts['out_dir'] = local_root / run_dir.relative_to(root) / 'diagnostics'
            if not project_owns_path(project_dir, opts['out_dir']):
                raise ValueError(f"Default diagnostics folder {opts['out_dir']} points outside {project_dir}. "
                                 "Pass a local out_dir.")
        elif run_dir != root:
            opts['out_dir'] = Path(opts['out_dir']) / run_dir.name
        signature = run_dir / 'run_params.json'
        if signature.exists():
            video = recorded_video_paths(run_dir, json.loads(signature.read_text()))
            if isinstance(video, list):
                video = SummedZarrVideos(*video)
        elif project_owns_path(project_dir, run_dir):
            _, video, _ = reference_video_inputs(seg, cfg)
        else:
            raise ValueError(f"Missing {signature} for borrowed masks. Call save_reference_diagnostics "
                             "with the original registration video and a local out_dir.")
        return save_reference_diagnostics(run_dir, video, run_mask, **opts)

    manifest = root / 'segments.npz'
    if manifest.exists():
        tables = []
        for k, run_mask in enumerate(_manifest_run_masks(root)):
            table = diagnose(run_mask.parent, run_mask)
            tables.append(table.assign(run=k + 1, segment_index=k))
        return pd.concat(tables, ignore_index=True)
    return diagnose(root, masks).assign(run=1)
