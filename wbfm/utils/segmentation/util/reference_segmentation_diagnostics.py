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

    save_reference_diagnostics(refseg_dir, video_fname, masks_fname)
writes into <refseg_dir>/diagnostics: reference_epochs.png (xy), reference_residual_shifts.png,
reference_z_views.png, mask_placement.png, summary.csv / per_tile.csv / mask_placement.csv, and the epoch
references in references.npz (reused when the function is called again with the same epochs).
"""
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pandas as pd
from scipy import ndimage

from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
from wbfm.utils.segmentation.util.utils_reference_segmentation import (build_registered_reference, dog_filter,
                                                                       fill_tile_shifts)


def load_motion_model(refseg_dir, min_tile_quality: float = 0.7):
    """Per-volume tile shifts (z, y, x) and the usable tiles exactly as run_reference_segmentation built the reference."""
    m = np.load(Path(refseg_dir) / 'motion.npz')
    active, centers = m['active'], m['centers']
    s_full, q_full = fill_tile_shifts(m['shifts'], m['quality'], centers, active)
    z = m['z_shifts'] if 'z_shifts' in m.files else np.zeros(s_full.shape[:2], dtype=np.float32)
    s3 = np.concatenate([np.nan_to_num(z)[..., None], s_full], axis=2)
    use = q_full >= min_tile_quality
    grid = SimpleNamespace(tiles=[tuple(int(v) for v in t) for t in m['tiles']])
    return dict(shifts=s3, use=use, grid=grid, active=active, centers=centers, start=int(m['start']),
                end=int(m['end']))


def _fill(ref):
    return np.nan_to_num(ref, nan=float(np.nanmedian(ref)))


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


def mask_placement_contrast(video_fname: str, masks_fname: str, times, shell: int = 2) -> pd.DataFrame:
    """
    For each sampled volume: per mask, the mean intensity inside the propagated mask over the mean in a shell of
    `shell` px around it (xy, excluding all masks). A mask on its neuron gives a clearly higher ratio than a mask next to
    it; the ratio falling over time means that the masks drift off the neurons.
    """
    video = zarr_reader_folder_or_zipstore(video_fname)
    masks = zarr_reader_folder_or_zipstore(masks_fname)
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


def save_reference_diagnostics(refseg_dir, video_fname: str, masks_fname: Optional[str] = None, n_epochs: int = 4,
                               short_window: int = 10, n_placement_volumes: int = 60, n_workers: int = 12,
                               min_tile_quality: float = 0.7, out_dir=None, title: str = '',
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
    s3, use, grid, active, start, end = mm['shifts'], mm['use'], mm['grid'], mm['active'], mm['start'], mm['end']
    tiles = grid.tiles
    ref_full = _fill(np.load(refseg_dir / 'ref_mean.npy'))
    masks_ref = np.load(refseg_dir / 'masks_ref.npy')

    def ref_of(a, b, shifts=None, use_=None):
        sh = s3[a - start:b - start] if shifts is None else shifts
        u = use[a - start:b - start] if use_ is None else use_
        return _fill(build_registered_reference(video_fname, a, b, grid, sh, u, n_workers=n_workers)[0])

    edges = np.linspace(start, end, n_epochs + 1).round().astype(int)
    epochs = [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]
    logging.info(f"Epoch references {epochs}")
    cache = out_dir / 'references.npz'
    c = np.load(cache) if cache.exists() else None
    if c is not None and c['epochs'].tolist() == [list(e) for e in epochs] and int(c['short_window']) == short_window:
        refs, shorts, uncorrected = list(c['refs']), list(c['shorts']), c['uncorrected']
    else:
        refs = [ref_of(a, b) for a, b in epochs]
        # references of a few volumes (no averaging over slow model errors) in the middle of each epoch
        shorts = []
        for a, b in epochs:
            m = (a + b) // 2 - short_window // 2
            shorts.append(ref_of(m, m + short_window))
        # without any correction (all tiles, zero shift)
        n_t = end - start
        uncorrected = ref_of(start, end, np.zeros_like(s3), np.broadcast_to(active, (n_t, len(tiles))).copy())
        np.savez(cache, epochs=np.array(epochs), short_window=short_window, refs=np.array(refs, dtype=np.float32),
                 shorts=np.array(shorts, dtype=np.float32), uncorrected=uncorrected.astype(np.float32))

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
    if masks_fname is not None and Path(masks_fname).exists():
        times = np.linspace(start, end - 1, n_placement_volumes).round().astype(int)
        placement = mask_placement_contrast(video_fname, str(masks_fname), times)
        placement.to_csv(out_dir / 'mask_placement.csv', index=False)
        for k, (a, b) in enumerate(epochs):
            sel = placement[(placement.time >= a) & (placement.time < b)]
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
    return summary


def save_reference_diagnostics_of_project(project_dir, **kwargs) -> pd.DataFrame:
    """save_reference_diagnostics with the paths of a project whose step 1 was the reference segmentation."""
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    cfg = ModularProjectConfig(str(Path(project_dir) / 'project_config.yaml'))
    seg = cfg.get_segmentation_config()
    pre = cfg.get_preprocessing_class()
    video = pre.get_path_to_preprocessed_data(red_not_green=True)
    video = str(Path(cfg.project_dir) / video) if not Path(video).is_absolute() else str(video)
    masks = seg.resolve_relative_path(seg.config['output_masks'], prepend_subfolder=False)
    from wbfm.utils.segmentation.util.utils_reference_segmentation import reference_segmentation_dir
    kwargs.setdefault('title', Path(project_dir).name)
    return save_reference_diagnostics(reference_segmentation_dir(seg), video, masks, **kwargs)
