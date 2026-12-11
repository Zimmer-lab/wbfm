"""
Ground-truth-free quality proxies for segmentations of (nearly) immobilized recordings.

Used to compare segmentation variants on recordings without ground truth
(segmentation/scripts/score_segmentation_proxies.py). The input is a label video whose label ids are consistent
identities across time (e.g. 4-traces/reindexed_masks.zarr.zip, or a single static label volume used for every
volume). The raw per-volume segmentation (1-segmentation/masks.zarr) has no identities and is not a valid input.

Two streaming passes over the video (parallel over chunks of volumes, each worker opens its own zarr store):
    1. per-label traces / sizes / centroids, per-voxel label frequencies (for footprints and split halves), and
       non-overlapping window means of the video (reused for the reference images of Phase 1)
    2. time series of the footprint voxels, for within-mask voxel coherence

Proxies (per neuron, then summarized):
    presence        fraction of volumes in which the label exists
    rel_noise, snr  robust high-frequency noise of the raw trace (MAD of first differences), relative to the
                    median trace, and std(high-passed trace) / noise. Mask flicker adds jumps to traces
    jump_frac       fraction of consecutive volume pairs where the label's centroid moves > 2 um; robust to slow
                    drift, so it flags identity swaps and mask flicker
    voxel_corr      median correlation of the (high-passed) footprint voxels with the neuron's trace;
                    low = mask includes background or a different neuron. NOTE: small masks score well here,
                    so read it together with coverage
    split IoU       footprint from odd vs even volumes, and from first vs second half (only meaningful for
                    per-volume masks; static masks are 1 by construction and reported as NaN)
    neighbours      fraction of adjacent label pairs (centroids < neighbour_um) with trace correlation > 0.9;
                    high = one neuron split in two or crosstalk
    centroid wander median distance (um) of the per-volume centroid from the label's median position; for a
                    still worm anything above ~1 um means the identity jumps between neurons
    coverage        for the top-N peaks of the mean image and of an activity (temporal std) image: average
                    fraction of volumes in which the peak voxel lies inside any mask. Low = missed neurons
"""
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max

from wbfm.utils.external.utils_zarr import SummedZarrVideos, ZarrVideoSource, zarr_reader_folder_or_zipstore

MAX_LABEL = 4096


def _volume_count(path):
    def shape(fname):
        video = zarr_reader_folder_or_zipstore(fname)
        with video.store:
            return video.shape

    if isinstance(path, SummedZarrVideos):
        red, green = shape(path.red), shape(path.green)
        if red != green:
            raise ValueError(f"Preprocessed red and green channel shapes differ: {red} and {green}")
        return red[0]
    return shape(path)[0]


@dataclass
class ProxyInputs:
    video_fname: ZarrVideoSource
    masks: Union[str, np.ndarray]  # zarr path of a label video, or one static (z, y, x) label volume
    start: int
    end: Optional[int]
    um_per_px_zyx: tuple = (1.5, 0.325, 0.325)
    window: int = 10  # volumes per window mean
    baseline_window: int = 150  # volumes; rolling window for F0 and high-pass filtering
    chunk_size: int = 50  # volumes per worker task; multiple of window
    n_workers: int = 12
    neighbour_um: float = 4.0
    footprint_frac: float = 0.5
    top_n_peaks: tuple = (100, 200)
    extra: dict = field(default_factory=dict)

    @property
    def is_static(self):
        return isinstance(self.masks, np.ndarray)

    def __post_init__(self):
        video_length = _volume_count(self.video_fname)
        if self.end is None:
            self.end = video_length
        if not 0 <= self.start < self.end <= video_length:
            raise ValueError(f"Invalid volume range [{self.start}, {self.end}) for a video of {video_length} volumes")
        if not self.is_static:
            mask_length = _volume_count(self.masks)
            if self.end > mask_length:
                raise ValueError(f"Volume range [{self.start}, {self.end}) exceeds the mask store's {mask_length} volumes")


def _open_masks(masks):
    if isinstance(masks, np.ndarray):
        return masks
    return zarr_reader_folder_or_zipstore(str(masks))


def _get_labels(masks, t):
    return masks if isinstance(masks, np.ndarray) else np.asarray(masks[t])


def _pass1_chunk(args):
    inp, t0, t1 = args
    video = zarr_reader_folder_or_zipstore(inp.video_fname)
    masks = _open_masks(inp.masks)
    n_t = t1 - t0
    sums = np.zeros((n_t, MAX_LABEL), dtype=np.float64)
    counts = np.zeros((n_t, MAX_LABEL), dtype=np.int64)
    cents = np.zeros((n_t, MAX_LABEL, 3), dtype=np.float64)
    # Footprint keys per (parity, half) group; key = voxel_index * MAX_LABEL + label
    keys = {g: [] for g in [(0, 0), (0, 1), (1, 0), (1, 1)]}
    mid = inp.start + (inp.end - inp.start) // 2
    window_means, current = [], []
    for i, t in enumerate(range(t0, t1)):
        vol = np.asarray(video[t]).astype(np.float32)
        lab = _get_labels(masks, t)
        idx = np.flatnonzero(lab)
        lbl = lab.ravel()[idx].astype(np.int64)
        if lbl.size and lbl.max() >= MAX_LABEL:
            raise ValueError(f"Label {lbl.max()} >= MAX_LABEL={MAX_LABEL}")
        sums[i] = np.bincount(lbl, weights=vol.ravel()[idx], minlength=MAX_LABEL)
        counts[i] = np.bincount(lbl, minlength=MAX_LABEL)
        zyx = np.unravel_index(idx, lab.shape)
        for d in range(3):
            cents[i, :, d] = np.bincount(lbl, weights=zyx[d], minlength=MAX_LABEL)
        keys[(t % 2, int(t >= mid))].append(idx.astype(np.int64) * MAX_LABEL + lbl)
        current.append(vol)
        if len(current) == inp.window or t == t1 - 1:
            window_means.append(np.mean(current, axis=0))
            current = []
    key_counts = {}
    for g, k in keys.items():
        if k:
            key_counts[g] = np.unique(np.concatenate(k), return_counts=True)
    return dict(t0=t0, sums=sums, counts=counts, cents=cents, key_counts=key_counts,
                window_means=np.stack(window_means))


def _pass2_chunk(args):
    video_fname, t0, t1, vox_idx = args
    video = zarr_reader_folder_or_zipstore(video_fname)
    return t0, np.stack([np.asarray(video[t]).ravel()[vox_idx].astype(np.float32) for t in range(t0, t1)])


def _chunks(inp):
    assert inp.chunk_size % inp.window == 0, "chunk_size must be a multiple of window"
    return [(t, min(t + inp.chunk_size, inp.end)) for t in range(inp.start, inp.end, inp.chunk_size)]


def _sum_key_counts(list_of_key_counts):
    """Sum several (unique_keys, counts) pairs into one pd.Series indexed by key."""
    parts = [pd.Series(c, index=k) for k, c in list_of_key_counts if len(k)]
    if not parts:
        return pd.Series(dtype=np.int64)
    s = pd.concat(parts)
    return s.groupby(level=0).sum()


def _footprints(key_series, presence_counts, frac):
    """Per-label footprint: voxels labelled in >= frac of the volumes where the label exists."""
    vox = (key_series.index.values // MAX_LABEL)
    lbl = (key_series.index.values % MAX_LABEL)
    keep = key_series.values >= frac * np.maximum(presence_counts[lbl], 1)
    out = {}
    for l, v in zip(lbl[keep], vox[keep]):
        out.setdefault(int(l), []).append(int(v))
    return {l: np.array(v) for l, v in out.items()}


def _iou(a, b):
    if a is None or b is None or len(a) == 0 or len(b) == 0:
        return 0.0
    inter = len(np.intersect1d(a, b, assume_unique=True))
    return inter / (len(a) + len(b) - inter)


def _robust_noise(x: pd.DataFrame) -> pd.Series:
    d = x.diff()
    mad = (d - d.median()).abs().median()
    return 1.4826 * mad / np.sqrt(2)


def _highpass(x: pd.DataFrame, w: int) -> pd.DataFrame:
    return x - x.rolling(w, center=True, min_periods=max(w // 4, 2)).mean()


def compute_segmentation_proxies(inp: ProxyInputs, out_dir: Optional[Path] = None,
                                 save_window_means: bool = False) -> tuple:
    """
    Returns (summary: pd.Series, per_neuron: pd.DataFrame, images: dict of np.ndarray).
    If out_dir is given, also saves them there; the window means (window_means.npy, float16, several GB) only if
    save_window_means.
    """
    chunks = _chunks(inp)
    logging.info(f"Pass 1 over {inp.end - inp.start} volumes in {len(chunks)} chunks")
    with ProcessPoolExecutor(inp.n_workers) as ex:
        res = sorted(ex.map(_pass1_chunk, [(inp, a, b) for a, b in chunks]), key=lambda r: r['t0'])

    sums = np.concatenate([r['sums'] for r in res])
    counts = np.concatenate([r['counts'] for r in res])
    cents = np.concatenate([r['cents'] for r in res])
    window_means = np.concatenate([r['window_means'] for r in res])
    used = np.flatnonzero(counts.sum(0) > 0)
    used = used[used > 0]
    n_t = counts.shape[0]
    times = np.arange(inp.start, inp.end)

    # Background (camera offset) and bleach-corrected reference images
    mean_img = window_means.mean(0)
    bg = float(np.median(mean_img))
    bright = (mean_img - bg) > np.percentile(mean_img - bg, 99)
    bleach = np.array([np.median((w - bg)[bright]) for w in window_means])
    bleach = bleach / np.median((mean_img - bg)[bright])
    activity_img = np.std((window_means - bg) / bleach[:, None, None, None], axis=0)
    images = dict(mean=mean_img, activity=activity_img, max_of_window_means=window_means.max(0))

    # Traces
    with np.errstate(invalid='ignore', divide='ignore'):
        F = pd.DataFrame(sums[:, used] / counts[:, used], index=times, columns=used) - bg
        cz = cents[:, used, :] / counts[:, used, None]
    F0 = F.rolling(inp.baseline_window, center=True, min_periods=inp.baseline_window // 4).quantile(0.1)
    dff = (F - F0) / F0.abs().clip(lower=1.0)
    # Noise and SNR in raw units (scale-free ratios), so masks with different baselines F0 stay comparable
    noise = _robust_noise(F)
    rel_noise = noise / F.median().abs().clip(lower=1.0)
    snr = _highpass(F, inp.baseline_window).std() / noise
    presence = (counts[:, used] > 0).mean(0)
    cz_um = cz * np.array(inp.um_per_px_zyx)
    centroid_um = np.nanmedian(cz_um, axis=0)
    # Identity stability: distance of each volume's centroid from the label's median position
    wander_um = np.nanmedian(np.linalg.norm(cz_um - centroid_um[None], axis=2), axis=0)
    # Jumps between consecutive volumes: robust to slow drift, flags identity swaps / mask flicker
    step_um = np.linalg.norm(np.diff(cz_um, axis=0), axis=2)
    with np.errstate(invalid='ignore'):
        jump_frac = np.nanmean(np.where(np.isnan(step_um), np.nan, step_um > 2.0), axis=0)

    # Footprints: full, odd/even, first/second half
    kc = {g: [] for g in [(0, 0), (0, 1), (1, 0), (1, 1)]}
    for r in res:
        for g, v in r['key_counts'].items():
            kc[g].append(v)
    parity_t = times % 2
    half_t = (times >= inp.start + (inp.end - inp.start) // 2).astype(int)

    def presence_in(sel):
        p = np.zeros(MAX_LABEL)
        p[used] = (counts[sel][:, used] > 0).sum(0)
        return p

    groups = {
        'full': ([g for g in kc], np.ones(n_t, bool)),
        'even': ([(0, 0), (0, 1)], parity_t == 0), 'odd': ([(1, 0), (1, 1)], parity_t == 1),
        'first': ([(0, 0), (1, 0)], half_t == 0), 'second': ([(0, 1), (1, 1)], half_t == 1),
    }
    fps, full_keys = {}, None
    for name, (gs, sel) in groups.items():
        ks = _sum_key_counts([x for g in gs for x in kc[g]])
        if name == 'full':
            full_keys = ks
        fps[name] = _footprints(ks, presence_in(sel), inp.footprint_frac)

    # Any-label coverage per voxel (fraction of volumes)
    vox_all = full_keys.index.values // MAX_LABEL
    any_cov = pd.Series(full_keys.values, index=vox_all).groupby(level=0).sum() / n_t
    coverage = {}
    for img_name in ['mean', 'activity']:
        sm = ndimage.gaussian_filter(images[img_name], sigma=(0.5, 1.0, 1.0))
        peaks = peak_local_max(sm, footprint=np.ones((3, 7, 7)), num_peaks=max(inp.top_n_peaks),
                               exclude_border=False)
        flat = np.ravel_multi_index(tuple(peaks.T), sm.shape)
        cov = any_cov.reindex(flat).fillna(0).values
        for n in inp.top_n_peaks:
            coverage[f'coverage_{img_name}_top{n}'] = float(cov[:n].mean())

    # Pass 2: footprint voxel time series; each voxel belongs to one label
    fp = fps['full']
    vox_owner = {}
    for l, v in fp.items():
        for x in v:
            vox_owner.setdefault(x, l)
    vox_idx = np.array(sorted(vox_owner), dtype=np.int64)
    owner = np.array([vox_owner[v] for v in vox_idx])
    logging.info(f"Pass 2: {len(vox_idx)} footprint voxels")
    with ProcessPoolExecutor(inp.n_workers) as ex:
        res2 = sorted(ex.map(_pass2_chunk, [(inp.video_fname, a, b, vox_idx) for a, b in chunks]),
                      key=lambda r: r[0])
    V = pd.DataFrame(np.concatenate([r[1] for r in res2]), index=times)
    # Light temporal smoothing (3 volumes): single-voxel series are dominated by shot noise
    Vhp = _highpass(V, inp.baseline_window).rolling(3, center=True, min_periods=1).mean()
    Fhp = _highpass(F, inp.baseline_window).rolling(3, center=True, min_periods=1).mean()

    voxel_corr = []
    for l in used:
        cols = np.flatnonzero(owner == l)
        tr = Fhp[l]
        valid = tr.notna().values
        vc = np.nan
        if len(cols) and valid.sum() > 10:
            x = Vhp.values[valid][:, cols]
            y = tr.values[valid]
            ok = ~np.isnan(x).any(1)
            x, y = x[ok], y[ok]
            x = (x - x.mean(0)) / (x.std(0) + 1e-9)
            y = (y - y.mean()) / (y.std() + 1e-9)
            vc = np.median((x * y[:, None]).mean(0))
        voxel_corr.append(vc)
    per_neuron = pd.DataFrame(dict(
        presence=presence, mean_size_vox=counts[:, used].sum(0) / (counts[:, used] > 0).sum(0),
        footprint_vox=[len(fp.get(l, [])) for l in used], centroid_wander_um=wander_um, jump_frac=jump_frac,
        rel_noise=rel_noise, snr=snr, voxel_corr=voxel_corr,
        iou_odd_even=np.nan if inp.is_static else [_iou(fps['odd'].get(l), fps['even'].get(l)) for l in used],
        iou_halves=np.nan if inp.is_static else [_iou(fps['first'].get(l), fps['second'].get(l)) for l in used],
        z_um=centroid_um[:, 0], y_um=centroid_um[:, 1], x_um=centroid_um[:, 2],
    ), index=pd.Index(used, name='label'))

    # Neighbour correlations (high-passed dF/F, on common valid volumes)
    dff_hp = _highpass(dff, inp.baseline_window)
    corr = dff_hp.corr(min_periods=max(n_t // 4, 20))
    xyz = per_neuron[['z_um', 'y_um', 'x_um']].values
    good = ~np.isnan(xyz).any(1)
    labels_good = per_neuron.index.values[good]
    tree = cKDTree(xyz[good])
    pairs = tree.query_pairs(inp.neighbour_um, output_type='ndarray')
    adj_corr = np.array([corr.loc[labels_good[a], labels_good[b]] for a, b in pairs]) if len(pairs) else np.array([])
    rng = np.random.default_rng(0)
    far = []
    if len(labels_good) >= 2:
        for _ in range(3000):
            a, b = rng.choice(len(labels_good), 2, replace=False)
            if np.linalg.norm(xyz[good][a] - xyz[good][b]) > 20:
                far.append(corr.loc[labels_good[a], labels_good[b]])
    far = np.array(far)
    n_high = np.zeros(len(per_neuron))
    for (a, b), c in zip(pairs, adj_corr):
        if c > 0.9:
            n_high[np.flatnonzero(good)[a]] += 1
            n_high[np.flatnonzero(good)[b]] += 1
    per_neuron['n_neighbours_corr_gt_0.9'] = n_high

    pn = per_neuron
    summary = pd.Series(dict(
        n_volumes=n_t, n_labels=len(pn),
        n_presence_ge_0_9=int((pn.presence >= 0.9).sum()), median_presence=pn.presence.median(),
        median_mask_size_vox=pn.mean_size_vox.median(), median_footprint_vox=pn.footprint_vox.median(),
        median_centroid_wander_um=pn.centroid_wander_um.median(),
        frac_centroid_wander_gt_2um=float((pn.centroid_wander_um > 2).mean()),
        median_jump_frac=pn.jump_frac.median(), mean_jump_frac=pn.jump_frac.mean(),
        median_rel_noise=pn.rel_noise.median(), median_snr=pn.snr.median(),
        median_voxel_corr=pn.voxel_corr.median(), p10_voxel_corr=pn.voxel_corr.quantile(0.1),
        median_iou_odd_even=pn.iou_odd_even.median(), median_iou_halves=pn.iou_halves.median(),
        n_adjacent_pairs=len(adj_corr),
        frac_adjacent_corr_gt_0_9=float((adj_corr > 0.9).mean()) if len(adj_corr) else np.nan,
        median_adjacent_corr=float(np.nanmedian(adj_corr)) if len(adj_corr) else np.nan,
        median_distant_corr=float(np.nanmedian(far)) if len(far) else np.nan,
        background=bg,
        **coverage,
    ))

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out_dir / 'summary.csv', header=False)
        per_neuron.to_csv(out_dir / 'per_neuron.csv')
        F.to_csv(out_dir / 'traces_raw_minus_background.csv')
        for k, v in images.items():
            np.save(out_dir / f'image_{k}.npy', v.astype(np.float32))
        if save_window_means:
            np.save(out_dir / 'window_means.npy', window_means.astype(np.float16))
    return summary, per_neuron, images


def proxy_inputs_from_project(project_path, masks='reindexed', start=None, end=None, channel=None, **kwargs) -> ProxyInputs:
    """
    masks: 'reindexed' (4-traces/reindexed_masks), a path to a label-video zarr, or a path to a .npy static volume.
    channel: 'red' / 'green'; default is the channel the project segments on.
    """
    from wbfm.utils.projects.finished_project_data import ProjectData
    project_path = Path(project_path)
    if project_path.is_dir():
        project_path = project_path / 'project_config.yaml'
    p = ProjectData.load_final_project_data(project_path)
    cfg = p.project_config
    if channel is None:
        on_green = cfg.config.get('dataset_params', {}).get('segment_and_track_on_green_channel', False)
        channel = 'green' if on_green else 'red'
        segment_params = cfg.get_segmentation_config().config.get('segmentation_params') or {}
        if segment_params.get('sum_red_and_green_channels', False) and channel == 'red':
            logging.warning("This project segments on the sum of red and green; scoring only the red channel. "
                            "Pass channel='green' to score the green channel")
    video_fname = cfg.get_preprocessing_class(do_background_subtraction=False).get_path_to_preprocessed_data(
        red_not_green=(channel == 'red'))
    video_fname = str(Path(cfg.project_dir) / video_fname) if not Path(video_fname).is_absolute() else video_fname
    if masks == 'reindexed':
        masks = cfg.get_traces_config().resolve_relative_path_from_config('reindexed_masks')
    elif str(masks).endswith('.npy'):
        masks = np.load(masks)
    units = cfg.config.get('physical_units', {})
    um = (units.get('zimmer_um_per_pixel_z', 1.5), units.get('zimmer_fluroscence_um_per_pixel_xy', 0.325),
          units.get('zimmer_fluroscence_um_per_pixel_xy', 0.325))
    project_start = cfg.start_volume or 0
    if start is None:
        start = project_start
    if end is None:
        count = cfg.num_frames
        if count is not None:
            end = project_start + count
    return ProxyInputs(video_fname=video_fname, masks=masks, start=start, end=end, um_per_px_zyx=um,
                       extra=dict(project=str(project_path), channel=channel), **kwargs)
