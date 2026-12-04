"""
Reference segmentation in segments: the recording is cut into segments of fixed length (in volumes; neighbouring
segments overlap by a few volumes), each segment gets its own motion model, reference, StarDist masks and propagation
(run_reference_segmentation), and the masks of neighbouring segments are linked by their voxel overlap in the shared
volumes. The result has the same form as a single run (one label video, final tracks) plus tracklets that are split at
every segment boundary, so a human checks and corrects the links in the tracklet GUI.

Why (2026-12-03, docs/plan_immobilized_segmentation.md): with one reference for a 15-20 min recording, many masks
drift off their neurons late in the recording (the worm slowly deforms, and the bleaching-weighted mean has the early
shape). On the last quarter of two such recordings, a reference of that quarter alone placed 149 / 217 masks per volume
well and 1 / 3 badly, against 59 / 143 well and 41 / 40 badly with the full-recording reference.

Linking: in the overlap volumes both segments place all their masks (moved by their propagation shifts, also where
the quality gate leaves a mask out of the label video: the gate decides whether a neuron is measured, not which
neuron it is). For each pair (mask of segment k, mask of segment k + 1) the IoU of their voxels, summed over the
overlap volumes; one-to-one assignment (Hungarian) on the IoU, pairs with IoU >= min_iou are the same neuron. A mask
without a link starts a new neuron. Long overlaps are subsampled to at most link_volumes evenly spaced volumes.

Overlapping, middle-anchored segments (anchor='middle', motion_model='flow'; e.g. segment_volumes 150 and overlap
150: runs of 300 volumes every 150): each run's reference frame is its middle window (flows chained forward and
backward from there), so the chained drift at any volume is that of at most ~half a run, and the linking sees both
segments half-way through their chains over the whole shared half (instead of the previous segment at the end of its
chain against the next one at its reference). The stitched output takes every volume from the run whose middle is
nearest (switch half-way between the middles), not from the core.

Saved in out_dir: segment_XX/ (the outputs of run_reference_segmentation for each segment), segments.npz (bounds,
links, global neuron of every mask), tracks_stitched.h5 (the final tracks).
"""
import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore


def segment_bounds(start: int, end: int, segment_volumes: int = 300, overlap: int = 10) -> List[Tuple[int, int, int, int]]:
    """
    Segments of [start, end): (core_start, core_end, run_start, run_end) each. The cores tile [start, end) in pieces of
    segment_volumes (the last one also takes a remainder shorter than half a segment); each segment is run on its core
    plus `overlap` volumes of the next core (so neighbouring segments share `overlap` volumes for the linking).
    """
    edges = list(range(start, end, segment_volumes)) + [end]
    if len(edges) > 2 and edges[-1] - edges[-2] < segment_volumes / 2:
        edges.pop(-2)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        out.append((a, b, a, min(b + overlap, end)))
    return out


def overlap_iou(masks_a, masks_b, volumes) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    IoU between every label of label video masks_a and every label of masks_b, voxels summed over `volumes`.
    Returns (labels_a, labels_b, iou (len(labels_a), len(labels_b))).
    """
    inter, size_a, size_b = {}, {}, {}
    for t in volumes:
        a = np.asarray(masks_a[t]).ravel().astype(np.int64)
        b = np.asarray(masks_b[t]).ravel().astype(np.int64)
        for lab, n in zip(*np.unique(a[a > 0], return_counts=True)):
            size_a[lab] = size_a.get(lab, 0) + n
        for lab, n in zip(*np.unique(b[b > 0], return_counts=True)):
            size_b[lab] = size_b.get(lab, 0) + n
        both = (a > 0) & (b > 0)
        if both.any():
            pairs, n = np.unique(a[both] * 65536 + b[both], return_counts=True)
            for p, c in zip(pairs, n):
                inter[(p // 65536, p % 65536)] = inter.get((p // 65536, p % 65536), 0) + c
    la, lb = np.array(sorted(size_a)), np.array(sorted(size_b))
    ia, ib = {v: i for i, v in enumerate(la)}, {v: i for i, v in enumerate(lb)}
    iou = np.zeros((len(la), len(lb)))
    for (x, y), c in inter.items():
        iou[ia[x], ib[y]] = c / (size_a[x] + size_b[y] - c)
    return la, lb, iou


def ungated_masks(seg_dir, volumes, shape) -> dict:
    """
    Label volumes (in memory) of a segment's reference masks at the given absolute volumes, every mask moved by its
    propagation shift (xy, and z if saved) whether or not the gate keeps it; where masks overlap, the later label wins.
    """
    from skimage.measure import regionprops
    from wbfm.utils.segmentation.util.utils_reference_segmentation import _moved_voxels
    seg_dir = Path(seg_dir)
    ms = np.load(seg_dir / 'mask_shifts.npz')
    t0 = int(np.load(seg_dir / 'motion.npz')['start'])
    props = {p.label: p.coords for p in regionprops(np.load(seg_dir / 'masks_ref.npy'))}
    shifts, labels = ms['shifts'], ms['labels']
    shifts_z = ms['shifts_z'] if 'shifts_z' in ms.files else None
    out = {}
    for t in volumes:
        v = np.zeros(int(np.prod(shape)), dtype=np.uint16)
        i = t - t0
        for m, lab in enumerate(labels):
            s = shifts[i, m]
            if np.isnan(s[0]):
                continue
            dz = 0 if shifts_z is None or np.isnan(shifts_z[i, m]) else int(round(shifts_z[i, m]))
            v[_moved_voxels(props[int(lab)], s, dz, shape)] = lab
        out[t] = v.reshape(shape)
    return out


def link_volume_subset(volumes, max_volumes: Optional[int] = 30) -> list:
    """At most max_volumes evenly spaced volumes of `volumes` (all of them if None or fewer)."""
    volumes = list(volumes)
    if not max_volumes or len(volumes) <= max_volumes:
        return volumes
    idx = np.unique(np.round(np.linspace(0, len(volumes) - 1, int(max_volumes))).astype(int))
    return [volumes[i] for i in idx]


def stitch_ranges(bounds, anchor: str = 'start') -> List[Tuple[int, int]]:
    """
    Volumes [a, b) taken from each segment in the stitched output: its core ('start' anchor), or, for middle-anchored
    runs, the volumes nearer to its run middle than to the neighbours' (switch half-way between the middles, kept
    inside both runs).
    """
    if anchor != 'middle':
        return [(int(b[0]), int(b[1])) for b in bounds]
    mids = [(b[2] + b[3]) / 2 for b in bounds]
    cuts = [int(bounds[0][0])]
    for k in range(1, len(bounds)):
        c = int(round((mids[k - 1] + mids[k]) / 2))
        c = int(np.clip(c, bounds[k][2], bounds[k - 1][3]))
        cuts.append(max(c, cuts[-1]))
    cuts.append(int(bounds[-1][1]))
    return list(zip(cuts[:-1], cuts[1:]))


def link_masks(la, lb, iou, min_iou: float = 0.3):
    """One-to-one links (label_a, label_b, iou) with iou >= min_iou, maximizing the summed IoU."""
    from scipy.optimize import linear_sum_assignment
    if iou.size == 0:
        return []
    r, c = linear_sum_assignment(-iou)
    return [(int(la[i]), int(lb[j]), float(iou[i, j])) for i, j in zip(r, c) if iou[i, j] >= min_iou]


def _relabel_chunk(args):
    seg_masks_fname, out_fname, t0, t1, lut = args
    import zarr
    src = zarr_reader_folder_or_zipstore(seg_masks_fname)
    dst = zarr.open(out_fname, mode='r+')
    for t in range(t0, t1):
        v = np.asarray(src[t])
        dst[t] = lut[np.minimum(v, len(lut) - 1)]
    return t0


def run_reference_segmentation_in_segments(video_fname: str, start: int, end: int, out_dir, n_total: Optional[int] = None,
                                           segment_volumes: int = 300, overlap: int = 10, min_iou: float = 0.3,
                                           masks_out_fname: Optional[str] = None,
                                           tracks_out_fname: Optional[str] = None, n_workers: int = 12,
                                           link_volumes: Optional[int] = 30, link_reid: Optional[List[str]] = None,
                                           reid_kwargs: Optional[dict] = None, **kwargs):
    """
    See the module docstring. kwargs go to run_reference_segmentation (e.g. max_objects, track_z, motion_model,
    anchor). link_volumes: at most this many (evenly spaced) overlap volumes are used for the IoU.
    link_reid: re-ID methods ('superglue', 'barlow') that check / complete the IoU links
    (utils_reference_segmentation_reid.reid_links_between_segments; reid_kwargs go there); None: IoU only.
    Returns (masks_out_fname, tracks DataFrame).
    """
    import zarr
    from concurrent.futures import ProcessPoolExecutor
    from wbfm.utils.segmentation.util.utils_reference_segmentation import run_reference_segmentation
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_total = end if n_total is None else n_total
    bounds = segment_bounds(start, end, segment_volumes, overlap)
    anchor = kwargs.get('anchor', 'start')
    ranges = stitch_ranges(bounds, anchor)
    logging.info(f"Reference segmentation in {len(bounds)} segments: {[(b[0], b[1]) for b in bounds]}")

    seg_dirs, seg_masks, seg_tracks = [], [], []
    for k, (ca, cb, ra, rb) in enumerate(bounds):
        d = out_dir / f'segment_{k:02d}'
        if not (d / 'tracks.h5').exists():
            run_reference_segmentation(video_fname, ra, rb, d, n_total=n_total, n_workers=n_workers,
                                       masks_out_fname=str(d / 'masks.zarr'), tracks_out_fname=str(d / 'tracks.h5'),
                                       **kwargs)
        seg_dirs.append(d)
        seg_masks.append(str(d / 'masks.zarr'))
        seg_tracks.append(pd.read_hdf(d / 'tracks.h5'))

    # Links between neighbouring segments, and a global neuron for every (segment, label)
    labels_of = [np.load(d / 'mask_shifts.npz')['labels'] for d in seg_dirs]
    global_of = [np.zeros(int(lab.max()) + 1 if len(lab) else 1, dtype=np.int64) for lab in labels_of]
    n_global = 0
    for lab in labels_of[0]:
        n_global += 1
        global_of[0][lab] = n_global
    links_all = []
    reid_info = {}
    for k in range(1, len(bounds)):
        # the overlap volumes: start of run k .. end of run k-1
        shared = link_volume_subset(range(bounds[k][2], bounds[k - 1][3]), link_volumes)
        vol_shape = np.load(seg_dirs[k] / 'masks_ref.npy', mmap_mode='r').shape
        la, lb, iou = overlap_iou(ungated_masks(seg_dirs[k - 1], shared, vol_shape),
                                  ungated_masks(seg_dirs[k], shared, vol_shape), shared)
        links = link_masks(la, lb, iou, min_iou)
        if link_reid:
            from wbfm.utils.segmentation.util.utils_reference_segmentation_reid import reid_links_between_segments
            links, source, flagged, _ = reid_links_between_segments(
                seg_dirs[k - 1], seg_dirs[k], zarr_reader_folder_or_zipstore(video_fname), links,
                methods=list(link_reid), **(reid_kwargs or {}))
            codes = {'iou': 0, 'reid': 1, 'reid_override': 2}
            reid_info[f'link_source_{k:02d}'] = np.array([(a, codes[source[a]]) for a, _, _ in links],
                                                         dtype=np.int64).reshape(-1, 2)
            reid_info[f'link_flagged_{k:02d}'] = np.array(sorted(flagged), dtype=np.int64)
        links_all.append(np.array(links, dtype=float).reshape(-1, 3))
        linked = {b: a for a, b, _ in links}
        for lab in labels_of[k]:
            if lab in linked and global_of[k - 1][linked[lab]] > 0:
                global_of[k][lab] = global_of[k - 1][linked[lab]]
            else:
                n_global += 1
                global_of[k][lab] = n_global
        logging.info(f"Segments {k - 1} -> {k}: {len(links)} of {len(labels_of[k])} masks linked "
                     f"(median IoU {np.median([l[2] for l in links]) if links else 0:.2f}); "
                     f"{len(labels_of[k]) - len(links)} new neurons")

    # One label video in global labels: each volume from the segment whose core contains it (or, middle-anchored,
    # whose run middle is nearest)
    if masks_out_fname is None:
        masks_out_fname = str(out_dir / 'masks_stitched.zarr')
    shape = zarr_reader_folder_or_zipstore(seg_masks[0]).shape
    zarr.open(masks_out_fname, mode='w', shape=(n_total,) + tuple(shape[1:]), chunks=(1,) + tuple(shape[1:]),
              dtype=np.uint16)
    args = []
    for k, (ca, cb) in enumerate(ranges):
        lut = global_of[k].astype(np.uint16)
        args += [(seg_masks[k], masks_out_fname, t, min(t + 25, cb), lut) for t in range(ca, cb, 25)]
    with ProcessPoolExecutor(n_workers) as ex:
        list(ex.map(_relabel_chunk, args))

    # Final tracks in global neurons (neuron_XXXX = global label, padded to the number of neurons)
    width = max(3, len(str(n_global)))
    cols, blocks = None, {}
    index = np.arange(n_total)
    data = {}
    for k, (ca, cb) in enumerate(ranges):
        df = seg_tracks[k]
        for m, lab in enumerate(labels_of[k]):
            g = int(global_of[k][lab])
            name = f"neuron_{g:0{width}d}"
            src = df[f"neuron_{m + 1:03d}"]
            for c in src.columns:
                key = (name, c)
                if key not in data:
                    data[key] = np.full(n_total, np.nan)
                v = src[c].to_numpy(dtype=float)[ca:cb]
                if c == 'raw_segmentation_id':
                    v = np.where(np.isnan(v), np.nan, float(g))
                data[key][ca:cb] = v
    df_tracks = pd.DataFrame(data, index=index)
    df_tracks.columns = pd.MultiIndex.from_tuples(df_tracks.columns, names=[None, 'coords'])
    df_tracks = df_tracks.sort_index(axis=1, level=0, sort_remaining=False)
    df_tracks.to_hdf(out_dir / 'tracks_stitched.h5', key='df_with_missing')
    if tracks_out_fname is not None:
        Path(tracks_out_fname).parent.mkdir(parents=True, exist_ok=True)
        df_tracks.to_hdf(tracks_out_fname, key='df_with_missing')

    np.savez(out_dir / 'segments.npz', bounds=np.array(bounds), ranges=np.array(ranges), anchor=anchor,
             n_global=n_global, min_iou=min_iou,
             **{f'global_of_{k:02d}': g for k, g in enumerate(global_of)},
             **{f'links_{k:02d}': l for k, l in enumerate(links_all, start=1)}, **reid_info)
    logging.info(f"{n_global} neurons over {len(bounds)} segments")
    return masks_out_fname, df_tracks


def segment_split_volumes(refseg_dir) -> Optional[dict]:
    """
    For write_reference_tracklets_using_config: neuron name -> volumes where a new tracklet starts (every segment
    boundary), if refseg_dir holds a segment-wise run; else None.
    """
    f = Path(refseg_dir) / 'segments.npz'
    if not f.exists():
        return None
    s = np.load(f)
    cuts = [int(r[0]) for r in (s['ranges'] if 'ranges' in s.files else s['bounds'])[1:]]
    n_global = int(s['n_global'])
    width = max(3, len(str(n_global)))
    return {f"neuron_{g:0{width}d}": cuts for g in range(1, n_global + 1)}
