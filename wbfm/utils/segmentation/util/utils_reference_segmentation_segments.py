"""
Reference segmentation in segments: the recording is cut into segments of fixed length (in volumes; each run is its
segment plus `overlap` volumes of the next), each segment gets its own motion model, reference, StarDist masks and propagation
(run_reference_segmentation), and the masks of neighbouring segments are linked by their voxel overlap in the shared
volumes. The result has the same form as a single run (one label video, final tracks) plus tracklets that are split at
every segment boundary, so a human checks and corrects the links in the tracklet GUI.

Why (2026-12-03): with one reference for a 15-20 min recording, many masks
drift off their neurons late in the recording (the worm slowly deforms, and the bleaching-weighted mean has the early
shape). On the last quarter of two such recordings, a reference of that quarter alone placed 149 / 217 masks per volume
well and 1 / 3 badly, against 59 / 143 well and 41 / 40 badly with the full-recording reference.

Linking uses the mean voxel IoU of each pair over the overlap volumes where both masks pass their gates. Each mask
retains its own voxel footprint even if another mask moves onto it. Pairs with enough evidence and IoU >= min_iou
participate in the one-to-one assignment (Hungarian). A mask without a link starts a new neuron. Long overlaps are
subsampled to at most link_volumes evenly spaced volumes.

Overlapping, middle-anchored segments (anchor='middle', motion_model='flow'; e.g. segment_volumes 150 and overlap
150: runs of 300 volumes every 150): each run's reference frame is its middle window (flows chained forward and
backward from there), so the chained drift at any volume is that of at most ~half a run, and the linking sees both
segments half-way through their chains over the whole shared half (instead of the previous segment at the end of its
chain against the next one at its reference). The stitched output takes every volume from the run whose middle is
nearest (switch half-way between the middles), not from the core.

Shared mask shapes: after linking, every global neuron gets one mask shape (the median-sized of its segments' masks)
in all segments, centred on each segment's own mask, and every run is propagated again with these shapes over its
whole run (shared_mask_shapes, propagate_shared_masks). Each segment's StarDist masks differ in size and shape (the
references differ in activity and deformation), and the traces stepped where the output switched segments. The traces
step crossfades the two runs that cover a volume (blend_segment_traces).
Where a run places a neuron's shape (segment_shared_centre): 'chain' carries the placement over from the
previous run at the switch volume, accepted within (1, 1, 1) of the run's own mask on integer centres; sub-plane
offsets random-walk from run to run, so the two runs of a crossfade can put a neuron ~1 plane apart (all 40 final
projects, 2026-12-07: 6.5% of the neuron x boundary pairs >= 1 plane apart, more the later the boundary; against the
image, the shared placement was the wrong one). 'own' centres the shape on each run's own
mask (its centroid within half a plane / pixel of the own mask centroid), 'chain_tight' (default) chains only within 0.75
planes of the own mask. Steps 1 + 4 on 4 final projects (2026-12-08): placement >= 1 plane from the consensus of both
runs' own masks (a different measure from the between-run 6.5% above) 18.4% ('chain') / 2.5% ('own') / 3.2%
('chain_tight') of the neuron x boundary pairs; see shared_mask_shapes. The linking is computed before and does not
depend on it.

Saved in out_dir: segment_XX/ (the outputs of run_reference_segmentation for each segment, without its own label
video; masks_shared.zarr.zip: the run's label video with the shared shapes), segments.npz (bounds, links, global neuron
of every mask), tracks_stitched.h5 (the final tracks).

The "Why" notes cite experiment scripts as flow_tests/...: these are in the git history under
experiments/immobilized_segmentation/ (commit ea3edca3, removed again in the next commit).
"""
import os
import logging
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from wbfm.utils.external.utils_zarr import (
    SummedZarrVideos, ZarrVideoSource, resolve_zarr_path, zarr_reader_folder_or_zipstore, zip_raw_data_zarr,
)
from wbfm.utils.general.utils_filenames import atomic_output_path
from wbfm.utils.segmentation.util.utils_reference_segmentation import (
    load_reference_labels, reference_labels_path, reference_stardist_kwargs, save_reference_labels, StageTimer,
    window_centers,
)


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
    props = {p.label: p.coords for p in regionprops(load_reference_labels(seg_dir / 'masks_ref'))}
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


MIN_LINK_VOLUMES = 3


def _gated_voxel_sets(seg_dir, volumes, shape):
    """Local labels, their gates, and an iterator of per-mask flat voxel indices in each sampled volume."""
    from skimage.measure import regionprops
    from wbfm.utils.segmentation.util.utils_reference_segmentation import _moved_voxels
    seg_dir = Path(seg_dir)
    with np.load(seg_dir / 'motion.npz') as motion:
        indices = np.asarray(volumes, dtype=int) - int(motion['start'])
    with np.load(seg_dir / 'mask_shifts.npz') as ms:
        labels = ms['labels'].astype(int)
        ok = ms['ok'][indices]
        shifts = ms['shifts'][indices]
        dz = ms['shifts_z'][indices] if 'shifts_z' in ms else np.zeros(ok.shape)
    props = {p.label: p.coords for p in regionprops(load_reference_labels(seg_dir / 'masks_ref'))}
    coords = [props[lab] for lab in labels]
    empty = np.empty(0, dtype=np.intp)

    def frames():
        for i in range(len(indices)):
            yield [_moved_voxels(c, shifts[i, m], int(round(np.nan_to_num(dz[i, m]))), shape)
                   if ok[i, m] else empty for m, c in enumerate(coords)]

    return labels, ok, frames()


def gated_overlap_iou(seg_dir_a, seg_dir_b, volumes, shape, min_volumes: int = MIN_LINK_VOLUMES):
    """
    IoU between the masks of two segment runs (ungated_masks), per pair only over the volumes where both masks pass
    their run's gate (mask_shifts.npz 'ok'): the mean of the per-volume IoU there (0 in those
    volumes where they do not overlap); pairs with fewer than min_volumes such volumes get 0. Volumes where one run
    has lost the neuron (e.g. during a fast move, L24 worm6 at volume ~675, 2026-12-04) then do not dilute the IoU of
    a pair that matches everywhere else (that boundary: 99 -> 110 links, no link changed partner).
    Returns (labels_a, labels_b, iou).
    """
    from scipy.sparse import csr_matrix
    volumes = list(volumes)
    la, oka, frames_a = _gated_voxel_sets(seg_dir_a, volumes, shape)
    lb, okb, frames_b = _gated_voxel_sets(seg_dir_b, volumes, shape)
    iou_sum = np.zeros((len(la), len(lb)))
    if not iou_sum.size:
        return la, lb, iou_sum
    for a, b in zip(frames_a, frames_b):
        sizes = np.array([len(idx) for idx in a + b])
        pointers = np.r_[0, sizes.cumsum()]
        if pointers[len(a)] == 0 or pointers[-1] == pointers[len(a)]:
            continue
        # A row per mask and a column per occupied voxel. Shared voxels belong to every mask that claims them,
        # so each intersection is independent of unrelated low-quality masks and of label/drawing order.
        occupied, columns = np.unique(np.concatenate(a + b), return_inverse=True)
        matrix = csr_matrix((np.ones(len(columns), dtype=np.int32), columns, pointers),
                            shape=(len(sizes), len(occupied)))
        counts = (matrix[:len(a)] @ matrix[len(a):].T).tocoo()
        union = sizes[counts.row] + sizes[len(a) + counts.col] - counts.data
        iou_sum[counts.row, counts.col] += counts.data / union
    n_both = oka.T.astype(np.int64) @ okb.astype(np.int64)
    iou = np.where(n_both >= min_volumes, iou_sum / np.maximum(n_both, 1), 0.0)
    return la, lb, iou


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
    eligible = (iou > 0) & (iou >= min_iou)
    r, c = linear_sum_assignment(-np.where(eligible, iou, 0.0))
    return [(int(la[i]), int(lb[j]), float(iou[i, j])) for i, j in zip(r, c) if eligible[i, j]]


# how shared_mask_shapes places a neuron's shared shape in each segment (see there)
SHARED_CENTRE_MODES = ('chain', 'own', 'chain_tight')
DEFAULT_SHARED_CENTRE = 'chain_tight'
DEFAULT_SHARED_CENTRE_TOL = 0.75


class _GapFootprint:
    """Corresponding template voxels at each placement of a proposed gap link."""

    def __init__(self, size):
        self.source_size = size
        self.placements = {}

    def restrict(self, refs, shapes):
        """Install the common rows, or return the first run where fewer than half remain."""
        common = None
        for k, (lab, coords) in sorted(self.placements.items()):
            inside = np.all((coords >= 0) & (coords < refs[k].shape), axis=1)
            valid = np.zeros(len(coords), dtype=bool)
            valid[inside] = refs[k][tuple(coords[inside].T)] == lab
            common = valid if common is None else common & valid
            if 2 * common.sum() < self.source_size:
                return k

        for k, (lab, coords) in self.placements.items():
            previous = shapes[k][lab]
            owned = previous[refs[k][tuple(previous.T)] == lab]
            refs[k][tuple(owned.T)] = 0
            kept = coords[common]
            refs[k][tuple(kept.T)] = lab
            shapes[k][lab] = kept
            self.placements[k] = (lab, kept)
        return None


def _restrict_gap_footprints(footprints, refs, shapes):
    rejected = {}
    for g, footprint in footprints.items():
        run = footprint.restrict(refs, shapes)
        if run is not None:
            rejected[g] = run
    return rejected


def _split_gap_link(global_of, original_of, group, failed_run, logger):
    """Split at a gap boundary, keeping ordinary links on each side and other compatible gap links."""
    later = [(k, int(original[lab])) for k, (current, original) in enumerate(zip(global_of, original_of))
             for lab in np.flatnonzero(current == group) if original[lab] != group]
    # If a carry in a missing run fails, split before the next detection.
    right = next((g for k, g in later if k >= failed_run), later[-1][1])
    start = next(k for k, g in later if g == right)
    for current in global_of[start:]:
        current[current == group] = right
    logger.warning(f"Rejected gap link to run {start + 1} for identity {group}: "
                   f"less than half the template is common through run {failed_run + 1}")


def shared_mask_shapes(refs: List[np.ndarray], labels_of: List[np.ndarray], global_of: List[np.ndarray],
                       switch_shifts: Optional[list] = None, max_dev: Tuple[int, int, int] = (1, 1, 1),
                       contact_gap: bool = False, return_shapes: bool = False, max_gap_loss: float = 0.5,
                       cut_overlaps_all_segments: bool = False, centre: str = DEFAULT_SHARED_CENTRE,
                       centre_tol: float = DEFAULT_SHARED_CENTRE_TOL, gap_footprints=None):
    """
    Reference masks of every segment with one shape per global neuron: each segment's StarDist mask of a neuron is
    replaced by the neuron's shared shape (the mask with the median size among the segments the neuron is linked
    through). Different segments segment different references, so without this a neuron's mask changes size and shape
    where the stitched output switches segments, and the traces step there (worm1 / worm12 flow overlapping runs,
    2026-12-04: median 4-5% of the summed intensity, p90 14-19%, against < 1% elsewhere).

    Placement in segment k: by default centred on the segment's own mask (rounded centroid, z included). With
    switch_shifts, a neuron that segment k - 1 also has is placed so that at the switch volume both segments put it on
    the same voxels (its position in k - 1's reference + k - 1's rounded shift there - k's rounded shift there), as
    long as that is within max_dev (z, y, x) of the own-mask placement; otherwise (or without shifts at the switch)
    on the own mask, which bounds how far the chained placement can wander from each segment's segmentation. Without
    this, the own-mask centroids of two segments differ by ~0.5 px and up to a plane, so the masks jumped at the
    switches (worm12: 15% of neurons changed plane, 65% their voxel count).
    centre: how a shape is placed in each segment (SHARED_CENTRE_MODES).
    - 'chain' (original placement): as above; the own-mask placement is the rounded own centroid, and the chained
      placement is accepted within max_dev of it, an integer check that ignores the shape's own sub-plane offset
      (its source centroid - the rounded one). The placement is chained from the previous segment's placement, so
      offsets of up to ~1 plane random-walk from run to run until one run refuses the chain, and then stay for that
      whole run. All 40 final projects (2026-12-07): 6.5% of the neuron x boundary pairs have a median |dz| >= 1
      plane between neighbouring runs (10.6% with step 4's rounded z), more the later the boundary; against the
      image the shared placement was the wrong one (median 1.14 planes from the best-matching plane, patch
      correlation 0.87 against 0.96 there).
    - 'own': no chaining; every segment places the shape so that its centroid (incl. the sub-plane offset) is
      nearest the segment's own mask centroid (within 0.5 px / plane on every axis, for the placed shape before
      cut_overlaps_all_segments cuts voxels from it, which can move its centroid). Offline prototype on 4
      recordings: placement >= 1 plane from the consensus of both runs' own masks 17.3% ('chain') -> 4.0%; end to
      end see below. Cost: about 1 in 3 neuron x
      boundary pairs sits on neighbouring planes in the two runs (the rounding; each within ~0.5 plane of the
      neuron), which the traces' crossfade turns into a ramp, and the stitched label video switches plane there.
    - 'chain_tight': the chained placement is accepted only if the chained shape centroid (incl. its sub-plane
      offset) is within centre_tol planes in z of the own mask centroid (and within max_dev in y, x of the 'own'
      placement; the z component of max_dev is not used, centre_tol replaces it), otherwise the 'own' placement
      (offline prototype, 4 recordings, centre_tol 0.75: 4.8%).
    End to end, steps 1 + 4 on 4 final projects (2026-12-08, flow_tests/shared_centre; chain / own / chain_tight): placement
    >= 1 plane from the consensus of both runs' own masks 18.4 / 2.5 / 3.2% of the neuron x boundary pairs, image
    patch correlation at the placement 0.911 / 0.950 / 0.935; red steps > 5% unchanged (0.78%); the two runs in
    neighbouring planes (step 4's rounded z) 14.7 / 31.2 / 25.8%, and their red sums > 5% apart in the crossfade
    13.5 / 18.5 / 16.2% (slow ramps instead of hidden misplacements). Where the runs' own masks disagree by >= 1
    plane, the level difference moves to another boundary rather than going away. Traces vs 'chain': high-passed
    green correlation median 0.977 / 0.982; changed neurons were mostly dimmer under 'chain' (off the neuron).
    Step 4's subpixel_z with 'own' made the crossfade agreement worse (22.5% > 5% apart).
    switch_shifts[k] (k >= 1): (shifts of segment k - 1, shifts of segment k) at the switch volume, each a dict
    label -> (dz, dy, dx) rounded as in the propagation (labels absent: no shift there); switch_shifts[0] unused.

    Voxels claimed by several shapes go to none of them (not to the neuron whose own mask holds them: the own masks
    differ between segments, so the voxel counts changed at the switches); a neuron that keeps fewer than half of its
    shared shape gets its own mask back (in voxels no other neuron holds). Every label of a segment stays present.
    contact_gap: first remove the contact voxels of every segment's own masks (remove_contact_voxels), so every shared
    shape carries the gap of its source layout, and no gap is computed per segment afterwards: the two runs of a
    switch map their references onto the volume with slightly different deformations, so neighbours sit +-1 px
    differently in the two references, and a gap (or conflict) computed in each reference took different voxels
    (worm1, 2026-12-04: voxel count of linked neurons > 5% different at the switches 25% with a gap per segment,
    8% with the gap at the source).
    cut_overlaps_all_segments: cut from every shared shape the voxels it shares with another shape in any segment's
    layout (unless that is more than max_gap_loss of the shape), so the conflict rule takes the same voxels in every
    segment: with
    conflicts resolved per segment, a neuron's voxel count changed at the switches for ~45% of the linked neurons
    (worm13), because each segment's layout makes different shapes overlap.
    refs: masks_ref of each segment; labels_of[k]: its labels; global_of[k][label]: global neuron of each label.
    Returns the new masks (one per segment) and the number of neurons placed by continuity / by their own mask.
    gap_footprints: record the unclipped placements of proposed gap-linked identities for the common-footprint check.
    return_shapes: also return (second) the full placed shape of every label in every segment (dict label -> voxel
    coords, inside the volume), before any conflict rule (used to carry neurons into other runs, carry_unlinked_masks).
    """
    from skimage.measure import regionprops
    if contact_gap:
        from wbfm.utils.segmentation.util.utils_reference_segmentation import remove_contact_voxels
        refs = [remove_contact_voxels(r) for r in refs]
    props = [{p.label: p for p in regionprops(r)} for r in refs]
    cand = {}
    for k, labs in enumerate(labels_of):
        for lab in labs:
            p = props[k][int(lab)]
            cand.setdefault(int(global_of[k][lab]), []).append((p.area, k, int(lab)))
    if centre not in SHARED_CENTRE_MODES:
        raise ValueError(f"Unknown shared shape centre {centre!r}; one of {SHARED_CENTRE_MODES}")
    gap_footprints = {} if gap_footprints is None else gap_footprints
    shape_of, frac_of = {}, {}
    for g, c in cand.items():
        _, k, lab = sorted(c)[(len(c) - 1) // 2]
        p = props[k][lab]
        shape_of[g] = p.coords - np.round(p.centroid).astype(int)
        if g in gap_footprints:
            gap_footprints[g] = _GapFootprint(len(shape_of[g]))
        # the shape's sub-voxel offset: its centroid sits at (placement + frac_of)
        frac_of[g] = np.asarray(p.centroid) - np.round(p.centroid)
    # placement of every label in every segment (centre of its shape)
    centres = []
    n_chained, n_own = 0, 0
    centre_prev = {}    # global neuron -> (label, centre) in the previous segment
    chain = switch_shifts is not None and centre != 'own'
    for k, labs in enumerate(labels_of):
        centre_cur, cen_k = {}, {}
        for lab in labs:
            g = int(global_of[k][lab])
            own_centroid = np.asarray(props[k][int(lab)].centroid)
            if centre == 'chain':
                own = np.round(own_centroid).astype(int)
            else:   # the shape's centroid nearest the own mask's centroid
                own = np.round(own_centroid - frac_of[g]).astype(int)
            placement = own
            if chain and k > 0 and g in centre_prev:
                lab_prev, c_prev = centre_prev[g]
                s_prev, s_cur = switch_shifts[k][0].get(lab_prev), switch_shifts[k][1].get(int(lab))
                if s_prev is not None and s_cur is not None:
                    chained = c_prev + np.asarray(s_prev) - np.asarray(s_cur)
                    if centre == 'chain':
                        accept = np.all(np.abs(chained - own) <= np.asarray(max_dev))
                    else:
                        accept = np.all(np.abs(chained[1:] - own[1:]) <= np.asarray(max_dev)[1:]) and \
                            abs(chained[0] + frac_of[g][0] - own_centroid[0]) <= centre_tol
                    if accept:
                        placement = chained
            if placement is own:
                n_own += 1
            else:
                n_chained += 1
            centre_cur[g] = (int(lab), placement)
            cen_k[int(lab)] = placement
        centres.append(cen_k)
        centre_prev = centre_cur

    def placed(k):
        """flat indices (inside the volume) and shape-row indices of every label's shape in segment k"""
        shape = refs[k].shape
        idx, rows = {}, {}
        for lab in labels_of[k]:
            g = int(global_of[k][lab])
            c = shape_of[g] + centres[k][int(lab)]
            keep = np.all((c >= 0) & (c < np.array(shape)), axis=1)
            idx[int(lab)] = np.ravel_multi_index(tuple(c[keep].T), shape)
            rows[int(lab)] = np.flatnonzero(keep)
        return idx, rows

    gap_conflicts = {}
    if cut_overlaps_all_segments:
        # cut from each shape the voxels it shares with another shape in any segment's layout: the same shape
        # everywhere
        over = {g: np.zeros(len(sh), dtype=bool) for g, sh in shape_of.items() if g not in gap_footprints}
        for k, labs in enumerate(labels_of):
            idx, rows = placed(k)
            claims = np.zeros(refs[k].size, dtype=np.uint16)
            for ii in idx.values():
                claims[ii] += 1
            for lab, ii in idx.items():
                g = int(global_of[k][lab])
                overlap = claims[ii] > 1
                if g in gap_footprints:
                    # Count the original claims even if a larger neighbour can afford to give up these voxels.
                    gap_conflicts[k, lab] = ii[overlap]
                else:
                    over[g][rows[lab][overlap]] = True
        for g, overlap in over.items():
            if overlap.sum() <= max_gap_loss * len(shape_of[g]):
                shape_of[g] = shape_of[g][~overlap]

    out, full = [], []
    for k, labs in enumerate(labels_of):
        ref = refs[k]
        flat_ref = ref.ravel()
        idx, _ = placed(k)
        claims = np.zeros(ref.size, dtype=np.uint16)
        for ii in idx.values():
            claims[ii] += 1
        full.append({lab: np.stack(np.unravel_index(ii, ref.shape), axis=1) for lab, ii in idx.items()})
        new = np.zeros(ref.size, dtype=ref.dtype)
        for lab, ii in idx.items():
            new[ii[claims[ii] == 1]] = lab
            if (k, lab) in gap_conflicts:
                new[gap_conflicts[k, lab]] = 0
        for lab, ii in idx.items():
            g = int(global_of[k][lab])
            if g in gap_footprints:
                # A local fallback would change this neuron's measured shape across the gap.
                gap_footprints[g].placements[k] = (lab, shape_of[g] + centres[k][lab])
            elif (new[ii] == lab).sum() < 0.5 * len(shape_of[g]):
                new[ii[new[ii] == lab]] = 0
                own = np.flatnonzero(flat_ref == lab)
                free = own[new[own] == 0]
                new[free if len(free) else own] = lab
        out.append(new.reshape(ref.shape))
    if return_shapes:
        return out, full, (n_chained, n_own)
    return out, (n_chained, n_own)


def rounded_shifts_at(seg_dir, t: int) -> dict:
    """label -> (dz, dy, dx) of a segment's masks at absolute volume t, rounded as in the propagation (_moved_voxels);
    labels without a shift there (outside the run, NaN) are left out."""
    seg_dir = Path(seg_dir)
    ms = np.load(seg_dir / 'mask_shifts.npz', allow_pickle=True)
    i = t - int(np.load(seg_dir / 'motion.npz')['start'])
    if i < 0 or i >= ms['shifts'].shape[0]:
        return {}
    shifts_z = ms['shifts_z'] if 'shifts_z' in ms.files else None
    shifts_z = shifts_z if shifts_z is not None and shifts_z.ndim == 2 else None
    out = {}
    for m, lab in enumerate(ms['labels']):
        s = ms['shifts'][i, m]
        if np.isnan(s[0]):
            continue
        dz = 0 if shifts_z is None or np.isnan(shifts_z[i, m]) else int(round(shifts_z[i, m]))
        out[int(lab)] = (dz, int(round(s[0])), int(round(s[1])))
    return out


def propagate_shared_masks(seg_dir, masks_ref: np.ndarray, start: int, end: int, n_total: int, out_fname: str,
                           n_workers: int = 12, max_overlap_fraction: float = 0.5, min_kept_fraction: float = 0.5,
                           extra: Optional[dict] = None):
    """
    Propagate a segment's masks_ref with new shapes (shared_mask_shapes) over volumes [start, end) of its run, with
    the run's saved per-mask shifts and gate (mask_shifts.npz: the gate before the overlap check, which is redone for
    the new shapes). Writes the label video to out_fname; returns the tracks (as tracks_from_propagation).
    extra: masks added to the run after its own propagation (carried masks, carried_mask_motion): dict with labels
    (all larger than the run's own), and for the whole run shifts (n_t, n, 2), shifts_z (n_t, n), ok (n_t, n),
    quality (n_t, n); appended to the saved ones (masks_ref must contain these labels too).
    """
    from skimage.measure import regionprops
    from wbfm.utils.segmentation.util.utils_reference_segmentation import (propagate_masks_to_zarr,
                                                                          tracks_from_propagation)
    seg_dir = Path(seg_dir)
    ms = dict(np.load(seg_dir / 'mask_shifts.npz', allow_pickle=True))
    t0 = int(np.load(seg_dir / 'motion.npz')['start'])
    if extra is not None and len(extra['labels']):
        assert int(np.min(extra['labels'])) > int(np.max(ms['labels'])), "extra labels must follow the run's own"
        ms['labels'] = np.concatenate([ms['labels'], np.asarray(extra['labels'])])
        ms['shifts'] = np.concatenate([ms['shifts'], extra['shifts']], axis=1)
        ms['ok'] = np.concatenate([ms['ok'], extra['ok']], axis=1)
        ms['overlap'] = np.concatenate([ms['overlap'], np.zeros(extra['ok'].shape, dtype=bool)], axis=1)
        ms['quality'] = np.concatenate([ms['quality'], extra['quality']], axis=1)
        if 'shifts_z' in ms and ms['shifts_z'].ndim == 2:
            ms['shifts_z'] = np.concatenate([ms['shifts_z'], extra['shifts_z']], axis=1)
    labels = ms['labels']
    assert [p.label for p in regionprops(masks_ref)] == [int(l) for l in labels], "every label must stay present"
    sl = slice(start - t0, end - t0)
    shifts = ms['shifts'][sl]
    ok = (ms['ok'] | ms['overlap'])[sl]   # the overlap check only ever removed masks that the gate kept
    shifts_z = ms['shifts_z'] if 'shifts_z' in ms else None
    shifts_z = shifts_z[sl] if shifts_z is not None and shifts_z.ndim == 2 else None
    overlap, n_vox = propagate_masks_to_zarr(masks_ref, shifts, ok, out_fname, start, n_total, n_workers=n_workers,
                                             shifts_z=shifts_z, max_overlap_fraction=max_overlap_fraction,
                                             min_kept_fraction=min_kept_fraction)
    return tracks_from_propagation(masks_ref, labels, shifts, ok & ~overlap, ms['quality'][sl], start, n_total,
                                   shifts_z=shifts_z, n_voxels=n_vox)


class RunFlow:
    """
    A run's saved motion, to move masks the run did not segment itself (carried masks) as it moved its own: the window
    field (slab fields interpolated per plane, if the run has them) averaged over the mask's voxels, linear between
    window middles, plus the whole-field jump offset; z from the tile z shifts at the mask's xy centroid. From
    flow.npz (fields every 4th px, float16) and motion.npz. Applied to the run's own masks, the shifts come out within
    0.01-0.06 px (median; p90 0.03-0.24 px) of the saved ones (worm13, L24 worm6, dual 4_9 worm5; 2026-12-05).
    """

    def __init__(self, seg_dir):
        seg_dir = Path(seg_dir)
        mo = np.load(seg_dir / 'motion.npz')
        fl = np.load(seg_dir / 'flow.npz')
        self.start, self.end = int(mo['start']), int(mo['end'])
        self.offsets = mo['global_offsets']
        self.z_tiles, self.centers, self.active = mo['z_shifts'], mo['centers'], mo['active']
        self.z_support = mo['z_support'] if 'z_support' in mo else None
        self.vol_quality, self.vol_residual = mo['quality'], mo['residual']
        self.slab_flows = fl['slab_flows'] if fl['slab_flows'].size else None
        self.window_flows = fl['window_flows']
        self.step = int(fl['step'])
        self.slabs = [tuple(int(v) for v in s) for s in fl['slabs']]
        # Unversioned first passes used the nominal width even for a short last window.
        n_t = self.end - self.start if mo.get('motion_convention_version', 0) >= 1 else None
        self.wc = window_centers(fl['window_starts'], int(fl['window']), n_t)
        self.nz = load_reference_labels(seg_dir / 'masks_ref').shape[0]
        self._fields = {}

    def _field(self, w: int) -> np.ndarray:
        if w not in self._fields:
            from wbfm.utils.segmentation.util.utils_reference_segmentation_flow import plane_fields
            if len(self._fields) >= 8:
                self._fields.clear()
            if self.slab_flows is not None:
                f = plane_fields(self.slab_flows[w], self.slabs, self.nz)
            else:
                f = np.broadcast_to(self.window_flows[w].astype(np.float32)[None],
                                    (self.nz,) + self.window_flows.shape[1:])
            self._fields[w] = np.ascontiguousarray(np.moveaxis(f, 1, 0), dtype=np.float32)   # (2, z, y, x)
        return self._fields[w]

    def shifts(self, coords_list, volumes=None):
        """(shifts (n_v, n, 2) (y, x), shifts_z (n_v, n)) at the absolute volumes (default: the whole run) of masks given
        as voxel coords (z, y, x) in this run's reference."""
        from scipy import ndimage
        from wbfm.utils.segmentation.util.utils_reference_segmentation import z_shifts_at
        vols = np.arange(self.start, self.end) if volumes is None else np.asarray(volumes, dtype=int)
        i = vols - self.start
        n = len(coords_list)
        if n == 0 or len(i) == 0:
            return np.zeros((len(i), n, 2)), np.zeros((len(i), n), dtype=np.float32)
        if len(self.wc) > 1:
            w1 = np.clip(np.searchsorted(self.wc, i), 1, len(self.wc) - 1)
            w0 = w1 - 1
            a = np.clip((i - self.wc[w0]) / (self.wc[w1] - self.wc[w0]), 0, 1)
        else:
            w0 = w1 = np.zeros(len(i), dtype=int)
            a = np.zeros(len(i))
        idx = np.concatenate([np.full(len(c), m) for m, c in enumerate(coords_list)])
        allc = np.concatenate([np.asarray(c, dtype=np.float64).reshape(-1, 3) for c in coords_list])
        pts = [np.clip(np.round(allc[:, 0]), 0, self.nz - 1), allc[:, 1] / self.step, allc[:, 2] / self.step]
        cnt = np.maximum(np.bincount(idx, minlength=n), 1)
        ws = {}
        for w in np.unique(np.r_[w0, w1]):
            f = self._field(int(w))
            ws[int(w)] = np.stack([np.bincount(idx, weights=ndimage.map_coordinates(f[c], pts, order=1, mode='nearest'),
                                               minlength=n) / cnt for c in range(2)], -1)
        out = np.stack([(1 - aa) * ws[int(u)] + aa * ws[int(v)] for u, v, aa in zip(w0, w1, a)])
        out = out + self.offsets[i][:, None, :]
        cen = np.stack([np.bincount(idx, weights=allc[:, c], minlength=n) / cnt for c in (1, 2)], -1)
        return out, z_shifts_at(cen, self.z_tiles[i], self.centers)


def carry_hop(src: 'RunFlow', dst: 'RunFlow', coords_list, volumes, src_shifts=None, src_ok=None, n_iter: int = 2):
    """
    Displacement (n, 3) (dz, dy, dx) that moves masks from src's reference into dst's: in each volume, the mask's place
    by src (its reference coords + src's shift there) minus dst's shift at the predicted place (fixed point, n_iter
    iterations); the median over the volumes (where src_ok). src_shifts: (shifts (n_v, n, 2), shifts_z (n_v, n)) of the
    masks by src at the volumes (src's saved ones for its own masks); default: src.shifts (masks src did not segment).
    NaN rows for masks without a usable volume.
    """
    n = len(coords_list)
    if n == 0:
        return np.zeros((0, 3))
    s_xy, s_z = src.shifts(coords_list, volumes) if src_shifts is None else src_shifts
    ok = np.ones((len(volumes), n), dtype=bool) if src_ok is None else np.asarray(src_ok, dtype=bool).copy()
    ok &= ~np.isnan(s_xy[..., 0])
    est = np.full((len(volumes), n, 3), np.nan)
    for vi, t in enumerate(volumes):
        m = np.flatnonzero(ok[vi])
        if not len(m):
            continue
        s_src = np.c_[np.nan_to_num(s_z[vi, m]), s_xy[vi, m]]
        d = np.zeros((len(m), 3))
        for _ in range(n_iter):
            sxy, sz = dst.shifts([np.asarray(coords_list[j], dtype=np.float64) + d[q] for q, j in enumerate(m)], [t])
            d = s_src - np.c_[np.nan_to_num(sz[0]), sxy[0]]
        est[vi, m] = d
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.nanmedian(est, axis=0)


def _saved_shifts(seg_dir, labels, volumes):
    """A run's saved shifts (n_v, n, 2), shifts_z (n_v, n) and gate (ok, before the overlap check) of its own labels."""
    ms = np.load(Path(seg_dir) / 'mask_shifts.npz')
    t0 = int(np.load(Path(seg_dir) / 'motion.npz')['start'])
    m = np.searchsorted(ms['labels'], np.asarray(labels, dtype=int))
    i = np.asarray(volumes, dtype=int) - t0
    sz = ms['shifts_z'][i][:, m] if ms['shifts_z'].ndim == 2 else np.zeros((len(i), len(m)))
    return (ms['shifts'][i][:, m], sz), (ms['ok'] | ms['overlap'])[i][:, m]


def link_across_gaps(seg_dirs, bounds, ranges, labels_of, global_of, placed, max_runs: int = 2,
                     max_dist: float = 2.0, max_dz: float = 1.0, n_volumes: int = 9):
    """
    Join identities that end where a run did not segment the neuron and restart after it: links are only made between
    neighbouring runs, so a neuron missing from run b gets one identity before b and another after it. Each neuron of
    run a that run a + 1 lacks is carried with the flow (carry_hop, as carry_unlinked_masks without landmarks) up to
    max_runs runs on; where it lands within max_dist px in the plane and max_dz planes of a neuron of that run whose
    identity never shares a run with its own, and only that one, and that neuron carried back lands on it the same way
    (mutual), the two identities are joined (the later one takes the earlier one's number). global_of is changed in
    place. Returns the joined pairs [(kept, joined)].
    Why (2026-12-05, carry v4 dry runs): 7-13 per recording of the carried masks that were not placed for lack of room
    were blocked by another carried mask that was the same neuron under the identity of the other side; joining
    them: L24 worm5 / L21 worm5 / worm10 / worm13 3-8 pairs (median 1.0-1.5 px apart, none ambiguous); neurons covering
    >= 90% of the volumes with carry 130 / 127 / 130 / 158 -> 135 / 129 / 136 / 160.
    """
    K = len(seg_dirs)
    if K < 2 or max_runs < 1:
        return []
    runs = [RunFlow(d) for d in seg_dirs]
    native = [{int(global_of[k][lab]): int(lab) for lab in labels_of[k]} for k in range(K)]
    runs_of = {}
    for k in range(K):
        for g in native[k]:
            runs_of.setdefault(g, set()).add(k)

    def vols(k):   # volumes around the switch between runs k - 1 and k, inside both runs
        lo, hi = int(bounds[k][2]), int(bounds[k - 1][3])
        c = min(max(int(ranges[k][0]), lo), hi - 1)
        h = n_volumes // 2
        return np.arange(max(lo, c - h), min(hi, c + h + 1))

    def matches(a, direction):
        """{(g, g2)}: g native in a, absent from the next runs, carried onto g2 native in a run up to max_runs on."""
        gs = [g for g in native[a] if 0 <= a + direction < K and g not in native[a + direction]]
        if not gs:
            return {}
        coords = [placed[a][native[a][g]].astype(np.float64) for g in gs]
        alive = np.ones(len(gs), dtype=bool)
        out = {}
        src, first = a, True
        for step in range(1, max_runs + 1):
            b = a + direction * step
            if not (0 <= b < K) or not alive.any():
                break
            v = vols(max(src, b))
            idx = np.flatnonzero(alive)
            if first:
                ss, so = _saved_shifts(seg_dirs[a], [native[a][gs[i]] for i in idx], v)
                d = carry_hop(runs[src], runs[b], [coords[i] for i in idx], v, ss, so)
            else:
                d = carry_hop(runs[src], runs[b], [coords[i] for i in idx], v)
            cand = [(g2, placed[b][l].mean(0)) for g2, l in native[b].items()]
            cen = np.array([c for _, c in cand]).reshape(-1, 3)
            for i, dd in zip(idx, d):
                if np.isnan(dd).any():
                    alive[i] = False
                    continue
                coords[i] = coords[i] + dd
                g = gs[i]
                if g in native[b]:
                    alive[i] = False
                    continue
                p = coords[i].mean(0)
                near = np.flatnonzero((np.hypot(cen[:, 1] - p[1], cen[:, 2] - p[2]) <= max_dist) &
                                      (np.abs(cen[:, 0] - p[0]) <= max_dz))
                near = [j for j in near if not (runs_of[g] & runs_of[cand[j][0]])]
                if len(near) == 1:
                    out[g] = cand[near[0]][0]
                    alive[i] = False
                elif len(near) > 1:
                    alive[i] = False
            src, first = b, False
        return out

    fwd, bwd = {}, {}
    for a in range(K):
        fwd.update(matches(a, +1))
        bwd.update(matches(a, -1))
    pairs = sorted((g, g2) for g, g2 in fwd.items() if bwd.get(g2) == g)
    # join, keeping identities that never share a run (also along chains of joins)
    root = {}

    def find(x):
        while root.get(x, x) != x:
            x = root[x]
        return x

    members = {g: set(r) for g, r in runs_of.items()}
    joined = []
    for g, g2 in pairs:
        r1, r2 = find(g), find(g2)
        if r1 == r2 or members[r1] & members[r2]:
            continue
        keep, drop = min(r1, r2), max(r1, r2)
        root[drop] = keep
        members[keep] |= members.pop(drop)
        joined.append((keep, drop))
    if joined:
        for k in range(K):
            for lab in labels_of[k]:
                global_of[k][lab] = find(int(global_of[k][lab]))
    return joined


def stardist_candidates(seg_dir, stardist_model_name: str = 'students_and_lukas_3d_zarr', prob_thresh: float = 0.3,
                        model=None) -> dict:
    """
    StarDist objects of a run's reference (ref_mean.npy) down to a low probability threshold (no object cap): the
    candidate detections for carried masks (carry_unlinked_masks candidates). Cached in seg_dir/candidates.npz
    (labels (z, y, x), per object label, prob, centroid). Returns dict(prob, cent, coords: per object voxel coords).
    Why (2026-12-05, 561 recordings): of 378 neurons missing from a run (present in a neighbour), 67% had a
    StarDist object within 3 px of the flow-carried place, below the default probability threshold (0.659): 194 of
    254 at 0.4-0.66, 48 below 0.4, 12 at or above it (dropped by the 220 cap); 21% had none within 15 px.
    """
    seg_dir = Path(seg_dir)
    f = seg_dir / 'candidates.npz'
    if f.exists() and float(np.load(f)['prob_thresh']) == float(prob_thresh):
        c = np.load(f)
        labels, lab, prob = c['labels'], c['label'], c['prob']
    else:
        from csbdeep.utils import normalize
        if model is None:
            from wbfm.utils.segmentation.util.utils_pipeline import initialize_stardist_model
            model = initialize_stardist_model(stardist_model_name, verbose=0)
        vol = np.load(seg_dir / 'ref_mean.npy')
        labels, det = model.predict_instances(normalize(vol, 1, 99.8, axis=(0, 1, 2)), prob_thresh=prob_thresh,
                                              show_tile_progress=False, **reference_stardist_kwargs(vol.shape[0], model))
        labels = labels.astype(np.uint16)
        lab = np.unique(labels)
        lab = lab[lab > 0]
        # StarDist labels are 1..n in the order of its detections
        prob = np.asarray(det['prob'], dtype=np.float32)[lab - 1]
        np.savez_compressed(f, labels=labels, label=lab, prob=prob, prob_thresh=prob_thresh)
    zyx = np.nonzero(labels)
    v = labels[zyx]
    order = np.argsort(v, kind='stable')
    v = v[order]
    allc = np.stack(zyx, 1)[order]
    starts = np.searchsorted(v, lab)
    ends = np.searchsorted(v, lab, side='right')
    coords = [allc[a:b] for a, b in zip(starts, ends)]
    cent = np.array([c.mean(0) for c in coords]).reshape(-1, 3)
    return dict(prob=np.asarray(prob), cent=cent, coords=coords)


def carry_unlinked_masks(seg_dirs, bounds, ranges, labels_of, global_of, placed, refs_shared, max_runs: int = 2,
                         n_volumes: int = 9, n_landmarks: int = 6, landmark_radius: float = 60.0,
                         landmark_max_dz: int = 3, max_landmark_error: float = 1.0, min_free: float = 0.5,
                         gap: bool = True, landmark_correction: bool = False, candidates=None,
                         rescue_dist: float = 2.5, rescue_max_dz: float = 1.0, gap_footprints=None):
    """
    Carry every neuron into the runs that did not segment it (up to max_runs runs away from the nearest run that did),
    with the flow, so its trace continues there instead of the identity ending. Most masks that fail to link are neurons
    that are dim (inactive) in the other run's reference and so not segmented there; no unlinked mask of the other run
    lies within 4 px of them (2026-12-05, worm13 / L24 worm6 / dual 4_9 worm5).

    A hop from run a to its neighbour b: carry_hop over n_volumes volumes around their switch. The hop is made only
    where the nearest n_landmarks landmarks (neurons both runs segmented; residual = their place in b - their carried
    place; within landmark_radius px and landmark_max_dz planes) agree with the flow: their median xy residual <
    max_landmark_error px (and >= 3 landmarks). Where the runs disagree locally (a twitch between the run middles, a
    drifting chain) the carried place is unreliable. landmark_correction: also move the carried place by the
    landmarks' median residual (off: on the linked neurons, leave-one-out, that correction made the place worse in
    every group, > 2 px from the segmented place 4.7 -> 6.1% where the gate passes: the neighbours' residuals are
    mostly their own centroid jitter, not local flow error).
    Leave-one-out on the linked neurons, flow only, 1 hop (2026-12-05; L24 worm5, L21 worm5, L21 worm10, dual E20 L11
    worm8): with a 30 px radius and +-2 planes, 27-50% of them had < 3 landmarks (and were refused: most of the
    refusals) and 41-68% passed (> 2 px in 4.6-7.9%); with 60 px and +-3 planes, 3-19% have < 3 landmarks and 67-89%
    pass (> 2 px in 4.4-9.3%), the refused ones > 2 px in 20-27%.
    Error of the carried place vs the segmented one on the linked neurons (worm13; flow only, no landmarks): median
    0.31 / 0.51 / 0.69 px and > 2 px in 2 / 7 / 13% after 1 / 2 / 3 hops (z: > 1 plane in 6 / 14 / 21%).

    Forward (from run k - 1 into k, also masks carried into k - 1) and backward passes; a run reached both ways takes
    the fewer hops. A carried shape (the neuron's shared shape, from the run it is carried from) goes into the run's
    shared reference masks on free voxels only, and only if at least min_free of it is free (else a segmented neuron
    is there: a missed link, or no room). gap: free = not touching another mask in the plane (8-neighbourhood) either,
    so the carried and the run's own masks, moved by slightly different (rounded) shifts, do not overlap after 1-px
    moves (without: the carried masks' voxel count changed between consecutive volumes in 30% of mask-volumes, and the
    own masks' in 18% instead of 16%; worm13, 2026-12-05).
    candidates: per run None or stardist_candidates(...) (objects of the run's reference below StarDist's threshold):
    where one lies within rescue_dist px in the plane and rescue_max_dz planes of the carried place and enough of it
    is free, that object (the neuron as the run's own reference shows it) is placed instead of the carried shape
    (a rescue; nearest first, each object once).
    gap_footprints: record carried and rescued placements for the same common-footprint check as detections.
    placed[k]: label -> voxel coords of the shared shapes as placed in run k (shared_mask_shapes return_shapes);
    refs_shared[k]: the run's shared reference masks (changed in place).
    Returns per run a dict: labels (new, after the run's own), globals, hops, coords (the kept voxels); and stats.
    """
    K = len(seg_dirs)
    runs = [RunFlow(d) for d in seg_dirs]
    native = [{int(global_of[k][lab]): int(lab) for lab in labels_of[k]} for k in range(K)]

    def vols(k):   # volumes around the switch between runs k - 1 and k, inside both runs
        lo, hi = int(bounds[k][2]), int(bounds[k - 1][3])
        c = min(max(int(ranges[k][0]), lo), hi - 1)
        h = n_volumes // 2
        return np.arange(max(lo, c - h), min(hi, c + h + 1))

    def centre(c):
        return np.asarray(c, dtype=np.float64).mean(0)

    # landmarks per boundary and direction: (place in dst, residual), from the neurons both runs segmented
    land = {}
    for k in range(1, K):
        common = sorted(set(native[k - 1]) & set(native[k]))
        v = vols(k)
        for a, b in ((k - 1, k), (k, k - 1)):
            la = [native[a][g] for g in common]
            src_shifts, src_ok = _saved_shifts(seg_dirs[a], la, v)
            d = carry_hop(runs[a], runs[b], [placed[a][l] for l in la], v, src_shifts, src_ok)
            pos = np.array([centre(placed[a][l]) for l in la]).reshape(-1, 3) + d
            res = np.array([centre(placed[b][native[b][g]]) for g in common]).reshape(-1, 3) - pos
            good = ~np.isnan(res).any(1)
            land[(a, b)] = (pos[good], res[good])

    def correction(a, b, p):
        pos, res = land[(a, b)]
        if len(pos) == 0:
            return None
        dxy = np.hypot(pos[:, 1] - p[1], pos[:, 2] - p[2])
        dxy[np.abs(pos[:, 0] - p[0]) > landmark_max_dz] = np.inf
        i = np.argsort(dxy)[:n_landmarks]
        i = i[dxy[i] <= landmark_radius]
        if len(i) < 3 or np.median(np.hypot(res[i, 1], res[i, 2])) >= max_landmark_error:
            return None
        return np.median(res[i], axis=0) if landmark_correction else np.zeros(3)

    def _n_near(a, b, p):
        pos = land[(a, b)][0]
        if len(pos) == 0:
            return 0
        dxy = np.hypot(pos[:, 1] - p[1], pos[:, 2] - p[2])
        dxy[np.abs(pos[:, 0] - p[0]) > landmark_max_dz] = np.inf
        return int(np.sum(np.sort(dxy)[:n_landmarks] <= landmark_radius))

    # entries[k]: global -> (base voxel coords (int), offset (float, 3), hops, direction)
    entries = [dict() for _ in range(K)]
    n_refused, n_no_volume, n_few_landmarks = 0, 0, 0
    for direction, order in ((+1, range(1, K)), (-1, range(K - 2, -1, -1))):
        for b in order:
            a = b - direction
            cand = [(g, placed[a][lab], np.zeros(3), 0, True) for g, lab in native[a].items() if g not in native[b]]
            cand += [(g, base, off, h, False) for g, (base, off, h, dr) in entries[a].items()
                     if dr == direction and h < max_runs and g not in native[b]]
            if not cand:
                continue
            v = vols(max(a, b))
            nat = [c for c in cand if c[4]]
            car = [c for c in cand if not c[4]]
            d = np.zeros((0, 3))
            if nat:
                ss, so = _saved_shifts(seg_dirs[a], [native[a][c[0]] for c in nat], v)
                d = carry_hop(runs[a], runs[b], [c[1] for c in nat], v, ss, so)
            if car:
                d = np.r_[d, carry_hop(runs[a], runs[b], [c[1] + c[2] for c in car], v)]
            for (g, base, off, h, _), dd in zip(nat + car, d):
                if np.isnan(dd).any():
                    n_refused += 1
                    n_no_volume += 1
                    continue
                p = centre(base) + off + dd
                corr = correction(a, b, p)
                if corr is None:
                    n_refused += 1
                    n_few_landmarks += isinstance(corr, type(None)) and _n_near(a, b, p) < 3
                    continue
                if g in entries[b] and entries[b][g][2] <= h + 1:
                    continue
                entries[b][g] = (base, off + dd + corr, h + 1, direction)

    from scipy import ndimage
    fp = np.zeros((3, 3, 3), dtype=bool)
    fp[1] = True
    out, n_kept, n_crowded, n_rescued = [], 0, 0, 0
    for k in range(K):
        ref = refs_shared[k]
        blocked = ndimage.binary_dilation(ref > 0, structure=fp) if gap else ref > 0
        next_label = int(max(int(np.max(labels_of[k])) if len(labels_of[k]) else 0, int(ref.max()))) + 1
        res = dict(labels=[], globals=[], hops=[], coords=[], rescued=[])
        cd = candidates[k] if candidates is not None else None
        used = np.zeros(len(cd['prob']) if cd is not None else 0, dtype=bool)
        for g, (base, off, h, _) in sorted(entries[k].items(), key=lambda e: (e[1][2], e[0])):
            c = None
            if cd is not None and len(used):
                p = centre(base) + off
                dxy = np.hypot(cd['cent'][:, 1] - p[1], cd['cent'][:, 2] - p[2])
                near = np.flatnonzero((dxy <= rescue_dist) & (np.abs(cd['cent'][:, 0] - p[0]) <= rescue_max_dz) & ~used)
                for j in near[np.argsort(dxy[near])]:
                    vox = cd['coords'][j]
                    fr = ~blocked[tuple(vox.T)]
                    if fr.sum() >= min_free * len(vox):
                        c, used[j] = vox[fr], True
                        break
            rescued = c is not None
            if c is None:
                c = np.asarray(base, dtype=int) + np.round(off).astype(int)
                c = c[np.all((c >= 0) & (c < np.array(ref.shape)), axis=1)]
                if len(c) == 0:
                    n_crowded += 1
                    continue
                free = ~blocked[tuple(c.T)]
                if free.sum() < min_free * len(base):
                    n_crowded += 1
                    continue
                c = c[free]
            if gap_footprints and g in gap_footprints:
                # A rescue supplies a location and available voxels for the same template.
                shift = centre(c) - centre(base) if rescued else off
                gap_footprints[g].placements[k] = (next_label, base + np.round(shift).astype(int))
                placed[k][next_label] = c
            ref[tuple(c.T)] = next_label
            if gap:
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        cc = c + [0, dy, dx]
                        cc = cc[np.all((cc >= 0) & (cc < np.array(ref.shape)), axis=1)]
                        blocked[tuple(cc.T)] = True
            else:
                blocked[tuple(c.T)] = True
            res['labels'].append(next_label)
            res['globals'].append(int(g))
            res['hops'].append(int(h))
            res['coords'].append(c)
            res['rescued'].append(bool(rescued))
            n_rescued += int(rescued)
            next_label += 1
            n_kept += 1
        out.append(res)
    return out, dict(carried=n_kept, rescued=n_rescued, refused=n_refused, refused_no_volume=n_no_volume,
                     refused_few_landmarks=n_few_landmarks, crowded=n_crowded,
                     landmarks_median_error={f'{a}->{b}': float(np.median(np.hypot(r[:, 1], r[:, 2]))) if len(r) else
                                             np.nan for (a, b), (_, r) in land.items()})


def carried_mask_motion(seg_dir, coords_list, min_mask_quality: float = 0.5, n_quality: int = 3):
    """Shifts, z shifts, gate and quality over the whole run (n_t, n) of carried masks (voxel coords in the run's
    reference): shifts from the run's flow (RunFlow); the gate as for the run's own masks (twitch flags of the nearest
    tile, quality >= min_mask_quality), with the quality of each volume the median of the n_quality nearest own masks'
    (the patch match itself needs the window means, which are not saved; the 32 px patches of neighbours overlap)."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation import twitch_flags
    rf = RunFlow(seg_dir)
    shifts, shifts_z = rf.shifts(coords_list)
    ms = np.load(Path(seg_dir) / 'mask_shifts.npz')
    cen = np.stack([np.asarray(c, dtype=np.float64)[:, 1:].mean(0) for c in coords_list]).reshape(-1, 2)
    near = np.argsort(np.linalg.norm(cen[:, None] - ms['centroids'][None], axis=2), axis=1)[:, :n_quality]
    q = ms['quality']
    quality = np.stack([np.nanmedian(q[:, nn], axis=1) for nn in near], axis=1).astype(np.float32) if len(cen) else \
        np.zeros((q.shape[0], 0), dtype=np.float32)
    twitch = twitch_flags(cen, rf.centers, rf.active, rf.vol_quality, rf.vol_residual)
    ok = (quality >= min_mask_quality) & ~twitch & ~np.isnan(shifts[..., 0])
    if rf.z_support is not None and rf.active.any():
        nearest = np.argmin(np.linalg.norm(cen[:, None] - rf.centers[rf.active], axis=2), axis=1)
        ok &= rf.z_support[:, rf.active][:, nearest]
    return dict(shifts=shifts, shifts_z=shifts_z.astype(np.float32), ok=ok, quality=quality)


@contextmanager
def _staged_stitched_masks(destination):
    """Keep the completed directory during relabeling and recover an interrupted directory swap on retry."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    backup = destination.with_name(f'.{destination.name}.previous')
    if backup.exists() and not destination.exists():
        backup.rename(destination)
    with TemporaryDirectory(dir=destination.parent, prefix='.stitch-') as staging:
        staged = Path(staging) / destination.name
        yield str(staged)
        # A nonempty directory cannot be replaced by a single rename.
        if backup.exists():
            shutil.rmtree(backup)
        if destination.is_dir():
            destination.rename(backup)
        try:
            staged.replace(destination)
        except BaseException:
            if backup.exists() and not destination.exists():
                backup.rename(destination)
            raise
        if backup.exists():
            shutil.rmtree(backup)


def _relabel_chunk(args):
    seg_masks_fname, out_fname, t0, t1, lut = args
    import zarr
    src = zarr_reader_folder_or_zipstore(resolve_zarr_path(seg_masks_fname))
    dst = zarr.open(out_fname, mode='r+')
    for t in range(t0, t1):
        v = np.asarray(src[t])
        dst[t] = lut[np.minimum(v, len(lut) - 1)]
    return t0


def code_version() -> str:
    """The git commit of the wbfm code (+ '-dirty' with uncommitted changes), else $WBFM_CODE_VERSION, else 'unknown'
    (e.g. an exported snapshot without .git)."""
    import os
    import subprocess
    here = Path(__file__).resolve().parent
    try:
        h = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=here, capture_output=True, text=True,
                           timeout=10)
        if h.returncode == 0 and h.stdout.strip():
            dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=here,
                                   capture_output=True, text=True, timeout=10).stdout.strip()
            return h.stdout.strip() + ('-dirty' if dirty else '')
    except (OSError, subprocess.SubprocessError):
        pass
    return os.environ.get('WBFM_CODE_VERSION', 'unknown')


# run_reference_segmentation arguments that do not change a run's result
_PROVENANCE_IGNORED = {'n_workers'}
# arguments that were removed, with the value (as saved) that equals today's behaviour (None: any value)
_PROVENANCE_REMOVED = {'epoch_volumes': 'None', 'epoch_step': None}


_FINGERPRINT_VERSION = 'v2'


def _video_fingerprint(video_fname: str, legacy: bool = False) -> str:
    """
    Fingerprint a Zarr store from its files' relative paths, sizes and modification times, without reading image
    data. Prefixed with the format version ('v2:').

    Device and inode numbers and change times are not used: they change when a network share is remounted or a
    project is restored from a copy (rsync -a / cp -p keep mtimes), which made every cached run look stale and step 1
    recompute all first passes (2026-12-10, /lisc remount). legacy=True gives the earlier format (relative path,
    st_dev, st_ino, size, mtime, ctime; no prefix), so caches written with it can still be checked on the mount
    where they were made.
    """
    import hashlib
    import os
    path = Path(video_fname)
    digest = hashlib.sha256()

    def add(file_path):
        stat = file_path.stat()
        rel = str(file_path.relative_to(path))
        if legacy:
            identity = (rel, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        else:
            identity = (rel, stat.st_size, stat.st_mtime_ns)
        digest.update(repr(identity).encode('utf-8'))

    if path.is_dir():
        # A rewrite of an existing chunk may leave the directory's own mtime unchanged. Inspect the entries once
        # per recording, including nested chunks and the .zarray metadata.
        def raise_walk_error(error):
            raise error
        for directory, folders, files in os.walk(path, onerror=raise_walk_error):
            folders.sort()
            for name in sorted(files):
                add(Path(directory) / name)
    else:
        add(path)   # ZipStore
    return digest.hexdigest() if legacy else f'{_FINGERPRINT_VERSION}:{digest.hexdigest()}'


def _fingerprint_matches(saved, video, current) -> bool:
    """A saved fingerprint (one per video file, or a list for summed channels) matches the current input. Each saved
    entry without the version prefix is compared with the legacy format of the same file. A saved single fingerprint
    never matches a list of videos (or the reverse): the run is recomputed."""
    if saved == current:
        return True
    if isinstance(saved, list) != isinstance(video, list) or isinstance(saved, list) != isinstance(current, list):
        return False
    saved_l, video_l, current_l = (saved, video, current) if isinstance(saved, list) else ([saved], [video], [current])
    if not (len(saved_l) == len(video_l) == len(current_l)) or not all(isinstance(v, str) for v in video_l):
        return False
    try:
        return all(isinstance(f, str) and (f == cur or (not f.startswith(f'{_FINGERPRINT_VERSION}:') and
                                                       f == _video_fingerprint(v, legacy=True)))
                   for f, v, cur in zip(saved_l, video_l, current_l))
    except OSError:
        return False


def run_provenance(video_fname: ZarrVideoSource, start: int, end: int, kwargs: dict) -> dict:
    """What a segment run was made from: video, volume range, the run_reference_segmentation arguments (as text) and
    the code version (informational; not compared)."""
    params = {k: repr(v) for k, v in sorted(kwargs.items()) if k not in _PROVENANCE_IGNORED}
    if isinstance(video_fname, SummedZarrVideos):
        params['sum_red_and_green_channels'] = 'True'
        video = [str(video_fname.red), str(video_fname.green)]
        fingerprint = [_video_fingerprint(path) for path in video]
    else:
        video, fingerprint = str(video_fname), _video_fingerprint(video_fname)
    return dict(video=video, video_fingerprint=fingerprint,
                start=int(start), end=int(end), params=params, code=code_version())


def _owner_dir(run_dir):
    return next((p for p in Path(run_dir).resolve().parents if (p / 'project_config.yaml').is_file()), None)


def _map_video_paths(video, transform):
    return [transform(p) for p in video] if isinstance(video, list) else transform(video)


def write_run_provenance(seg_dir, prov: dict):
    import json
    path = Path(seg_dir) / 'run_params.json'
    owner = _owner_dir(seg_dir)
    if owner is not None and 'video' in prov:  # records without a video signature are written as given
        def portable(name):
            absolute = Path(os.path.abspath(name))
            return absolute.relative_to(owner).as_posix() if owner in absolute.parents else str(absolute)
        # Workers open the original paths. Only the on-disk signature needs a portable base.
        prov = dict(prov, video=_map_video_paths(prov['video'], portable),
                    video_root=Path(os.path.relpath(owner, seg_dir)).as_posix())
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as fh:
        json.dump(prov, fh, indent=1, sort_keys=True)
    temporary.replace(path)


def recorded_video_paths(seg_dir, prov):
    """Resolve a saved single path or ordered channel pair from the project that owns the run."""
    video = prov['video']
    if 'video_root' in prov:
        base = (Path(seg_dir) / prov['video_root']).resolve()
        return _map_video_paths(video, lambda name: str(base / name))

    def relocated(name, fingerprint):
        path = Path(name)
        if not path.is_absolute():
            return name
        owner = _owner_dir(seg_dir)
        if owner is not None and owner not in path.parents:
            from wbfm.utils.external.utils_yaml import load_config
            config = load_config(owner / 'project_config.yaml')
            old_config = config.get('project_path')
            if old_config and Path(old_config).parent in path.parents:
                candidate = owner / path.relative_to(Path(old_config).parent)
                if candidate.exists() and (not path.exists() or _video_fingerprint(candidate) == fingerprint):
                    return str(candidate)
            # The stored project path may already have been updated after a rename. In that case
            # accept a matching suffix only if it identifies the same fingerprinted store.
            if fingerprint and not path.exists():
                for parent in path.parents:
                    candidate = owner / path.relative_to(parent)
                    if candidate.exists() and _video_fingerprint(candidate) == fingerprint:
                        return str(candidate)
        return name

    fingerprints = prov.get('video_fingerprint')
    if isinstance(video, list):
        return [relocated(p, f) for p, f in zip(video, fingerprints or [None] * len(video))]
    return relocated(video, fingerprints)


class _StaleInput(ValueError):
    """An old or missing input signature requires recomputing this run."""


def check_cached_run(seg_dir, prov: dict):
    """
    A segment run is reused only if it was made with the same video, volume range and parameters (run_params.json);
    otherwise a ValueError. A changed input or a legacy cache with no input fingerprint causes the segment runner
    to recompute the run. Arguments that were removed since are ignored where their saved value is today's behaviour
    (_PROVENANCE_REMOVED). Why (2026-12-05 review): rerunning a project with another motion model in place silently
    kept the old runs.
    """
    import json
    f = Path(seg_dir) / 'run_params.json'
    if not f.exists():
        raise _StaleInput(f"No cached input video signature for {seg_dir}")
    try:
        with f.open() as stream:
            old = json.load(stream)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _StaleInput(f"Unreadable cached input video signature for {seg_dir}") from exc
    if not isinstance(old, dict):
        raise _StaleInput(f"Invalid cached input video signature for {seg_dir}")
    if not _fingerprint_matches(old.get('video_fingerprint'), prov['video'], prov['video_fingerprint']):
        raise _StaleInput(f"The input video for {seg_dir} has changed or was not fingerprinted")
    legacy_fingerprint = old.get('video_fingerprint') != prov['video_fingerprint']
    if old.get('video') is not None:
        old['video'] = recorded_video_paths(seg_dir, old)
    params = dict(old.get('params') or {})
    for k, same in _PROVENANCE_REMOVED.items():
        if k in params and k not in prov['params'] and (same is None or params[k] == same):
            del params[k]
    old['params'] = params
    def _same(key):
        a, b = old.get(key), prov[key]
        if key == 'video':
            # Equivalent spellings of a path (e.g. a trailing slash) are the same input; the fingerprint is checked above
            norm = lambda v: ({k: norm(x) for k, x in v.items()} if isinstance(v, dict)
                              else [norm(x) for x in v] if isinstance(v, (list, tuple))
                              else os.path.abspath(v) if isinstance(v, str) else v)
            a, b = norm(a), norm(b)
        return a == b
    diff = {k: (old.get(k), prov[k]) for k in ('video', 'start', 'end', 'params') if not _same(k)}
    if diff:
        if 'params' in diff:
            o, n = diff['params']
            keys = sorted(set(o or {}) | set(n))
            diff['params'] = {k: ((o or {}).get(k), n.get(k)) for k in keys if (o or {}).get(k) != n.get(k)}
        raise ValueError(f"The cached run {seg_dir} was made with other settings {diff}; delete it to recompute")
    if old.get('code') != prov['code']:
        logging.info(f"Reusing {seg_dir} (same settings; code {old.get('code')}, now {prov['code']})")
    if legacy_fingerprint:
        # Same input, checked with the legacy format: save the current format so a later remount keeps the cache
        # (with the current video paths: a saved project-relative path would be resolved against the working directory)
        with f.open() as stream:
            saved = json.load(stream)
        saved.pop('video_root', None)
        write_run_provenance(seg_dir, dict(saved, video=prov['video'], video_fingerprint=prov['video_fingerprint']))
        logging.info(f"Updated the input video fingerprint of {seg_dir} to format {_FINGERPRINT_VERSION}")


def _validate_first_pass(folder, start, end, carry, link_reid, rescue_prob):
    """Check first-pass inputs to stitching without materializing dense flow fields or reference movies."""
    from zipfile import ZipFile

    labels = load_reference_labels(folder / 'masks_ref')
    if labels.ndim != 3 or labels.dtype.kind not in 'iu':
        raise ValueError(f"Invalid reference labels in {folder}")
    _validate_run_placement(folder, labels.shape, start, end, first_pass=True)
    with pd.HDFStore(folder / 'tracks.h5', mode='r') as store:
        key, = store.keys()
        if not isinstance(store.select(key, start=0, stop=1), pd.DataFrame):
            raise ValueError(f"Invalid tracks table in {folder}")
    if link_reid or rescue_prob:
        reference = np.load(folder / 'ref_mean.npy', mmap_mode='r')
        if reference.shape != labels.shape:
            raise ValueError(f"Invalid reference volume in {folder}")
    if carry:
        with ZipFile(folder / 'flow.npz') as flow:
            for name in ('window_flows', 'slab_flows', 'slabs', 'step', 'window', 'window_starts'):
                _member_header(flow, name)
            if flow.testzip() is not None:
                raise ValueError(f"Corrupt carry flow in {folder}")
        with ZipFile(folder / 'mask_shifts.npz') as shifts:
            _member_header(shifts, 'centroids')
        with ZipFile(folder / 'motion.npz') as motion:
            for name in ('end', 'global_offsets', 'z_shifts', 'centers', 'active', 'quality', 'residual'):
                _member_header(motion, name)
        if rescue_prob and (folder / 'candidates.npz').exists():
            with np.load(folder / 'candidates.npz') as candidates:
                if float(candidates['prob_thresh']) == rescue_prob:
                    for key in ('labels', 'label', 'prob'):
                        candidates[key]


def plan_reference_runs(video_fname, start, end, out_dir, segment_volumes, overlap, link_volumes,
                        carry_runs, link_reid, rescue_prob, kwargs):
    """Check all run boundaries and cache signatures before changing any previous run."""
    from zipfile import BadZipFile
    from zlib import error as ZlibError
    from tables import HDF5ExtError
    bounds = segment_bounds(start, end, segment_volumes, overlap)
    for previous, current in zip(bounds, bounds[1:]):
        available = previous[3] - current[2]
        sampled = min(available, link_volumes) if link_volumes else available
        if sampled < MIN_LINK_VOLUMES:
            raise ValueError(f"Adjacent runs need at least {MIN_LINK_VOLUMES} sampled overlap volumes to link "
                             f"identities. The boundary at {current[2]} has {sampled}; increase segment_overlap "
                             "or segment_link_volumes.")
    if len(bounds) > 1 and overlap > segment_volumes:
        raise ValueError("segment_overlap must be at most segment_volumes for the two-run trace crossfade")
    base_provenance = run_provenance(video_fname, start, end, kwargs)
    required = ['tracks.h5', 'motion.npz', 'mask_shifts.npz']
    if carry_runs:
        required.append('flow.npz')
    if link_reid or rescue_prob:
        required.append('ref_mean.npy')
    runs = []
    for k, (_, _, ra, rb) in enumerate(bounds):
        d = out_dir / f'segment_{k:02d}'
        prov = dict(base_provenance, start=ra, end=rb)
        reusable = reference_labels_path(d / 'masks_ref').is_file() and all((d / f).is_file() for f in required)
        if reusable:
            try:
                check_cached_run(d, prov)
                try:
                    _validate_first_pass(d, ra, rb, carry_runs, link_reid, rescue_prob)
                except (OSError, EOFError, ValueError, KeyError, TypeError, IndexError, BadZipFile, ZlibError, HDF5ExtError) as exc:
                    raise _StaleInput(f"Unreadable first-pass products in {d}: {exc}") from exc
            except _StaleInput as exc:
                logging.info(f"Recomputing segment {k}: {exc}")
                reusable = False
        runs.append((d, prov, reusable))
    return bounds, runs


def _run_qc_row(folder, number, bounds, cached, cap):
    ca, cb, ra, rb = bounds
    with np.load(folder / 'mask_shifts.npz') as shifts, np.load(folder / 'motion.npz') as motion:
        after = len(shifts['labels'])
        # Old caches did not record pre-cap counts. Below the cap the count is unambiguous.
        before = int(shifts['detections_before_cap']) if 'detections_before_cap' in shifts else (
            after if cap is None or after < cap else None)
        return dict(run=number, core_start=ca, core_end=cb, run_start=ra, run_end=rb, cached=cached,
                    detections_before_cap=before, detections_after_cap=after, cap_hit=cap is not None and after >= cap,
                    active_tiles=int(motion['active'].sum()) if 'active' in motion else None)


def write_single_run_qc(folder, start, end, cap):
    row = _run_qc_row(folder, 1, (start, end, start, end), False, cap)
    with np.load(folder / 'mask_shifts.npz') as shifts:
        ok = shifts['ok']
        row.update(mean_presence=round(float(ok.mean()), 4) if ok.size else 0., linked_previous=0,
                   new_identities=row['detections_after_cap'], carried=0)
    with atomic_output_path(folder / 'qc_runs.csv') as staged:
        pd.DataFrame([row]).to_csv(staged, index=False)


def run_reference_segmentation_in_segments(video_fname: ZarrVideoSource, start: int, end: int, out_dir, n_total: Optional[int] = None,
                                           segment_volumes: int = 300, overlap: int = 10, min_iou: float = 0.3,
                                           masks_out_fname: Optional[str] = None,
                                           tracks_out_fname: Optional[str] = None, n_workers: Optional[int] = None,
                                           link_volumes: Optional[int] = 30, link_reid: Optional[List[str]] = None,
                                           reid_kwargs: Optional[dict] = None, shared_max_dev=(1, 1, 1),
                                           shared_cut_overlaps: bool = True, carry_runs: int = 0,
                                           carry_kwargs: Optional[dict] = None, shared_centre: str = DEFAULT_SHARED_CENTRE,
                                           shared_centre_tol: float = DEFAULT_SHARED_CENTRE_TOL, logger=None,
                                           manifest_name='segments.npz', segment_parallel_runs=None, cpu_limit=None,
                                           incomplete_marker=None, **kwargs):
    """
    See the module docstring. kwargs go to run_reference_segmentation (e.g. max_objects, track_z, motion_model,
    anchor). link_volumes: at most this many (evenly spaced) overlap volumes are used for the IoU.
    link_reid: re-ID methods ('superglue', 'barlow') that check / complete the IoU links
    (utils_reference_segmentation_reid.reid_links_between_segments; reid_kwargs go there); None: IoU only.
    Every global neuron has one mask shape in all segments (shared_mask_shapes), with conflicts resolved in each
    segment's reference (with contact_gap: the gap cut in each shape's source layout); each run is propagated again
    with these shapes over its whole run (segment_XX/masks_shared.zarr.zip, masks_ref_shared.npz), and segments.npz is
    marked so that the traces step crossfades the runs (blend_segment_traces) instead of switching at one volume. The
    runs' own label videos (with their StarDist masks) are not written. Variants that were measured and dropped
    (worm13 / worm1 / L24 worm6, 2026-12-04 / 05): each segment's own StarDist masks (the traces stepped where the
    output switched segments: median 4 - 5% of the summed intensity, p90 14 - 19%); the full shapes propagated with
    their overlaps resolved per moved volume (large steps per neuron and 100 volumes 2.34 instead of 2.02: overlaps of
    shapes from different sources flicker with the rounding of the shifts); switching runs at one volume instead of
    the crossfade (11.8% instead of 0.9% of the neurons step > 5% at each switch); link IoU over all link volumes
    instead of the gated ones (fewer links, none better).
    shared_max_dev: (z, y, x) how far the continuous placement may be from a segment's own mask (shared_mask_shapes).
    shared_centre: 'chain' | 'own' | 'chain_tight' (with shared_centre_tol planes): how each segment places the
    shared shapes (shared_mask_shapes centre / centre_tol). These shared-shape options are not part of the runs'
    cache key (run_params.json): changing them reuses the cached runs and recomputes only the shared shapes, their
    propagation and the stitching.
    shared_cut_overlaps: cut the voxels each shared shape overlaps another one in any segment from it in all segments
    (shared_mask_shapes cut_overlaps_all_segments). worm13 / L24 worm6, 2026-12-04: trace steps > 5% at the switches
    138 -> 104 / 171 -> 131 (of ~870 neurons x switches), simultaneous step events 2 -> 0 / 7 -> 7; masks 5-6%
    smaller, large steps of the same neurons +1% / +2.5%.
    Links: IoU only over the volumes where both masks pass their gate (gated_overlap_iou).
    carry_runs: carry every neuron with the flow into the runs (up to this many away from the nearest one that
    segmented it) that did not segment it (carry_unlinked_masks; carry_kwargs go there), so the identity continues
    there instead of ending; 0: off. Carried masks are saved
    as segments.npz carried_XX (label, global neuron, hops). Before carrying, identities on either side of runs that
    lack the neuron are joined (link_across_gaps, over up to carry_runs runs; carry_kwargs gap_links=False: not),
    saved as segments.npz gap_links (the joined identities, as renumbered). carry_kwargs rescue_prob (e.g. 0.3): place a carried neuron on a
    StarDist object of the run's reference down to that probability where one lies at the carried place
    (stardist_candidates; carried_XX 4th column: rescued).
    Returns (masks_out_fname, tracks DataFrame).
    """
    import zarr
    from wbfm.utils.segmentation.util.utils_reference_segmentation import process_pool
    from wbfm.utils.general.compute_resources import available_memory, usable_cpus
    from wbfm.utils.segmentation.util.reference_run_scheduler import (
        compute_first_passes, first_pass_plan, validate_parallel_runs,
    )
    validate_parallel_runs(segment_parallel_runs)
    cpus = usable_cpus()
    budget = min(cpus, n_workers if n_workers is not None else cpus, cpu_limit if cpu_limit is not None else cpus)
    if budget < 1:
        raise ValueError("n_workers and the allocated CPU count must be positive")
    n_workers = min(12 if n_workers is None else n_workers, budget)
    if shared_centre not in SHARED_CENTRE_MODES:
        raise ValueError(f"segment_shared_centre {shared_centre!r}: one of {SHARED_CENTRE_MODES}")
    if not (np.isfinite(float(shared_centre_tol)) and float(shared_centre_tol) >= 0):
        raise ValueError(f"segment_shared_centre_tol must be a finite number >= 0, not {shared_centre_tol!r}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_total = end if n_total is None else n_total
    bounds, planned_runs = plan_reference_runs(video_fname, start, end, out_dir, segment_volumes, overlap,
                                               link_volumes, carry_runs, link_reid,
                                               (carry_kwargs or {}).get('rescue_prob'), kwargs)
    anchor = kwargs.get('anchor', 'start')
    ranges = stitch_ranges(bounds, anchor)
    logging.info(f"Reference segmentation in {len(bounds)} segments: {[(b[0], b[1]) for b in bounds]}")

    logger = logger or logging.getLogger(__name__)
    started = time.monotonic()
    seg_dirs = [d for d, _, _ in planned_runs]
    qc = []
    jobs = []
    for k, ((_, _, ra, rb), (d, prov, reusable)) in enumerate(zip(bounds, planned_runs)):
        run = f"run {k + 1}/{len(bounds)} (volumes {ra}-{rb - 1})"
        logger.info(f"{run}: {'cached' if reusable else 'computing'}")
        if not reusable:
            jobs.append(dict(name=run, folder=str(d), provenance=prov, n_total=int(n_total), params=kwargs))

    if jobs:
        # Planning only needs the dimensions. A summed reference has the same shape as each channel.
        shape_path = video_fname.red if isinstance(video_fname, SummedZarrVideos) else video_fname
        video = zarr_reader_folder_or_zipstore(shape_path)
        shape = video.shape[1:]
        if hasattr(video.store, 'close'):
            video.store.close()
        length = max(job['provenance']['end'] - job['provenance']['start'] for job in jobs)
        memory = available_memory(cpus)
        parallel, workers, estimate = first_pass_plan(len(jobs), length, shape, kwargs, segment_parallel_runs,
                                                      budget, memory)
        logger.info(f"First-pass budget: {budget} CPUs, {memory / 1024**3:.1f} GiB available, "
                    f"estimated {estimate / 1024**3:.1f} GiB per run")
    # Only invalidate the manifest after all cache settings have been checked, before changing any products.
    if incomplete_marker is not None:
        # The step-1 caller clears this after publishing the masks, metadata, tracks and manifest.
        incomplete_marker.touch()
    (out_dir / 'segments.npz').unlink(missing_ok=True)
    if jobs:
        for job in jobs:
            for derived in ('run_params.json', 'candidates.npz', 'tracks.h5'):
                (Path(job['folder']) / derived).unlink(missing_ok=True)
        compute_first_passes(jobs, parallel, workers, logger)

    for k, (bound, (d, _, reusable)) in enumerate(zip(bounds, planned_runs)):
        qc.append(_run_qc_row(d, k + 1, bound, reusable, kwargs.get('max_objects', 220)))

    timer = StageTimer(logger)
    timer.start("linking and shared shapes")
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
        vol_shape = load_reference_labels(seg_dirs[k] / 'masks_ref').shape
        la, lb, iou = gated_overlap_iou(seg_dirs[k - 1], seg_dirs[k], shared, vol_shape)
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

    carry_info = {}
    # Shared mask shapes
    refs = [load_reference_labels(d / 'masks_ref') for d in seg_dirs]
    # switch volume between k - 1 and k: the first stitched volume of k (or the one before, if k - 1's run does
    # not reach it); both runs must have shifts there
    switch = [None]
    for k in range(1, len(seg_dirs)):
        t = int(ranges[k][0])
        t = t if t < bounds[k - 1][3] else t - 1
        switch.append((rounded_shifts_at(seg_dirs[k - 1], t), rounded_shifts_at(seg_dirs[k], t)))

    def place_shared_shapes(gap_footprints=None):
        new_refs, shapes, (n_chained, n_own) = shared_mask_shapes(
            refs, labels_of, global_of, switch_shifts=switch, return_shapes=True, gap_footprints=gap_footprints,
            contact_gap=bool(kwargs.get('contact_gap', False)), max_dev=tuple(int(v) for v in shared_max_dev),
            cut_overlaps_all_segments=shared_cut_overlaps, centre=shared_centre, centre_tol=float(shared_centre_tol))
        logging.info(f"Shared mask shapes (centre {shared_centre!r}"
                     f"{f', tolerance {shared_centre_tol} planes' if shared_centre == 'chain_tight' else ''}): "
                     f"{n_chained} masks placed continuously at the switches, {n_own} on their own mask")
        n_changed = sum(int((a != b).sum()) for a, b in zip(refs, new_refs))
        logging.info(f"Shared mask shapes: {n_changed} of {sum(r.size for r in refs)} reference voxels changed")
        return new_refs, shapes

    new_refs, shapes = place_shared_shapes()
    extras = [None] * len(seg_dirs)
    if carry_runs and len(seg_dirs) > 1:
        ck = dict(carry_kwargs or {})
        link_gaps = ck.pop('gap_links', True)
        original_of = [g.copy() for g in global_of]
        joined = []
        if link_gaps:
            joined = link_across_gaps(seg_dirs, bounds, ranges, labels_of, global_of, shapes, max_runs=int(carry_runs))
        rescue_prob = ck.pop('rescue_prob', None)
        if rescue_prob:
            model_name = kwargs.get('stardist_model_name', 'students_and_lukas_3d_zarr')
            model = None
            if not all((d / 'candidates.npz').exists() for d in seg_dirs):
                from wbfm.utils.segmentation.util.utils_pipeline import initialize_stardist_model
                model = initialize_stardist_model(model_name, verbose=0)
            ck['candidates'] = [stardist_candidates(d, stardist_model_name=model_name,
                                                    prob_thresh=float(rescue_prob), model=model)
                                for d in seg_dirs]
        # Rebuild after each rejected boundary: splitting an identity can change its median shape and neighbours.
        while True:
            merged = {(int(old), int(new)) for orig, curr in zip(original_of, global_of)
                      for old, new in zip(orig, curr) if old != new}
            footprints = dict.fromkeys(new for _, new in merged)
            if joined:
                del new_refs, shapes
                new_refs, shapes = place_shared_shapes(footprints)
            failed = _restrict_gap_footprints(footprints, new_refs, shapes)
            if not failed:
                carried, stats = carry_unlinked_masks(seg_dirs, bounds, ranges, labels_of, global_of, shapes, new_refs,
                                                      max_runs=int(carry_runs), gap_footprints=footprints, **ck)
                # A carried placement can lose other rows at an edge, at a neighbour, or in a rescue.
                affected = {g: footprints[g] for c in carried for g in c['globals'] if g in footprints}
                failed = _restrict_gap_footprints(affected, new_refs, shapes)
            if not failed:
                break
            for g, k in failed.items():
                _split_gap_link(global_of, original_of, g, k, logger)

        used = sorted({int(g) for curr in global_of for g in curr if g})
        renum = np.zeros(n_global + 1, dtype=np.int64)
        renum[used] = np.arange(1, len(used) + 1)
        global_of = [renum[curr] for curr in global_of]
        n_global = len(used)
        if link_gaps:
            carry_info['gap_links'] = np.array(sorted(renum[g] for _, g in merged), dtype=np.int64)
            logger.info(f"Linked across runs that lack the neuron: {len(merged)} identities joined")
        for k, c in enumerate(carried):
            if not c['labels']:
                continue
            for i, (lab, g) in enumerate(zip(c['labels'], c['globals'])):
                if g in footprints:
                    c['coords'][i] = shapes[k][lab]
            carried_globals = renum[c['globals']]
            extras[k] = dict(labels=np.array(c['labels']), **carried_mask_motion(
                seg_dirs[k], c['coords'], min_mask_quality=kwargs.get('min_mask_quality', 0.5)))
            labels_of[k] = np.concatenate([labels_of[k], np.array(c['labels'], dtype=labels_of[k].dtype)])
            g = np.zeros(int(max(c['labels'])) + 1, dtype=np.int64)
            g[:len(global_of[k])] = global_of[k]
            g[np.array(c['labels'])] = carried_globals
            global_of[k] = g
            carry_info[f'carried_{k:02d}'] = np.array([c['labels'], carried_globals, c['hops'], c['rescued']],
                                                      dtype=np.int64).T
        logging.info(f"Carried masks: {stats['carried']} placed ({[len(c['labels']) for c in carried]} per run; "
                     f"{stats['rescued']} on a StarDist object below its threshold), "
                     f"{stats['refused']} hops refused (landmarks disagree with the flow, or no volume), "
                     f"{stats['crowded']} not placed (< half of the shape free); landmark median errors "
                     f"{ {k: round(v, 2) for k, v in stats['landmarks_median_error'].items()} } px")
    # every run over its whole run (the traces step crossfades the overlapping runs)
    seg_masks, seg_tracks = [], []
    seen = set()
    for k, d in enumerate(seg_dirs):
        timer.start(f"shared mask propagation run {k + 1}/{len(bounds)}")
        mask_dir = d / 'masks_shared.zarr'
        archive = d / 'masks_shared.zarr.zip'
        with TemporaryDirectory(dir=d, prefix='.propagate-') as staging:
            staged = str(Path(staging) / mask_dir.name)
            seg_tracks.append(propagate_shared_masks(
                d, new_refs[k], int(bounds[k][2]), int(bounds[k][3]), n_total, staged, n_workers=n_workers,
                max_overlap_fraction=kwargs.get('max_overlap_fraction', 0.5),
                min_kept_fraction=kwargs.get('min_kept_fraction', 0.5), extra=extras[k]))
            zip_raw_data_zarr(staged).replace(archive)
        if mask_dir.is_dir():
            shutil.rmtree(mask_dir)
        seg_masks.append(archive)
        save_reference_labels(d / 'masks_ref_shared', new_refs[k])
        timer.finish()
        ra, rb = bounds[k][2:]
        df = seg_tracks[-1].iloc[ra:rb]
        coverage = df.xs('raw_segmentation_id', axis=1, level=1).notna().values.mean() if len(df.columns) else 0.
        detected_ids = set(global_of[k][labels_of[k][:qc[k]['detections_after_cap']]])
        qc[k].update(mean_presence=round(float(coverage), 4), linked_previous=len(links_all[k - 1]) if k else 0,
                     new_identities=len(detected_ids - seen), carried=len(carry_info.get(f'carried_{k:02d}', [])))
        seen.update(detected_ids)
        row = qc[k]
        logger.info(f"QC run {k + 1}: detections {row['detections_before_cap']} -> {row['detections_after_cap']}, "
                    f"cap hit {row['cap_hit']}, active tiles {row['active_tiles']}, presence {coverage:.1%}, "
                    f"linked {row['linked_previous']}, new {row['new_identities']}, carried {row['carried']}")

    timer.start("stitching masks and tracks")
    # One label video in global labels: each volume from the segment whose core contains it (or, middle-anchored,
    # whose run middle is nearest)
    if masks_out_fname is None:
        masks_out_fname = str(out_dir / 'masks_stitched.zarr')
    shape = zarr_reader_folder_or_zipstore(seg_masks[0]).shape
    global_dtype = np.uint16 if n_global <= np.iinfo(np.uint16).max else np.uint32
    with _staged_stitched_masks(masks_out_fname) as staged:
        zarr.open(staged, mode='w', shape=(n_total,) + tuple(shape[1:]), chunks=(1,) + tuple(shape[1:]),
                  dtype=global_dtype)
        args = []
        for k, (ca, cb) in enumerate(ranges):
            lut = global_of[k].astype(global_dtype)
            args += [(seg_masks[k], staged, t, min(t + 25, cb), lut) for t in range(ca, cb, 25)]
        with process_pool(n_workers) as ex:
            list(ex.map(_relabel_chunk, args))

    # Keep the pipeline's usual names: neuron_001 remains neuron_001 when another identity reaches 1000.
    index = np.arange(n_total)
    data = {}
    for k, (ca, cb) in enumerate(ranges):
        df = seg_tracks[k]
        for m, lab in enumerate(labels_of[k]):
            g = int(global_of[k][lab])
            name = f"neuron_{g:03d}"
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
    destinations = [out_dir / 'tracks_stitched.h5']
    if tracks_out_fname is not None:
        destinations.append(Path(tracks_out_fname))
    for destination in destinations:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with atomic_output_path(destination) as staged:
            df_tracks.to_hdf(staged, key='df_with_missing', mode='w')

    timer.finish()
    pd.DataFrame(qc).to_csv(out_dir / 'qc_runs.csv', index=False)
    temporary = out_dir / 'segments.partial.npz'
    np.savez(temporary, bounds=np.array(bounds), ranges=np.array(ranges), anchor=anchor,
             n_global=n_global, neuron_name_width=3, min_iou=min_iou,
             **{f'global_of_{k:02d}': g for k, g in enumerate(global_of)},
             **{f'links_{k:02d}': l for k, l in enumerate(links_all, start=1)}, **reid_info, **carry_info,
             n_total=n_total, segment_masks=np.array([str(Path(m).relative_to(out_dir)) for m in seg_masks]),
             blend_traces=True, shared_overlap='reference', shared_centre=shared_centre,
             shared_centre_tol=float(shared_centre_tol))
    temporary.replace(out_dir / manifest_name)
    logger.info(f"Reference runs complete: {len(bounds)} runs ({sum(row['cached'] for row in qc)} cached), "
                f"{n_global} neurons, {end - start} volumes, {time.monotonic() - started:.1f}s")

    return masks_out_fname, df_tracks


def _npy_header(stream, size):
    """Read the shape and dtype and check the declared payload fits in the file or NPZ member."""
    from math import prod
    from numpy.lib import format
    version = format.read_magic(stream)
    reader = {(1, 0): format.read_array_header_1_0, (2, 0): format.read_array_header_2_0}[version]
    shape, _, dtype = reader(stream)
    if not dtype.hasobject and stream.tell() + prod(shape) * dtype.itemsize != size:
        raise ValueError(f"Truncated or inconsistent NPY payload for shape {shape}")
    return shape, dtype


def _member_header(archive, name):
    member = archive.getinfo(name + '.npy')
    with archive.open(member) as stream:
        return _npy_header(stream, member.file_size)


def _validate_run_placement(folder, spatial_shape, start, end, first_pass=False):
    from zipfile import ZipFile
    shapes = reference_labels_path(folder / ('masks_ref' if first_pass else 'masks_ref_shared'))
    if shapes.suffix == '.npy':
        with shapes.open('rb') as stream:
            shape, dtype = _npy_header(stream, shapes.stat().st_size)
    else:
        with ZipFile(shapes) as archive:
            shape, dtype = _member_header(archive, 'labels')
    if shape != spatial_shape or dtype.kind not in 'iu':
        raise ValueError(f"Invalid reference labels in {shapes}: {shape}, {dtype}")

    with ZipFile(folder / 'motion.npz') as motion, motion.open('start.npy') as stream:
        shape, dtype = _npy_header(stream, motion.getinfo('start.npy').file_size)
        if first_pass and motion.testzip() is not None:
            raise ValueError(f"Corrupt motion in {folder}")
        if shape != () or dtype.kind not in 'iu' or np.frombuffer(stream.read(), dtype=dtype).item() != start:
            raise ValueError(f"Invalid motion start in {folder}")
    with ZipFile(folder / 'mask_shifts.npz') as shifts:
        labels, dtype = _member_header(shifts, 'labels')
        if len(labels) != 1 or dtype.kind not in 'iu':
            raise ValueError(f"Invalid mask labels in {folder}")
        time_masks = (end - start, labels[0])
        fields = [('shifts', (*time_masks, 2), 'fiu'), ('ok', time_masks, 'b'),
                  ('overlap', time_masks, 'b'), ('shifts_z', time_masks, 'fiu')]
        if first_pass:
            fields.append(('quality', time_masks, 'fiu'))
            if shifts.testzip() is not None:
                raise ValueError(f"Corrupt mask shifts in {folder}")
        for key, expected, kinds in fields:
            if key == 'shifts_z' and 'shifts_z.npy' not in shifts.namelist():
                continue
            shape, dtype = _member_header(shifts, key)
            if key == 'shifts_z' and (shape == (0,) or (shape == () and dtype.hasobject)):
                continue  # RunPlacement treats an empty array or None as disabled axial shifts.
            if shape != expected or dtype.kind not in kinds:
                raise ValueError(f"Invalid {key} in {folder}: {shape}, {dtype}; expected {expected}")


def _placement_thresholds(folder):
    """The thresholds used to propagate this run, or None for a run predating the record."""
    import json
    path = folder / 'run_params.json'
    try:
        with path.open() as stream:
            params = json.load(stream)['params']
        if not isinstance(params, dict):
            raise ValueError("params must be a mapping")
        thresholds = {}
        for key in ('min_kept_fraction', 'max_overlap_fraction'):
            value = params.get(key, 0.5)
            if isinstance(value, bool) or not 0 <= float(value) <= 1:
                raise ValueError(f"{key} must be a fraction between 0 and 1, got {value!r}")
            thresholds[key] = float(value)
        return thresholds
    except FileNotFoundError:
        return None
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid placement parameters in {path}: {exc}") from exc


def _uses_saved_shifts(placement, voxels, offset, all_volumes=False):
    return placement != 'rounded' or voxels != 'per_volume' or bool(all_volumes) or offset is not None


def _shift_replay_unavailable(manifest):
    if any(f.startswith('carried_') for f in manifest.files):
        return "carried masks have no saved motion"
    if (str(manifest.get('shared_overlap', 'reference')) != 'reference'
            or any(not Path(name).name.startswith('masks_shared') for name in manifest['segment_masks'])):
        return "replay needs shared mask shapes propagated from the reference"
    return None


def validate_segment_manifest(refseg_dir, n_frames, from_shifts=False):
    """Check the manifest and the run products needed for step 4, before replacing any trace outputs."""
    from zipfile import BadZipFile
    from tables import HDF5ExtError
    manifest = Path(refseg_dir) / 'segments.npz'
    try:
        with np.load(manifest) as s:
            bounds, ranges = s['bounds'], s['ranges']
            n = len(bounds)
            total, n_global = int(s['n_total']), int(s['n_global'])
            if (not n or bounds.shape != (n, 4) or ranges.shape != (n, 2)
                    or total != n_frames or n_global < 0 or s['segment_masks'].shape != (n,)
                    or len(set(s['segment_masks'])) != n
                    or bounds.dtype.kind not in 'iu' or ranges.dtype.kind not in 'iu'):
                raise ValueError(f"inconsistent run bounds, mask paths or volume count (step 4 expects {n_frames})")
            if (ranges[0, 0] != 0 or ranges[-1, 1] != total or (ranges[:, 0] >= ranges[:, 1]).any()
                    or not np.array_equal(ranges[:-1, 1], ranges[1:, 0])
                    or (bounds[:, 2] > ranges[:, 0]).any() or (bounds[:, 3] < ranges[:, 1]).any()
                    or (bounds[:, 2] < 0).any() or (bounds[:, 3] > total).any()):
                raise ValueError("the stitched run ranges do not cover the recording")
            if not bool(s['blend_traces']):
                raise ValueError("manifest does not declare blended run outputs")
            with pd.HDFStore(manifest.parent / 'tracks_stitched.h5', mode='r') as tracks:
                keys = tracks.keys()
                if len(keys) != 1:
                    raise ValueError("Expected one stitched tracks table")
                table = tracks.get_storer(keys[0])
                rows = table.nrows if table.is_table else table.group.axis1.shape[0]
                columns = tracks.select(keys[0], start=0, stop=0).columns
                if rows != total or (len(columns) and 'raw_segmentation_id' not in columns.get_level_values(-1)):
                    raise ValueError("Invalid stitched tracks or frame count")
            read_thresholds = from_shifts and not _shift_replay_unavailable(s)
            for k, name in enumerate(s['segment_masks']):
                lut = s[f'global_of_{k:02d}']
                if (lut.ndim != 1 or not len(lut) or lut.dtype.kind not in 'iu' or lut[0] != 0
                        or np.any((lut < 0) | (lut > n_global))):
                    raise ValueError(f"invalid global identity map in run {k + 1}")
                path = resolve_zarr_path(manifest.parent / str(name))
                if read_thresholds:
                    _placement_thresholds(path.parent)
                if not path.exists():
                    raise FileNotFoundError(path)
                masks = zarr_reader_folder_or_zipstore(path)
                if len(masks.shape) != 4 or masks.shape[0] != total or min(masks.shape[1:]) < 1:
                    raise ValueError(f"{path} has incompatible shape {masks.shape}")
                if masks.dtype.kind not in 'iu':
                    raise ValueError(f"{path} has invalid label dtype {masks.dtype}")
                if path.name.startswith('masks_shared') and str(s.get('shared_overlap', 'reference')) == 'reference':
                    _validate_run_placement(path.parent, masks.shape[1:], *bounds[k, 2:])
    except (OSError, KeyError, ValueError, TypeError, IndexError, AttributeError, BadZipFile, HDF5ExtError, EOFError) as exc:
        raise ValueError(f"Incomplete reference segmentation at {manifest}. Restore the complete step-1 "
                         f"reference_segmentation folder or rerun step 1 before extracting traces. {exc}") from exc


def segment_split_volumes(refseg_dir, manifest_name='segments.npz') -> Optional[dict]:
    """
    For write_reference_tracklets_using_config: neuron name -> volumes where a new tracklet starts (every segment
    boundary), if refseg_dir holds a segment-wise run; else None.
    """
    f = Path(refseg_dir) / manifest_name
    if not f.exists():
        return None
    s = np.load(f)
    cuts = [int(r[0]) for r in (s['ranges'] if 'ranges' in s.files else s['bounds'])[1:]]
    n_global = int(s['n_global'])
    width = int(s['neuron_name_width']) if 'neuron_name_width' in s else max(3, len(str(n_global)))
    return {f"neuron_{g:0{width}d}": cuts for g in range(1, n_global + 1)}


def segment_blend_weights(bounds, ranges, n_total: int) -> np.ndarray:
    """
    (n_segments, n_total) crossfade weights of the runs (bounds: (core start, core end, run start, run end)): 1 where
    only one run covers a volume; in the overlap of runs k - 1 and k a linear crossfade from k - 1 to k between
    max(overlap start, middle of run k - 1) and min(overlap end, middle of run k) (middle-anchored runs with overlap =
    segment length: from one middle to the next, crossing where the stitched output switches). Without room for a
    crossfade, a switch at the stitched one (ranges). The weights sum to 1 wherever a run covers the volume (at most
    two runs overlap: overlap <= segment length).
    """
    t = np.arange(n_total, dtype=float)
    mids = [(b[2] + b[3]) / 2 for b in bounds]
    w = np.zeros((len(bounds), n_total))
    for k, b in enumerate(bounds):
        w[k, int(b[2]):int(b[3])] = 1
    for k in range(1, len(bounds)):
        s, e = int(bounds[k][2]), int(bounds[k - 1][3])
        if e <= s:
            continue
        a, z = max(s, mids[k - 1]), min(e - 1, mids[k])
        if z > a:
            f = np.clip((t[s:e] - a) / (z - a), 0, 1)
        else:
            f = (t[s:e] >= int(ranges[k][0])).astype(float)
        w[k, s:e] *= f
        w[k - 1, s:e] *= 1 - f
    return w


def _run_props_one_volume(lab, red, green, n_labels):
    """Per local label (0..n_labels-1) in one volume: voxel count, red and green sums, geometric centroid, and the
    red / green weighted centroids (as regionprops 'weighted_centroid'), from the voxels with a label."""
    idx = np.flatnonzero(lab)
    zyx = np.unravel_index(idx, lab.shape)
    lab = lab.ravel()[idx]
    cnt = np.bincount(lab, minlength=n_labels)[:n_labels].astype(np.float64)
    out = dict(area=cnt)
    with np.errstate(invalid='ignore', divide='ignore'):
        out['c'] = np.stack([np.bincount(lab, weights=c, minlength=n_labels)[:n_labels] / cnt for c in zyx], 1)
        for key, image in [('red', red), ('green', green)]:
            if image is not None:
                v = image.ravel()[idx].astype(np.float64)
                out[key] = np.bincount(lab, weights=v, minlength=n_labels)[:n_labels]
                out['c_' + key] = np.stack([np.bincount(lab, weights=c * v, minlength=n_labels)[:n_labels] / out[key]
                                            for c in zyx], 1)
    return out


TRACE_PLACEMENTS = ('rounded', 'subpixel')
TRACE_VOXELS = ('per_volume', 'fixed')


class RunPlacement:
    """
    A run's masks as the traces step measures them without its label video: the propagated shapes (masks_ref_shared.npz,
    or masks_ref.npz for per-segment shapes; regionprops order = mask_shifts.npz labels), the saved continuous shifts
    (mask_shifts.npz shifts (y, x), shifts_z) and the gate (ok | overlap, as propagate_shared_masks), so that each
    volume's sums can be taken with the masks at their continuous (sub-pixel) place (volume_props).
    Only runs propagated from their reference masks (shared_overlap 'reference', the default; no carried masks: their
    motion is not saved) can be measured this way.
    """

    def __init__(self, seg_dir, shapes_fname: str):
        from skimage.measure import regionprops
        seg_dir = Path(seg_dir)
        ms = np.load(seg_dir / 'mask_shifts.npz', allow_pickle=True)
        masks_ref = load_reference_labels(seg_dir / shapes_fname)
        props = regionprops(masks_ref)
        self.labels = np.asarray(ms['labels'], dtype=np.int64)
        if [p.label for p in props] != list(self.labels):
            raise NotImplementedError(f"{seg_dir / shapes_fname}: its masks are not the run's labels (carried masks, or "
                             f"shared_overlap 'volume'?); sub-pixel traces need the propagated reference masks")
        self.shape = masks_ref.shape
        self.coords = np.concatenate([p.coords for p in props]).astype(np.int64) if props else np.zeros((0, 3), int)
        self.ids = np.concatenate([np.full(len(p.coords), i) for i, p in enumerate(props)]) if props else np.zeros(0, int)
        self.sizes = np.array([len(p.coords) for p in props], dtype=np.int64)
        self.t0 = int(np.load(seg_dir / 'motion.npz')['start'])
        self.shifts = ms['shifts'].astype(np.float64)
        sz = ms['shifts_z'] if 'shifts_z' in ms.files else None
        self.shifts_z = sz.astype(np.float64) if sz is not None and sz.ndim == 2 else None
        self.ok = ms['ok'] | ms['overlap']
        self.n_labels = int(self.labels.max()) + 1 if len(self.labels) else 1

    def gate(self, i: int, max_overlap_fraction: float = 0.5, min_kept_fraction: float = 0.5, saved_mask=None):
        """
        Volume i of the run (0-based): the rounded moved voxels (flat indices, -1 outside the volume), whether each
        voxel is the mask's own (claimed by no other kept mask) and the masks left out - exactly as
        place_masks_without_overlap decides them, so the gate (which neurons are measured) is the pipeline's.
        """
        n = len(self.labels)
        dz = np.zeros(n, dtype=np.int64) if self.shifts_z is None else \
            np.round(np.nan_to_num(self.shifts_z[i])).astype(np.int64)
        sh = np.round(np.nan_to_num(self.shifts[i])).astype(np.int64)
        q = self.coords + np.stack([dz, sh[:, 0], sh[:, 1]], 1)[self.ids]
        inside = np.all((q >= 0) & (q < np.array(self.shape)), axis=1)
        flat = np.full(len(q), -1, dtype=np.int64)
        flat[inside] = np.ravel_multi_index(tuple(q[inside].T), self.shape)
        if saved_mask is not None:
            # A recordless run already resolved overlaps and edges in its propagated label video.
            own = inside.copy()
            own[inside] = saved_mask.ravel()[flat[inside]] == self.labels[self.ids[inside]]
            kept = np.bincount(self.ids[own], minlength=n) > 0
            return flat, own, kept
        use = self.ok[i].copy()
        dropped = np.zeros(n, dtype=bool)
        size = int(np.prod(self.shape))
        for _ in range(2):   # as place_masks_without_overlap: a second pass without the dropped masks
            act = use[self.ids] & ~dropped[self.ids] & inside
            count = np.bincount(flat[act], minlength=size)
            shared = np.bincount(self.ids[act & (count[np.maximum(flat, 0)] > 1)], minlength=n)
            new_drop = use & ~dropped & (shared > max_overlap_fraction * self.sizes)
            if not new_drop.any():
                break
            dropped |= new_drop
        own = inside & (count[np.maximum(flat, 0)] == 1) & use[self.ids] & ~dropped[self.ids]
        n_own = np.bincount(self.ids[own], minlength=n)
        dropped |= use & ~dropped & (n_own < min_kept_fraction * self.sizes)
        own &= ~dropped[self.ids]   # a mask left out for keeping too few voxels: they stay unassigned (no recount)
        return flat, own, use & ~dropped

    def volume_props(self, i: int, vols: list, placement: str = 'subpixel', voxels: str = 'fixed',
                     subpixel_z: bool = False, max_overlap_fraction: float = 0.5, min_kept_fraction: float = 0.5,
                     saved_mask=None):
        """
        Volume i of the run: per local label (0 .. n_labels - 1) the voxel count, the sum of each volume in vols
        (red [, green]), the geometric centroid and the weighted centroids (as _run_props_one_volume).
        placement 'rounded': the masks moved by the rounded shift (the label video's voxels); 'subpixel': each mask
        voxel sampled at its continuous place (linear interpolation in y, x; in z too with subpixel_z, otherwise the
        rounded z shift), so the sum changes smoothly as the mask moves instead of stepping when the rounding flips.
        voxels 'per_volume': the voxels the label video gives the mask in this volume (voxels another moved mask also
        claims belong to neither; flickers where neighbours' rounded shifts differ); 'fixed': all of the mask's voxels
        in every volume (overlaps were resolved once, in the run's reference), so the count only changes where the
        mask leaves the volume. Voxels whose place lies outside the volume are left out (not edge-replicated),
        except with subpixel_z: a continuous z less than half a plane beyond the first / last plane is clipped to
        that plane (where the rounded z would still keep it); farther out the voxel is left out.
        Masks the gate leaves out (not ok, or lost to overlaps / the edge as place_masks_without_overlap) get area 0.
        """
        from scipy import ndimage
        if placement not in TRACE_PLACEMENTS or voxels not in TRACE_VOXELS:
            raise ValueError(f"placement must be in {TRACE_PLACEMENTS}, voxels in {TRACE_VOXELS}")
        flat, own, kept = self.gate(i, max_overlap_fraction, min_kept_fraction, saved_mask)
        n_l = self.n_labels
        if voxels == 'per_volume':
            sel = own
        else:
            sel = kept[self.ids] & (flat >= 0)
        if placement == 'subpixel':
            sh = np.nan_to_num(self.shifts[i])
            if self.shifts_z is None:
                dz = np.zeros(len(self.labels))
            else:
                dz = np.nan_to_num(self.shifts_z[i])
                dz = dz if subpixel_z else np.round(dz)
            pos = self.coords + np.stack([dz, sh[:, 0], sh[:, 1]], 1)[self.ids]
            if subpixel_z:
                # a continuous z less than half a plane outside the first / last plane reads that plane (otherwise
                # the whole plane of the mask would drop out: a 33 - 50% area step for 2 - 3 plane masks); farther out
                # the voxel is outside, as with the rounded z
                z_in = (pos[:, 0] >= -0.5) & (pos[:, 0] < self.shape[0] - 0.5)
                pos[:, 0] = np.clip(pos[:, 0], 0, self.shape[0] - 1)
            else:
                z_in = np.ones(len(pos), bool)
            in_bounds = z_in & np.all((pos >= 0) & (pos <= np.array(self.shape) - 1), axis=1)
            sel = (kept[self.ids] if voxels == 'fixed' else own) & in_bounds
            pos = pos[sel]
            values = [ndimage.map_coordinates(v if v.dtype == np.float32 else np.asarray(v, dtype=np.float32),
                                              pos.T, order=1, mode='constant',
                                              cval=0.0).astype(np.float64) for v in vols]
        else:
            pos = np.stack(np.unravel_index(flat[sel], self.shape), 1).astype(np.float64)
            values = [np.asarray(v).ravel()[flat[sel]].astype(np.float64) for v in vols]
        lab = self.labels[self.ids[sel]]
        cnt = np.bincount(lab, minlength=n_l)[:n_l].astype(np.float64)
        out = dict(area=cnt)
        with np.errstate(invalid='ignore', divide='ignore'):
            out['c'] = np.stack([np.bincount(lab, weights=pos[:, j], minlength=n_l)[:n_l] / cnt for j in range(3)], 1)
            for name, v in zip(('red', 'green'), values):
                out[name] = np.bincount(lab, weights=v, minlength=n_l)[:n_l]
                out['c_' + name] = np.stack([np.bincount(lab, weights=pos[:, j] * v, minlength=n_l)[:n_l] / out[name]
                                             for j in range(3)], 1)
        return out


def camera_offset(video, n_samples: int = 20, percentile: float = 10) -> float:
    """
    A constant offset of a recording (camera offset + dark background per voxel): the median over n_samples evenly
    spaced volumes of each volume's percentile (on every 4th pixel). Constant in time on purpose: a per-volume
    background would carry the global brightness fluctuations and its own noise into every trace.
    """
    T = video.shape[0]
    ts = np.unique(np.linspace(0, T - 1, min(n_samples, T)).astype(int))
    # NaN voxels (float recordings) are ignored; a volume without any finite voxel does not vote
    levels = [np.nanpercentile(np.asarray(video[t], dtype=np.float32)[:, ::4, ::4], percentile) for t in ts]
    levels = [v for v in levels if np.isfinite(v)]
    if not levels:
        raise ValueError(f"No camera offset: none of {len(ts)} sampled volumes has a finite voxel")
    return float(np.median(levels))


# Which neuron x boundary pairs the crossfade gate leaves to one run (blend_segment_traces blend_gate)
BLEND_GATES = ('xy_median', 'xy_median_and_z', '3d_per_volume')
# xy_median_and_z: the runs also disagree where their median z distance over the crossfade is at least this (planes)
BLEND_GATE_MAX_DZ = 1.0
# Level matching of the runs (blend_segment_traces level_match, opt-in): a neuron x boundary needs at least this many
# volumes measured by both runs, and a ratio of the runs' median levels within [1 / max, max]; otherwise it is left
# unmatched (beyond 25%, the runs' traces are much less correlated: see blend_segment_traces)
LEVEL_MATCH_MIN_VOLUMES = 10
LEVEL_MATCH_MAX_RATIO = 1.25
# How the traces step measures and blends the runs' masks (traces config reference_traces overrides these key by key).
# offset 'auto' (2026-12-10): the camera offset of each video (~100 on the muscle-beads recording; preprocessing
# without a background image keeps it) instead of the flat reset_background_per_pixel (75) subtracted later, which
# left ~25 counts of offset per voxel in every mask and shrank dR/R by ~20%
DEFAULT_REFERENCE_TRACES = dict(placement='subpixel', voxels='fixed', blend_gate='xy_median', offset='auto')
# The label videos' voxels (the traces before 2026-12-06; the only mode for carried masks)
LABEL_VIDEO_TRACES = dict(placement='rounded', voxels='per_volume')


def _blend_source_labels(refseg_dir, assigned, index, n_global):
    """Raw mask label to measure for each final neuron and frame, including unobserved stitched masks."""
    if assigned is None:
        return pd.DataFrame({f'neuron_{g:03d}': g for g in range(1, n_global + 1)}, index=index)

    assigned = assigned.reindex(index)
    result = assigned.fillna(0).to_numpy(dtype=int, copy=True)
    original_path = refseg_dir / 'tracks_stitched.h5'
    if assigned.shape[1] == 0 or not original_path.is_file():
        # Older outputs without the original tracks cannot distinguish an edit from a gap.
        return pd.DataFrame(result, index=index, columns=assigned.columns)
    original = pd.read_hdf(original_path)
    if original.empty:
        return pd.DataFrame(result, index=index, columns=assigned.columns)
    original = original.xs('raw_segmentation_id', axis=1, level=1).reindex(index)
    original_ids = {int(name.split('_')[-1]) for name in original.columns}

    # -2: the stitched run lacked this mask. -1: it existed, but its assignment was removed.
    # Nonnegative entries identify the assigned column, which may change between frames.
    owner = np.full((len(index), n_global + 1), -2, dtype=np.int32)
    src = original.fillna(0).to_numpy(dtype=int)
    rows, cols = np.nonzero((src > 0) & (src <= n_global))
    owner[rows, src[rows, cols]] = -1
    rows, cols = np.nonzero((result > 0) & (result <= n_global))
    owner[rows, result[rows, cols]] = cols

    # Process one raw identity at a time; a long recording need not retain additional
    # frame-by-neuron tables for the previous and following assignments.
    column_for_id = {int(name.split('_')[-1]): j for j, name in enumerate(assigned.columns)}
    guesses = np.zeros_like(result)
    for g in range(1, n_global + 1):
        history = owner[:, g]
        missing = np.flatnonzero(history == -2)
        if not len(missing):
            continue
        known = np.flatnonzero(history != -2)
        if len(known):
            where = np.searchsorted(known, missing)
            before = history[known[np.maximum(where - 1, 0)]]
            after = history[known[np.minimum(where, len(known) - 1)]]
            # Do not infer identity through a deletion or a boundary with two different owners.
            agreed = (before == after) & (before >= 0)
            times, destinations = missing[agreed], before[agreed]
        elif g in original_ids and g in column_for_id:
            # This mask is only ever seen in a secondary run; its unedited final name still exists.
            times, destinations = missing, np.full(len(missing), column_for_id[g])
        else:
            continue
        # Around a merge, two unobserved masks could both plausibly belong to one final neuron.
        # Mark a collision ambiguous, and always prefer any recorded assignment.
        guesses[times, destinations] = np.where(guesses[times, destinations] == 0, g, -1)
    take = (result == 0) & (guesses > 0)
    result[take] = guesses[take]
    return pd.DataFrame(result, index=index, columns=assigned.columns)


def blend_segment_traces(refseg_dir, df_red: pd.DataFrame, df_green: Optional[pd.DataFrame], red_video, green_video,
                         coords=('z', 'x', 'y'), max_dist: float = 3.0, n_workers: int = 4,
                         placement: str = 'subpixel', voxels: str = 'fixed', subpixel_z: bool = False,
                         offset=None, max_overlap_fraction: float = 0.5, min_kept_fraction: float = 0.5,
                         all_volumes: Optional[bool] = None, assigned_sources: Optional[pd.DataFrame] = None,
                         z_to_xy_ratio: float = 1.0, blend_gate: str = 'xy_median', level_match: bool = False,
                         qc=None, level_qc=None, measure_stitched=None, published_gaps=None):
    """
    Crossfade the traces of overlapping segment runs instead of switching at one volume (traces step).
    Sparse requests match full ones using the full overlap for each gate and the full assignment history for ownership.
    Limits of a sparse request: a neuron gets new columns only if it is present in a requested volume (a full
    request also adds them, with area 0, for a neuron present only elsewhere), and df_green must list the volumes
    in the order of df_red (as step 4 builds them).

    In every volume covered by two runs (the overlaps of the middle-anchored runs), each run's masks of a neuron (its
    shared shape, moved by that run's tracking; segment_XX/masks_shared.zarr.zip over the whole run) give an area, red and
    green sums and weighted centroids; these are averaged with the crossfade weights (segment_blend_weights;
    renormalised where only one run has the neuron). Where two runs place a neuron more than max_dist px apart in the
    plane (median over their crossfade), they disagree on where it is (one may follow a neighbour): there only the run
    with the larger weight is kept (middle-anchored runs: the run of the stitched output), for that neuron and
    boundary. A gate per volume flickers in and out of the blend (worm13: large steps 1.59 instead of 1.47).
    The label video (reindexed masks) stays the stitched one, and a neuron is measured only in the volumes where it
    has a mask there (df_red as passed in: step 4's measurement of that video), so the traces and the masks the GUI
    shows always cover the same volumes (2026-12-10: before, a neuron that only one of two overlapping runs has, e.g.
    at the end of its carry, kept a trace up to half an overlap past the run switch; muscle beads cap 400: 284 of 559
    neurons, median 74 volumes each).
    blend_gate (traces config reference_traces; BLEND_GATES): 'xy_median' (default; the gate above), 'xy_median_and_z'
    (also gated where the median |dz| over the crossfade is >= BLEND_GATE_MAX_DZ planes, i.e. the runs place the
    neuron in different planes; no per-volume term) or '3d_per_volume' (the variant of 2026-12-07, 901122dc: the
    distance in 3D with z converted to lateral px by z_to_xy_ratio, gated on the median and also in every single
    volume where it exceeds max_dist; on two 450-volume test crops this gated 26 instead of 4 / 13 instead of 0
    neuron x boundary pairs and turned smooth crossfades into one-volume switches: Leifer crop red steps > 5% 3 -> 12,
    7 neurons stepping together at one volume).

    Why (2026-12-05, worm13, red traces from the same masks): with one switch volume 11.8% of the neurons step > 5% at
    each switch (control volumes: 2.5%), all in the same volume; crossfaded, 0.9%. Large steps per neuron and 100
    volumes 2.04 -> 1.47: averaging two independently tracked masks also halves each run's 1-px mask moves. L24
    worm6: 11.9% -> 1.5% (control 1.7%), large steps 2.92 -> 2.50, near-pair crosstalk 0.196 -> 0.184.

    df_red / df_green: the step-4 traces (columns (neuron_XXX, area / z / x / y / intensity_image / label), index the
    volumes), changed in place in the blended volumes and returned. df_green / green_video None: single channel.
    With measure_stitched, only df_red.index is needed. The callback reads the stitched tables, taking an optional
    boolean frame-by-final-name table where a run supplies the signal and only the displayed area is needed.
    coords: the names of the centroid columns for the array axes 0, 1, 2 (as in the traces step).
    max_overlap_fraction / min_kept_fraction: thresholds for stand-alone replay without a parameter record or saved label video.
    published_gaps: for curation, previously measured (volume, raw label, directly assigned) samples outside the
        displayed masks. Direct step-4 extraction uses the displayed-mask gate throughout.

    placement / voxels: 'subpixel' / 'fixed' (default, DEFAULT_REFERENCE_TRACES) or 'rounded' / 'per_volume'
    (LABEL_VIDEO_TRACES: the label videos' voxels, measured only in the blended volumes; the other volumes keep the
    step-4 values, which come from the same label video). Measuring from the saved shifts instead of the label videos
    (anything but 'rounded' / 'per_volume', or all_volumes): every volume any run covers is measured, each run's
    masks at their place in that volume (RunPlacement.volume_props: placement 'subpixel' samples the mask voxels at the
    continuous shift; voxels 'fixed' keeps every mask voxel in every volume), then crossfaded as above. Why (2026-12-06,
    flow_tests/jumps): with the rounded shift a mask jumps by a whole pixel when the rounding flips (dy ~ 0.5 toggles
    between 0 and 1), and a 1-px move changes the sum by a median 2% (p90 5 - 6%): sub-pixel sums of the same masks
    halve the steps > 5% of the runs (12 EMCCD runs: median -51%); and on CMOS recordings, where the camera offset is
    ~70% of the summed intensity, voxels flickering in and out of a mask with its neighbours' rounding (per-volume
    overlaps) made half of the steps. The gate (which neurons are measured where) uses the pipeline's rules and the
    same crossfade window in every mode; its distances come from each mode's own centroids, so with sub-pixel / fixed
    voxels a few neuron x boundaries are gated differently (worm1: 8 vs 9, worm10: 4 vs 9 with the old window).
    offset: None (default: raw sums, as before), a number, or 'auto' (camera_offset of each video): subtracted per
    voxel from the sums (intensity_image = sum(raw - offset)), so that ratios / dF/F are not diluted by the offset.
    Note that relative steps and noise of such traces are larger (the offset no longer pads the denominator). With
    an offset every volume is measured from the saved shifts (as all_volumes), so that it is subtracted everywhere.
    The pipeline default (DEFAULT_REFERENCE_TRACES) is 'auto'; this function's default stays None.
    level_match (default False, opt-in; only with an offset): two runs measure the same neuron at slightly different
    levels (their shared shapes and placements differ), and the crossfade turns each difference into a ramp over the
    overlap. With level_match, per channel, neuron and boundary, the offset-subtracted sums of the later run are scaled
    by the ratio of the two runs' medians over the volumes both measure in the crossfade, chained outwards from the
    middle run (which keeps its level). Not matched (factor 1): gated neuron x boundaries, fewer than
    LEVEL_MATCH_MIN_VOLUMES common volumes, non-positive medians, or a ratio beyond LEVEL_MATCH_MAX_RATIO. A request
    for some volumes also reads the signal of every crossfade, so that its factors equal those of a full request.
    Off by default (2026-12-10; muscle beads cap 400, static markers, and 561 worm1, single-channel GCaMP): the run
    differences are small (median 1.4%, 90th percentile 8% per neuron x boundary), reproducible (first vs second half
    of the crossfade: median 0.3% apart) and multiplicative (held-out residual 1.6% -> 0.5%), but the traces barely
    change (cap 400 red and green slow sd -8%, dR/R unchanged; worm1 unchanged), and the ~3% of neuron x boundaries
    with factors beyond 25% have much less correlated runs (0.86-0.94 against 0.995): possibly different cells, whose
    jump matching would hide.
    level_qc: a list that receives one row per neuron x boundary measured by both runs (switch volume, the step-1
    stitched neuron (before curation renames), factor per channel, common volumes, status: matched / gated /
    few_volumes / not_positive / out_of_range); only with level_match. A large factor can also mean that the runs
    followed different cells less than max_dist px apart: check such neurons (step 4 writes these rows to
    4-traces/qc_level_match.csv).
    Runs with carried masks (and outputs of removed variants: per-segment shapes, shared_overlap 'volume'):
    NotImplementedError when measuring from the shifts; use LABEL_VIDEO_TRACES for them.
    """
    import concurrent.futures
    if blend_gate not in BLEND_GATES:
        raise ValueError(f"blend_gate must be one of {BLEND_GATES}, not {blend_gate!r}")
    refseg_dir = Path(refseg_dir)
    s = np.load(refseg_dir / 'segments.npz')
    if not ('blend_traces' in s.files and bool(s['blend_traces'])):
        if measure_stitched is not None:
            df_red, df_green = measure_stitched()
        return df_red, df_red.copy() if green_video is None else df_green
    # an offset is subtracted in every volume, so all volumes must be measured here (the label-video path only
    # measures the blended ones; the others would keep their raw sums and the trace would step at each overlap edge)
    from_shifts = _uses_saved_shifts(placement, voxels, offset, all_volumes)
    if placement not in TRACE_PLACEMENTS or voxels not in TRACE_VOXELS:
        raise ValueError(f"placement must be in {TRACE_PLACEMENTS}, voxels in {TRACE_VOXELS}")
    if from_shifts:
        reason = _shift_replay_unavailable(s)
        if reason:
            raise NotImplementedError(f"Traces from the saved shifts: {reason}")
    bounds, ranges = s['bounds'], s['ranges']
    n_total = int(s['n_total'])
    if qc is not None:
        qc.extend(dict(switch_volume=int(switch), neurons_not_blended=0, blend_gate=blend_gate,
                       placement=placement, voxels=voxels, subpixel_z=subpixel_z, offset=offset, crossfade=True)
                  for switch in ranges[1:, 0])
        if not qc:  # single run: still record how it was measured
            qc.append(dict(switch_volume=None, neurons_not_blended=0, blend_gate=blend_gate,
                           placement=placement, voxels=voxels, subpixel_z=subpixel_z, offset=offset, crossfade=True))
    w = segment_blend_weights(bounds, ranges, n_total)
    covered = (w > 0).sum(0) >= (1 if from_shifts else 2)
    hard_of = np.zeros(n_total, dtype=int)
    for k, (ca, cb) in enumerate(ranges):
        hard_of[ca:cb] = k
    n_g = int(s['n_global'])
    single = green_video is None
    vols = np.flatnonzero(covered)
    vols = vols[np.isin(vols, df_red.index.values)]
    if len(vols) == 0:
        # nothing to blend in the requested volumes, but the offset still applies to them (as in a full request)
        if measure_stitched is not None:
            df_red, df_green = measure_stitched()
        _subtract_offset(df_red, red_video, offset, 'red')
        if not single:
            _subtract_offset(df_green, green_video, offset, 'green')
        return df_red, df_red.copy() if single else df_green
    # Level matching (see the docstring) works on offset-subtracted sums, so it needs an offset; every run is measured
    # from the saved shifts then (from_shifts)
    matching = bool(level_match) and offset is not None and len(bounds) > 1
    channel_keys = ['red'] + ([] if single else ['green'])
    offsets = {}
    if offset is not None:
        offsets = {key: camera_offset(video) if offset == 'auto' else float(offset)
                   for key, video in zip(channel_keys, (red_video, green_video))}
    if qc is not None:
        for row in qc:
            row['level_match'] = matching
    # Measure geometry across the entire positive-weight overlap of each requested boundary (with level matching:
    # of every boundary, and its signal too, since a run's factor chains through the boundaries to the middle run)
    geometry = np.zeros(n_total, dtype=bool)
    geometry[vols] = True
    for left, right in zip(w, w[1:]):
        overlap = (left > 0) & (right > 0)
        if matching or overlap[vols].any():
            geometry |= overlap
    measure_vols = np.flatnonzero(geometry)
    requested = set(measure_vols) if matching else set(vols)
    keys = ['area', 'red', 'c', 'c_red'] + ([] if single else ['green', 'c_green'])
    # per run, global-labelled properties in its blended volumes (NaN where the run lacks the neuron)
    runs = []
    if from_shifts:
        runs = _run_props_from_shifts(refseg_dir, s, bounds, measure_vols, keys, n_g, red_video, green_video,
                                      n_workers, requested=requested,
                                      placement=placement, voxels=voxels, subpixel_z=subpixel_z,
                                      max_overlap_fraction=max_overlap_fraction,
                                      min_kept_fraction=min_kept_fraction)
    for k, b in enumerate(bounds if not from_shifts else []):
        lut = s[f'global_of_{k:02d}'].astype(np.int64)
        masks = zarr_reader_folder_or_zipstore(resolve_zarr_path(refseg_dir / str(s['segment_masks'][k])))
        ts = measure_vols[(measure_vols >= b[2]) & (measure_vols < b[3])]
        local = {t: i for i, t in enumerate(ts)}
        acc = {key: np.full((len(ts), n_g + 1) + ((3,) if key.startswith('c') else ()), np.nan) for key in keys}

        def one(t, masks=masks, lut=lut, acc=acc, local=local):
            p = _run_props_one_volume(np.asarray(masks[t]), np.asarray(red_video[t]) if t in requested else None,
                                      np.asarray(green_video[t]) if not single and t in requested else None, len(lut))
            present = (p['area'] > 0) & (lut > 0)
            present[0] = False
            for key in p:
                acc[key][local[t], lut[present]] = p[key][present]

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            list(ex.map(one, ts))
        runs.append((ts, acc))
        logging.info(f"Blending traces: segment {k}, {len(ts)} volumes")

    # weights per run and neuron (0 where the run lacks it); gate per neuron and boundary: if two neighbouring runs
    # place the neuron more than max_dist px apart in the plane (median over the overlap), only one of them counts
    # (blend_gate: see the docstring)
    Ws = [w[k][ts][:, None] * np.isfinite(acc['area']) for k, (ts, acc) in enumerate(runs)]
    n_gated = 0
    # level matching: link[k][key] scales run k to the level of run k - 1 (per neuron; 1 where not matched)
    link = [{key: np.ones(n_g + 1) for key in channel_keys} for _ in runs]
    n_matched, log_factors = 0, []
    for k in range(1, len(runs)):
        (ta, A), (tb, B) = runs[k - 1], runs[k]
        common, ia, ib = np.intersect1d(ta, tb, return_indices=True)
        delta = B['c'][ib] - A['c'][ia]     # (z, y, x) in voxels
        if blend_gate == '3d_per_volume':
            d = np.linalg.norm(delta * np.array([z_to_xy_ratio, 1.0, 1.0]), axis=-1)
        else:
            d = np.hypot(delta[..., 1], delta[..., 2])
        # the median over the crossfade only (both weights > 0): measured from the shifts, the runs also share
        # volumes where one of them has weight 0, and the gate must not depend on the mode (worm10 neuron_192, 2.83
        # px over 750 - 899 but > 3 px over the crossfade 751 - 843)
        both = np.isfinite(d) & ((w[k - 1][common] > 0) & (w[k][common] > 0))[:, None]

        def median_over_both(x):
            return np.array([np.median(x[both[:, g], g]) if both[:, g].any() else 0.0 for g in range(x.shape[1])])

        gated = median_over_both(d) > max_dist
        if blend_gate == 'xy_median_and_z':
            gated |= median_over_both(np.abs(delta[..., 0])) >= BLEND_GATE_MAX_DZ
        bad = both & gated[None, :]
        if blend_gate == '3d_per_volume':
            bad |= both & (d > max_dist)
        excluded = int(bad.any(axis=0).sum())
        n_gated += excluded
        if qc is not None:
            qc[k - 1]['neurons_not_blended'] = excluded
        if matching:
            crossfade = (w[k - 1][common] > 0) & (w[k][common] > 0)
            matched = _level_factors(A, B, ia, ib, crossfade, bad.any(axis=0), offsets, link[k], level_qc,
                                     int(ranges[k][0]))
            n_matched += matched
            log_factors.append(np.abs(np.log(link[k]['red'][link[k]['red'] != 1])))
            if qc is not None:
                qc[k - 1]['neurons_level_matched'] = matched
        # keep the run with the larger crossfade weight (on a tie, the run of the stitched output)
        wa, wb = w[k - 1][common], w[k][common]
        keep_b = ((wb > wa) | ((wb == wa) & (hard_of[common] == k)))[:, None]
        Ws[k - 1][ia] *= ~(bad & keep_b)
        Ws[k][ib] *= ~(bad & ~keep_b)
    if matching:
        # chain the factors outwards from the middle run, which keeps its level; scale the offset-subtracted sums
        mid = len(runs) // 2
        scale = [{key: np.ones(n_g + 1) for key in channel_keys} for _ in runs]
        for k in range(mid + 1, len(runs)):
            for key in channel_keys:
                scale[k][key] = scale[k - 1][key] * link[k][key]
        for k in range(mid - 1, -1, -1):
            for key in channel_keys:
                scale[k][key] = scale[k + 1][key] / link[k + 1][key]
        for (_, acc), sc in zip(runs, scale):
            for key in channel_keys:
                dark = offsets[key] * acc['area']
                acc[key] = sc[key][None] * (acc[key] - dark) + dark
        lf = np.concatenate(log_factors) if log_factors else np.zeros(0)
        logging.info(f"Level matching: {n_matched} neuron x boundaries matched (red |log factor| median "
                     f"{np.median(lf) if len(lf) else 0:.3f}, 90% {np.quantile(lf, 0.9) if len(lf) else 0:.3f})")
    # Drop geometry-only rows after computing the gate and before accumulating trace outputs.
    if len(measure_vols) != len(vols):
        for k, (ts, acc) in enumerate(runs):
            take = np.isin(ts, vols)
            runs[k] = ts[take], {key: acc[key][take] for key in keys}
            Ws[k] = Ws[k][take]
    run_rows = [np.searchsorted(vols, ts) for ts, _ in runs]
    out = {}
    for key in keys:
        total = np.zeros((len(vols), n_g + 1) + ((3,) if key.startswith('c') else ()))
        weights = np.zeros((len(vols), n_g + 1))
        for (_, acc), W, r in zip(runs, Ws, run_rows):
            # A present mask can have a valid area and zero signal, making its weighted
            # centroid undefined in just one channel. Normalize each property over its valid values.
            value = acc[key]
            finite = np.isfinite(value)
            usable = finite if value.ndim == 2 else finite.all(axis=2)
            weight = usable * W
            weights[r] += weight
            total[r] += np.where(finite, value, 0) * (weight if value.ndim == 2 else weight[..., None])
        with np.errstate(invalid='ignore', divide='ignore'):
            total /= weights if total.ndim == 2 else weights[..., None]
        out[key] = total
    absent = ~np.isfinite(out['area'])
    # Resolve identities before selecting the blended values. Curation can remove a raw mask,
    # split it, swap it with a neighbour, or move it into a newly named neuron.
    # (all volumes of the runs and of the saved assignments, which may extend past the runs)
    history = (pd.RangeIndex(n_total).union(assigned_sources.index) if assigned_sources is not None else vols)
    source = _blend_source_labels(refseg_dir, assigned_sources, history, n_g).loc[vols]
    if measure_stitched is not None:
        # Merged, hand-drawn and run-missing masks still need their stitched signal and weighted centroid.
        labels = source.to_numpy(dtype=int)
        available = (labels > 0) & (labels <= n_g) & ~absent[np.arange(len(vols))[:, None], labels.clip(0, n_g)]
        df_red, df_green = measure_stitched(pd.DataFrame(available, index=vols, columns=source.columns))
    rows = df_red.index.get_indexer(vols)
    # The incoming traces were measured from the stitched label video, which the GUI displays. A neuron is
    # measured only where its displayed mask exists: without this, a neuron that only one of two overlapping runs
    # has (e.g. at the end of its carry) kept a trace for up to half an overlap past the run switch, while the
    # GUI showed no mask there (muscle beads cap 400: 284 of 559 neurons, 27008 volumes, median 74 each).
    displayed = {}
    if published_gaps is not None and len(published_gaps):
        # A previously explicit assignment must still be explicit. A deleted one must not become an inferred gap.
        direct = published_gaps.get_level_values(2).astype(bool)
        historical = published_gaps.droplevel(2)
        inferred_gaps, assigned_gaps = historical[~direct], historical[direct]
        assigned = assigned_sources.reindex(vols)
    for name in source.columns:
        col = (name, 'area')
        area = df_red[col].to_numpy(dtype=float)[rows] if col in df_red.columns else np.zeros(len(vols))
        displayed[name] = np.nan_to_num(area) > 0
        if published_gaps is not None and len(published_gaps):
            # Before the displayed-mask gate, secondary runs could supply measured samples in natural gaps.
            # The current ownership history still excludes deletions and resolves swaps.
            pairs = pd.MultiIndex.from_arrays([vols, source[name]])
            displayed[name] |= pairs.isin(inferred_gaps) | (pairs.isin(assigned_gaps) & assigned[name].gt(0).to_numpy())
    n_trimmed = 0
    channels = [(df_red, 'red', red_video)]
    if not single:
        channels.append((df_green, 'green', green_video))
    for df, key, video in channels:
        if not len(df.columns) and len(source.columns):
            df.columns = pd.MultiIndex.from_tuples([], names=[None, None])
        for name in source.columns:
            labels = source[name].to_numpy(dtype=int)
            # If newer hand-drawn masks have IDs beyond the runs, preserve their stitched measurement.
            valid = (labels >= 0) & (labels <= n_g)
            t = np.flatnonzero(valid)
            g = labels[t]
            shown = displayed[name][t]
            blended = ~absent[t, g]
            if key == 'red':
                n_trimmed += int((blended & ~shown).sum())
            present = blended & shown
            if (name, 'area') not in df.columns and not present.any():
                continue
            # Displayed but missing from every run (should not happen): keep the stitched measurement
            keep = shown & ~blended
            props = {'area': out['area'][t, g], 'intensity_image': out[key][t, g],
                     'label': int(name.split('_')[-1])}
            for axis, coord in enumerate(coords):
                props[coord] = out['c_' + key][t, g, axis]
            for prop, values in props.items():
                col = (name, prop)
                if col not in df.columns:
                    df[col] = 0.0
                stitched = df.iloc[rows[t], df.columns.get_loc(col)].to_numpy(dtype=float)
                df.iloc[rows[t], df.columns.get_loc(col)] = np.where(present, values, np.where(keep, stitched, 0))
        _subtract_offset(df, video, offsets.get(key, offset), key)
    if single:
        df_green = df_red.copy()
    logging.info(f"Blended the traces of {len(runs)} segment runs in {len(vols)} volumes; {n_gated} neurons x "
                 f"boundaries not blended (runs > {max_dist} px apart; blend_gate {blend_gate!r}); "
                 f"{n_trimmed} neuron x volumes without a displayed mask left empty")
    return df_red, df_green


def _level_factors(A, B, ia, ib, crossfade, gated, offsets, out, level_qc=None, switch=None) -> int:
    """
    blend_segment_traces level matching, one boundary: per channel and neuron, the ratio of the medians of the
    offset-subtracted sums of run A (earlier) and run B over the crossfade volumes (crossfade, over the common volumes
    ia / ib) where both measure the neuron; written into out[key] (1 where not matched, see LEVEL_MATCH_*). A neuron
    counts as matched only if every channel is. Rows for level_qc (see blend_segment_traces). Returns the number of
    matched neurons.
    """
    import warnings
    ok_all = None
    factors, status, n_common = {}, None, None
    for key, o in offsets.items():
        a = A[key][ia] - o * A['area'][ia]
        b = B[key][ib] - o * B['area'][ib]
        ok = crossfade[:, None] & np.isfinite(a) & np.isfinite(b) & (A['area'][ia] > 0) & (B['area'][ib] > 0)
        with warnings.catch_warnings(), np.errstate(invalid='ignore', divide='ignore'):
            warnings.simplefilter('ignore', RuntimeWarning)
            ma = np.nanmedian(np.where(ok, a, np.nan), axis=0)
            mb = np.nanmedian(np.where(ok, b, np.nan), axis=0)
            f = ma / mb
        n = ok.sum(0)
        positive = (ma > 0) & (mb > 0) & np.isfinite(f)
        in_range = (f <= LEVEL_MATCH_MAX_RATIO) & (f >= 1 / LEVEL_MATCH_MAX_RATIO)
        good = (n >= LEVEL_MATCH_MIN_VOLUMES) & positive & ~gated & in_range
        good[0] = False
        # the first failing check per neuron (over the channels)
        st = np.select([gated, n < LEVEL_MATCH_MIN_VOLUMES, ~positive, ~in_range], ['gated', 'few_volumes',
                                                                                     'not_positive', 'out_of_range'],
                       'matched')
        status = st if status is None else np.where(status == 'matched', st, status)
        n_common = n if n_common is None else np.minimum(n_common, n)
        factors[key] = f
        ok_all = good if ok_all is None else ok_all & good
    for key, f in factors.items():
        out[key] = np.where(ok_all, f, 1.0)
    if level_qc is not None:
        for g in np.flatnonzero(n_common > 0):
            if g == 0:
                continue
            row = dict(switch_volume=switch, stitched_neuron=f"neuron_{g:03d}", status=str(status[g]),
                       common_volumes=int(n_common[g]))
            row.update({f"factor_{key}": float(f[g]) for key, f in factors.items()})
            level_qc.append(row)
    return int(ok_all.sum())


def _subtract_offset(df, video, offset, key):
    """blend_segment_traces: subtract a constant offset per voxel (offset 'auto': camera_offset of the video) from
    every neuron's intensity sum in df, in place."""
    if offset is None:
        return
    o = camera_offset(video) if offset == 'auto' else float(offset)
    for name in df.columns.get_level_values(0).unique():
        df[name, 'intensity_image'] -= o * df[name, 'area']
    df.attrs['subtracted_offset'] = o
    logging.info(f"Traces: offset {o:.1f} per voxel subtracted from the {key} sums")


def _run_props_from_shifts(refseg_dir, s, bounds, vols, keys, n_g, red_video, green_video, n_workers: int = 4,
                           requested=None, **kwargs):
    """For blend_segment_traces: per run, global-labelled properties (NaN where the run lacks the neuron) in the
    volumes of vols it covers, measured with RunPlacement.volume_props (kwargs go there). Read signal only for
    requested volumes, once per frame."""
    import concurrent.futures
    single = green_video is None
    places, luts, accs, local = [], [], [], []
    for k, b in enumerate(bounds):
        name = str(s['segment_masks'][k])
        path = resolve_zarr_path(refseg_dir / name)
        thresholds = _placement_thresholds(path.parent)
        masks = None
        if thresholds is None and path.exists():
            masks = zarr_reader_folder_or_zipstore(path)
        options = dict(kwargs, **(thresholds or {}))
        places.append((RunPlacement(path.parent, 'masks_ref_shared'), options, masks))
        logging.info(f"Measuring segment {k} from its saved shifts: {options}")
        luts.append(s[f'global_of_{k:02d}'].astype(np.int64))
        ts = vols[(vols >= b[2]) & (vols < b[3])]
        local.append({t: i for i, t in enumerate(ts)})
        accs.append((ts, {key: np.full((len(ts), n_g + 1) + ((3,) if key.startswith('c') else ()), np.nan)
                          for key in keys}))

    def one(t):
        vv = []
        if requested is None or t in requested:
            vv = [np.asarray(red_video[t])] + ([] if single else [np.asarray(green_video[t])])
            if kwargs.get('placement') == 'subpixel':   # one float copy per volume, shared by the runs covering it
                vv = [v.astype(np.float32) for v in vv]
        for k, b in enumerate(bounds):
            if not (b[2] <= t < b[3]):
                continue
            pl, options, masks = places[k]
            lut = luts[k]
            p = pl.volume_props(int(t) - pl.t0, vv, saved_mask=None if masks is None else masks[t], **options)
            m = min(len(lut), len(p['area']))
            present = np.zeros(len(lut), dtype=bool)
            present[:m] = (p['area'][:m] > 0) & (lut[:m] > 0)
            present[0] = False
            acc = accs[k][1]
            for key in acc.keys() & p.keys():
                acc[key][local[k][t], lut[present]] = p[key][:len(lut)][present]

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(one, vols))
    logging.info(f"Traces from the saved shifts: {len(vols)} volumes, {len(bounds)} runs")
    return accs
