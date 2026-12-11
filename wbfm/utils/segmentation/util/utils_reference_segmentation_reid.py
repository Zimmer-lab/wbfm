"""
Re-identification check of the links between segments of a segment-wise reference segmentation
(run_reference_segmentation_in_segments, link_reid=...).

The IoU links compare the propagated masks of two segments in their shared volumes, so a mask of the previous segment
that drifted off its neuron by the end of its chain is linked to whatever mask of the next segment it overlaps. Two
independent re-identification methods look at the masks near their own reference frames instead (where their
positions are accurate), so they do not see the drift:
    - 'superglue': the pipeline's global SuperGlue matcher (VGG features of the planes around each mask + positions),
      on frame pairs (reference of A, reference of B) and (volume a0 + j of A, volume b0 + j of B), j = 0, 2, ..., where
      a0, b0 are the volumes nearest each segment's reference frame; votes = number of frame pairs giving the pair.
    - 'barlow': zero-shot Barlow networks (fused image + position, barlow_track; not retrained), the embedding of every
      mask averaged over the same frames (each frame embedded in one forward), Hungarian on the cosine distance, kept
      if mutual nearest neighbours; votes = number of networks giving the pair.
Combination (combine_links): the IoU links are kept, except where all re-ID methods agree on a different partner
(override); masks without an IoU link are linked where all re-ID methods agree and the partner is free; IoU links that
one re-ID method contradicts are kept but flagged for review. With a single method, links are only flagged.

Why this rule (2026-12-04, emccd worm1 / worm12, visual checks of the disagreements): where they disagree with the
IoU links, SuperGlue alone was mostly wrong on visual checks (it matches look-alike neighbours in the dense head),
and the zero-shot Barlow ensemble is precise (98-100 % agreement with IoU where it links) but links only part of the
masks; agreement of both against IoU was right in the checked cases.
"""
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from wbfm.utils.segmentation.util.utils_reference_segmentation import load_reference_labels

BARLOW_NETWORK_FOLDER = ('/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/config_files/'
                         'round_shared_v1/trial_59')
BARLOW_NETWORKS = ('zimmer_1128', 'zimmer_1128_rep1', 'zimmer_1128_rep2', 'zimmer_1128_rep3', 'zimmer_1128_rep4',
                   'zimmer_1123', 'zimmer_1210')


def segment_frames(seg_dir, video, n_volumes: int = 5, step: int = 2) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Frames (volume (z, y, x) float32, mask centroids (n, 3) in the volume) of a segment near its reference frame: the
    reference with the reference centroids, then n_volumes volumes every `step` from the volume where the masks move
    least relative to the reference (the reference frame), with the masks at their propagated positions. The rows
    follow mask_shifts.npz['labels'].
    """
    from skimage.measure import regionprops
    seg_dir = Path(seg_dir)
    ms = np.load(seg_dir / 'mask_shifts.npz')
    t0 = int(np.load(seg_dir / 'motion.npz')['start'])
    props = {p.label: p for p in regionprops(load_reference_labels(seg_dir / 'masks_ref'))}
    cent = np.array([props[int(l)].centroid for l in ms['labels']], dtype=np.float64).reshape(-1, 3)
    shifts = ms['shifts']
    shifts_z = ms['shifts_z'] if 'shifts_z' in ms.files else np.zeros(shifts.shape[:2])
    n_t = shifts.shape[0]
    last = max(n_t - (n_volumes - 1) * step, 1)
    with np.errstate(invalid='ignore'):
        mag = np.nanmedian(np.linalg.norm(shifts[:last], axis=2), axis=1)
    a0 = int(np.nanargmin(np.where(np.isfinite(mag), mag, np.inf))) if np.isfinite(mag).any() else 0
    frames = [(np.load(seg_dir / 'ref_mean.npy').astype(np.float32), cent)]
    for i in range(a0, min(a0 + n_volumes * step, n_t), step):
        pos = cent + np.column_stack([np.nan_to_num(shifts_z[i]), np.nan_to_num(shifts[i])])
        frames.append((np.asarray(video[t0 + i]).astype(np.float32), pos))
    return frames


def superglue_votes(frames_a, frames_b, model=None, alpha: Optional[float] = None, z_depth: int = 3,
                    source_dtype=None) -> Dict[tuple, int]:
    """(i, j) -> number of frame pairs (frames_a[n], frames_b[n]) in which SuperGlue matches mask row i of A with
    row j of B. alpha: preprocessing gain for the VGG features. source_dtype: recording dtype before segment_frames
    promotes volumes to float32."""
    import os
    import torch
    from wbfm.utils.neuron_matching.class_reference_frame import ReferenceFrame
    from wbfm.utils.nn_utils.superglue import SuperGlueModel, SuperGlueUnpackerWithTemplate
    if model is None:
        from wbfm.utils.general.utils_hardcoded import load_hardcoded_neural_network_paths
        paths = load_hardcoded_neural_network_paths()['tracking_paths']
        model = SuperGlueModel.load_from_checkpoint(
            os.path.join(paths['model_parent_folder'], paths['global_tracking_model_name']), map_location='cpu',
            device='cpu')
    model.eval()
    unp = SuperGlueUnpackerWithTemplate(project_data=None)

    # segment_frames also promotes integer camera counts to floats. Only rescale floating-point sources here.
    volumes = [vol for frames in (frames_a, frames_b) for vol, _ in frames]
    float_source = (np.dtype(source_dtype).kind == 'f' if source_dtype is not None
                    else all(vol.dtype.kind == 'f' for vol in volumes))
    gain = float(alpha or 0.0236)
    if float_source:
        peak = max((float(vol.max()) for vol in volumes), default=0.)
        if peak > 0:
            # Keep a calibrated gain within the byte range. An absent or one-bit gain uses the shared peak.
            peak_gain = 255. / peak
            gain = peak_gain if alpha is None or peak * gain < 2 else min(gain, peak_gain)

    def frame(vol, locs):
        if float_source:
            raw = np.clip(vol * gain, 0, 255).astype(np.uint8)
        else:
            raw = np.clip(vol, 0, 65535).astype(np.uint16)
        f = ReferenceFrame(frame_ind=0, vol_shape=vol.shape, z_depth=z_depth, alpha_red=gain, _raw_data=raw)
        f.neuron_locs = np.asarray(locs, dtype=float)
        f.copy_neurons_to_keypoints_locs()
        f.encode_neurons_using_2d_network()
        return f

    votes = {}
    for (va, pa), (vb, pb) in zip(frames_a, frames_b):
        if len(pa) == 0 or len(pb) == 0:
            continue
        d0, k0, s0 = unp.unpack_frame(frame(va, pa))
        d1, k1, s1 = unp.unpack_frame(frame(vb, pb))
        data = unp.pack_data_dict([], d0, d1, torch.tensor((1, 1) + tuple(va.shape)), k0, k1, s0, s1)
        data = {k: (v if torch.is_tensor(v) else torch.tensor(v)).unsqueeze(0) for k, v in data.items()
                if k != 'all_matches'}
        with torch.no_grad():
            out = model.superglue.match_and_output_list(data)
        for i, j, _ in out:
            if j >= 0:
                votes[(int(i), int(j))] = votes.get((int(i), int(j)), 0) + 1
    return votes


def barlow_votes(frames_a, frames_b, networks: Optional[Sequence[str]] = None, z_scale: float = 1.5 / 0.325,
                 train_max_size: float = 900.0, device: Optional[str] = None) -> Dict[tuple, int]:
    """
    (i, j) -> number of Barlow networks for which mask row i of A and row j of B are matched (Hungarian on the cosine
    distance of the frame-averaged embeddings, kept if mutual nearest neighbours). Needs the barlow_track package.
    networks: paths to resnet50.pth (default: the Zimmer networks of round_shared_v1 trial 59). z_scale: z / xy voxel
    size of the data. Keypoints are normalised with the largest axis of the training volumes (train_max_size px), so
    that the position branch sees the same physical scale as in training.
    """
    import torch
    import torchio as tio
    from scipy.optimize import linear_sum_assignment
    from barlow_track.utils.barlow import load_barlow_model
    from barlow_track.utils.barlow_superglue import set_visnet_z_scale
    from barlow_track.utils.volume_data import extract_crops
    from barlow_track.scripts.eval_accuracy import _trained_stage_emb
    if networks is None:
        networks = [f'{BARLOW_NETWORK_FOLDER}/{n}/resnet50.pth' for n in BARLOW_NETWORKS]
    dev = torch.device(device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    norm = tio.RescaleIntensity(percentiles=(5, 99.5))

    def embed(model, frames):
        es = []
        for vol, zxy in frames:
            crops = norm(torch.from_numpy(extract_crops(vol, zxy, (8, 64, 64)).astype(np.float32))).unsqueeze(1).float()
            size = np.array(vol.shape, np.float32)
            kp = torch.from_numpy(((zxy - size / 2) / (0.7 * train_max_size)).astype(np.float32))
            with torch.no_grad():
                e = np.asarray(_trained_stage_emb(model, crops, kp, 'auto', dev), dtype=np.float64)
            es.append(e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12))
        e = np.mean(es, 0)
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)

    votes = {}
    if len(frames_a[0][1]) == 0 or len(frames_b[0][1]) == 0:
        return votes
    for path in networks:
        model = load_barlow_model(path)[1].to(dev).eval()
        set_visnet_z_scale(model, z_scale)
        cos = 1 - embed(model, frames_a) @ embed(model, frames_b).T
        r, c = linear_sum_assignment(cos)
        nn_a, nn_b = cos.argmin(1), cos.argmin(0)
        for i, j in zip(r, c):
            if nn_a[i] == j and nn_b[j] == i:
                votes[(int(i), int(j))] = votes.get((int(i), int(j)), 0) + 1
        del model
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    return votes


def combine_links(iou_links: Sequence[tuple], reid: Dict[str, Dict[tuple, int]], min_votes: Dict[str, int]):
    """
    iou_links: (label_a, label_b, iou); reid: method -> {(label_a, label_b): votes}; min_votes: method -> votes
    needed for a re-ID link. Returns (links [(label_a, label_b, score)], source {label_a: 'iou' | 'reid' |
    'reid_override'}, flagged {label_a: reason}): IoU links are kept unless all methods agree on another partner
    (override; an IoU link that held that partner is dropped and flagged); unlinked masks get the partner all methods
    agree on if it is free; IoU links contradicted by some but not all methods are flagged. score: the IoU, or -1 for
    links from re-ID.
    """
    per = {}
    for m, votes in reid.items():
        by_source = {}
        for (a, b), n in votes.items():
            if n >= min_votes.get(m, 1):
                by_source.setdefault(a, []).append((n, b))
        per[m] = {}
        for a, scored in by_source.items():
            ranked = sorted(scored, reverse=True)
            if len(ranked) == 1 or ranked[0][0] > ranked[1][0]:
                per[m][a] = ranked[0][1]
    methods = list(per)
    consensus = {}
    if len(methods) >= 2:    # one method alone only flags (SuperGlue alone was often wrong where it disagreed)
        for a, b in per[methods[0]].items():
            if all(per[m].get(a) == b for m in methods[1:]):
                consensus[a] = b
    # Apply overrides simultaneously: in a cycle all the former partners must be released before setting any new
    # ones. An ambiguous re-ID target cannot override a one-to-one assignment.
    from collections import Counter
    claims = Counter(consensus.values())
    consensus = {a: b for a, b in consensus.items() if claims[b] == 1}
    original = {int(a): (int(b), float(s)) for a, b, s in iou_links}
    overrides = {a: b for a, b in consensus.items() if a in original and original[a][0] != b}
    taken = set(overrides.values())
    links = {}
    source = {}
    flagged = {}
    for a, (old_b, score) in original.items():
        if a in overrides:
            links[a] = (overrides[a], -1.0)
            source[a] = 'reid_override'
            flagged[a] = f'IoU partner {old_b} replaced'
        elif old_b in taken:
            flagged[a] = 'partner taken by a re-ID override'
        else:
            links[a] = (old_b, score)
            source[a] = 'iou'
    held = {b for b, _ in links.values()}
    for a, b in consensus.items():
        if a not in original and b not in held:
            links[a] = (b, -1.0)
            source[a] = 'reid'
    for a, (b, _) in links.items():
        if source.get(a) == 'iou' and any(a in per[m] and per[m][a] != b for m in methods):
            flagged[a] = 'contradicted by ' + ','.join(m for m in methods if a in per[m] and per[m][a] != b)
    out = sorted((a, b, s) for a, (b, s) in links.items())
    return out, source, flagged


def reid_links_between_segments(seg_dir_a, seg_dir_b, video, iou_links, methods: Sequence[str] = ('superglue', 'barlow'),
                                 min_votes: Optional[Dict[str, int]] = None, matchers: Optional[Dict[str, Callable]] = None,
                                 **kwargs):
    """
    The IoU links of two neighbouring segments checked / completed by re-ID (combine_links). matchers: method ->
    callable(frames_a, frames_b) -> votes on mask rows (default superglue_votes / barlow_votes; kwargs go to
    those, e.g. alpha, networks, z_scale). Returns links, source, flagged, and the re-ID votes on labels.
    """
    matchers = dict(matchers or {})
    networks = kwargs.get('networks')
    barlow_quorum = 5 if networks is None else max(1, min(5, len(networks)))
    min_votes = dict(min_votes or {'superglue': 4, 'barlow': barlow_quorum})
    la = [int(l) for l in np.load(Path(seg_dir_a) / 'mask_shifts.npz')['labels']]
    lb = [int(l) for l in np.load(Path(seg_dir_b) / 'mask_shifts.npz')['labels']]
    fa, fb = segment_frames(seg_dir_a, video), segment_frames(seg_dir_b, video)
    reid = {}
    for m in methods:
        if m not in matchers:
            if m == 'superglue':
                matchers[m] = lambda x, y: superglue_votes(x, y, alpha=kwargs.get('alpha'),
                                                           source_dtype=getattr(video, 'dtype', None))
            elif m == 'barlow':
                matchers[m] = lambda x, y: barlow_votes(x, y, networks=networks,
                                                        z_scale=kwargs.get('z_scale', 1.5 / 0.325))
            else:
                raise ValueError(f"Unknown re-ID method {m}")
        votes = matchers[m](fa, fb)
        reid[m] = {(la[i], lb[j]): v for (i, j), v in votes.items()}
    links, source, flagged = combine_links(iou_links, reid, min_votes)
    logging.info(f"Re-ID check ({', '.join(methods)}): {len(iou_links)} IoU links -> {len(links)} links; "
                 f"{sum(s == 'reid_override' for s in source.values())} IoU partners replaced, "
                 f"{sum(s == 'reid' for s in source.values())} added, {len(flagged)} flagged")
    return links, source, flagged, reid
