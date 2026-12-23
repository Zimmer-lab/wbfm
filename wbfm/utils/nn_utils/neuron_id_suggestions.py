"""
Suggests an ID (e.g. AVAL) for each tracked neuron of a recording, and tells which side the worm is lying on

Two networks look at a few volumes, and their probabilities are averaged:
1. RedAutoCellLabeler (autocelllabeler.py), retrained on our manual IDs: uses the image of the head
2. PositionClassifier: uses only the positions of all neurons around the head

Optionally, the activity is also used (neuron_id_activity.py). Off by default

See docs/red_channel_neuron_ids.md for the accuracy and limits
"""
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from torch import nn

from wbfm.utils.nn_utils.autocelllabeler import HeadPose, RedAutoCellLabeler, find_head_pose, predict_neurons, \
    to_network_frame
from wbfm.utils.nn_utils.neuron_id_activity import ActivityPatterns, activity_correlations, add_activity, \
    load_activity_patterns

# The head direction and the side the worm lies on are not known: each volume is used in all four orientations that a
# rotation by 180 degrees can give, as (z, y, x)
ORIENTATIONS = ((1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1))
# Neurons further from the center of the head than this, along x or y of the head, get no ID
HEAD_WINDOW_UM = 136.5
MIN_NEURONS = 30  # in a volume, to use it
CONFIDENT = 0.75
MAX_CONFIDENCE_UNTESTED = 0.5
WITHOUT_ACTIVITY = 'ID1 without activity'  # This column is only in the table if the activity was used


class PositionClassifier(nn.Module):
    """Transformer over all neurons of a volume. Returns the logits of each name, and of 'another cell' (last)"""
    def __init__(self, num_names: int, width=256, num_layers=4, num_frequencies=48):
        super().__init__()
        self.frequencies = nn.Parameter(torch.randn(3, num_frequencies) * 1.5, requires_grad=False)
        self.embedding = nn.Sequential(nn.Linear(3 + 2 * num_frequencies, width), nn.GELU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(width, 8, 2 * width, 0.15, 'gelu', batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Dropout(0.2), nn.Linear(width, num_names + 1))

    def forward(self, positions_um):
        """positions_um: (batch, neurons, 3), relative to the center of the head, with the worm along x"""
        x = positions_um / 30
        waves = x @ self.frequencies * 2
        return self.output(self.transformer(self.embedding(torch.cat([x, waves.sin(), waves.cos()], dim=-1))))


class NeuronIdNetworks(NamedTuple):
    names: List[str]
    labeler: RedAutoCellLabeler
    labeler_classes: List[int]  # The class of each name
    position_classifier: PositionClassifier
    # Names with hardly any manual IDs in worms without NeuroPAL, so their accuracy there is not known
    untested_names: Sequence[str] = ()


def load_neuron_id_networks(fname: Union[str, Path], device=None) -> NeuronIdNetworks:
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    saved = torch.load(fname, map_location='cpu', weights_only=True)
    names, classes = saved['names'], saved['labeler_classes']
    labeler = RedAutoCellLabeler(num_classes=len(classes))
    labeler.load_state_dict({k: v.float() for k, v in saved['labeler'].items()})
    position_classifier = PositionClassifier(len(names))
    position_classifier.load_state_dict(saved['position_classifier'])
    return NeuronIdNetworks(names, labeler.eval().to(device), [classes.index(n) for n in names],
                            position_classifier.eval().to(device), saved.get('untested_names', ()))


def positions_in_head(centroids_um: np.ndarray, pose: HeadPose, middle_z_um: float) -> Tuple[np.ndarray, np.ndarray]:
    """Positions (z, y, x) relative to the center of the head, with the worm along x; and which are in the window"""
    cos, sin = np.cos(pose.angle), np.sin(pose.angle)
    rotation = np.array([[1, 0, 0], [0, cos, sin], [0, -sin, cos]])
    positions = (centroids_um - np.array([middle_z_um, *pose.center[1:]])) @ rotation
    return positions, (np.abs(positions[:, 1:]) <= HEAD_WINDOW_UM).all(axis=1)


def _position_log_probabilities(networks: NeuronIdNetworks, positions: np.ndarray) -> np.ndarray:
    device = next(networks.position_classifier.parameters()).device
    batch = np.stack([positions * np.array(o) for o in ORIENTATIONS]).astype(np.float32)
    with torch.no_grad():
        logits = networks.position_classifier(torch.from_numpy(batch).to(device))
    return logits.log_softmax(-1).mean(0).cpu().numpy()


def _image_log_probabilities(networks: NeuronIdNetworks, image, segmentation, voxel_size_um, pose):
    """Labels of the segmentation in the network's window, and their log probabilities"""
    # Our microscope shows the worm mirrored compared to the recordings of the paper
    image = to_network_frame(image, voxel_size_um, pose, mirror=True)
    image = np.maximum(image - np.median(image), 0)
    segmentation = to_network_frame(segmentation, voxel_size_um, pose, mirror=True, order=0)
    summed = 0
    for orientation in ORIENTATIONS:
        flip = tuple(slice(None, None, o) for o in orientation)
        labels, p = predict_neurons(networks.labeler, image[flip].copy(), segmentation[flip].copy())
        p = p[:, networks.labeler_classes]
        p = np.concatenate([p, 1 - p.sum(axis=1, keepdims=True)], axis=1)
        summed = summed + np.log(np.maximum(p, 0) + 1e-6)
    return labels, summed / len(ORIENTATIONS)


def predict_volume(networks: NeuronIdNetworks, image: np.ndarray, segmentation: np.ndarray, voxel_size_um) \
        -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Predictions for one volume, or None if it has too few neurons

    Returns
    -------
    labels of the segmentation; depth (um) of each; and the log probabilities from the positions and from the image,
    both with shape (labels, names + 1). The last column is 'another cell'. Rows are nan where a network could not see
    the neuron
    """
    labels = np.unique(segmentation)
    labels = labels[labels > 0]
    if len(labels) < MIN_NEURONS:
        return None
    voxel_size_um = np.asarray(voxel_size_um, dtype=float)
    centroids = np.array(ndimage.center_of_mass(segmentation > 0, segmentation, labels)) * voxel_size_um
    pose = find_head_pose(centroids)
    positions, inside = positions_in_head(centroids, pose, (segmentation.shape[0] - 1) / 2 * voxel_size_um[0])
    from_position = np.full((len(labels), len(networks.names) + 1), np.nan)
    from_position[inside] = _position_log_probabilities(networks, positions[inside])
    from_image = np.full_like(from_position, np.nan)
    image_labels, log_p = _image_log_probabilities(networks, image, segmentation, voxel_size_um, pose)
    from_image[np.searchsorted(labels, image_labels)] = log_p
    return labels.astype(int), centroids[:, 0], from_position, from_image


def combine_predictions(*log_probabilities: np.ndarray) -> np.ndarray:
    """
    Probabilities (neurons, names + 1) from the predictions of each network, with shape (volumes, neurons, names + 1)

    Each network is averaged over the volumes where it saw the neuron, then the networks are averaged. Neurons that no
    network saw are nan
    """
    per_network = []
    for log_p in log_probabilities:
        seen = np.isfinite(log_p).all(axis=-1)
        mean = np.where(seen[..., None], np.nan_to_num(log_p), 0).sum(axis=0) / np.maximum(seen.sum(axis=0), 1)[:, None]
        mean = mean - np.logaddexp.reduce(mean, axis=1, keepdims=True)
        per_network.append(np.where(seen.any(axis=0)[:, None], mean, np.nan))
    per_network = np.stack(per_network)
    seen = np.isfinite(per_network)
    mean = np.where(seen, np.nan_to_num(per_network), 0).sum(axis=0) / np.maximum(seen.sum(axis=0), 1)
    p = np.exp(mean - np.logaddexp.reduce(mean, axis=1, keepdims=True))
    return np.where(seen.any(axis=0), p, np.nan)


def assign_names(probabilities: np.ndarray, min_confidence=0.5) -> np.ndarray:
    """
    Index of the name of each neuron, or -1. Each name is given at most once, where it fits best overall

    Names below min_confidence are only removed afterwards. Removing them before gives more names, but more wrong ones:
    a name that also fits another neuron is less certain
    """
    assigned = np.full(len(probabilities), -1)
    seen = np.flatnonzero(np.isfinite(probabilities).all(axis=1))
    if len(seen) == 0:
        return assigned
    cost = -np.log(probabilities[seen] + 1e-6)
    names, other = cost[:, :-1], np.repeat(cost[:, -1:], len(seen), axis=1)  # any number of 'another cell'
    rows, columns = linear_sum_assignment(np.concatenate([names, other], axis=1))
    for row, column in zip(seen[rows], columns):
        if column < names.shape[1] and probabilities[row, column] >= min_confidence:
            assigned[row] = column
    return assigned


def _partner(name: str) -> Optional[str]:
    """AVAL -> AVAR. Also changes names without a partner (AQR -> AQL), so check that the result exists"""
    return name[:-1] + {'L': 'R', 'R': 'L'}[name[-1]] if name[-1:] in ('L', 'R') else None


class LyingSide(NamedTuple):
    """
    left_minus_right_um: median depth difference of left and right neurons. Positive: left is at the higher z planes
    agreement: from 0 (half of the pairs contradict the others) to 1 (all pairs agree)
    num_pairs: number of pairs with some confidence in both names
    """
    left_minus_right_um: float
    agreement: float
    num_pairs: int

    @property
    def higher_side(self) -> str:
        return 'left' if self.left_minus_right_um > 0 else 'right'


def _side_from_pairs(differences, weights) -> Optional[LyingSide]:
    differences, weights = np.array(differences), np.array(weights)
    if len(differences) == 0 or weights.sum() == 0:
        return None
    # The weighted median has the sign of the majority, also if a few wrong names give large differences
    order = np.argsort(differences)
    cumulative = np.cumsum(weights[order])
    median = differences[order][np.searchsorted(cumulative, cumulative[-1] / 2)]
    agreement = np.average(np.sign(differences) * np.sign(median), weights=weights)
    return LyingSide(float(median), float(max(agreement, 0)), int((weights >= 0.25).sum()))


def lying_side(probabilities: np.ndarray, depth_um: np.ndarray, names: Sequence[str]) -> Optional[LyingSide]:
    """
    Which side of the worm is at the higher z planes, from the depth of the most likely neuron of each left / right pair

    Uncertain pairs count less. No single name has to be right.
    """
    p = np.where(np.isfinite(probabilities) & np.isfinite(depth_um)[:, None], probabilities, 0)
    index = {name: i for i, name in enumerate(names)}
    differences, weights = [], []
    for name, i in index.items():
        if name.endswith('L') and _partner(name) in index:
            j = index[_partner(name)]
            left, right = p[:, i].argmax(), p[:, j].argmax()
            if left != right:
                differences.append(depth_um[left] - depth_um[right])
                weights.append(p[left, i] * p[right, j])
    return _side_from_pairs(differences, weights)


def lying_side_from_ids(ids: Dict[int, str], depth_um: np.ndarray) -> Optional[LyingSide]:
    """The same as lying_side, from manual IDs (index of the neuron -> name)"""
    names = list(ids.values())
    row = {name: i for i, name in ids.items() if np.isfinite(depth_um[i]) and names.count(name) == 1}
    pairs = [(row[n], row[_partner(n)]) for n in row if n.endswith('L') and _partner(n) in row]
    return _side_from_pairs([depth_um[left] - depth_um[right] for left, right in pairs], np.ones(len(pairs)))


def suggestions_table(neurons: Sequence[str], probabilities: np.ndarray, names: Sequence[str],
                      manual_ids: Dict[str, str], min_confidence=0.5, untested_names=()) -> pd.DataFrame:
    """
    The columns of the manual annotation file that the GUI uses, and the alternatives and manual IDs to compare

    The confidence of untested_names is limited, so they are never shown as certain
    """
    assigned = assign_names(probabilities, min_confidence)
    limit = np.array([MAX_CONFIDENCE_UNTESTED if name in untested_names else 1. for name in names] + [1.])
    rows = []
    for neuron, p, i in zip(neurons, probabilities, assigned):
        best = [k for k in np.argsort(-p[:-1])[:3] if p[k] >= 0.05] if np.isfinite(p).all() else []
        p = np.minimum(p, limit).round(2)
        rows.append({'Neuron ID': neuron, 'Finished?': False, 'ID1': names[i] if i >= 0 else '', 'ID2': '',
                     # 2 is left for IDs that were checked by a person
                     'Certainty': 1 if i >= 0 and p[i] >= CONFIDENT else 0,
                     'Confidence': float(p[i]) if i >= 0 else np.nan,
                     'Most likely': ', '.join(f'{names[k]} {p[k]:.2f}' for k in best),
                     'Manual ID': manual_ids.get(neuron, '')})
    return pd.DataFrame(rows)


def suggest_neuron_ids(project_data, networks: NeuronIdNetworks, num_volumes=8, min_confidence=0.5,
                       activity_patterns: Optional[ActivityPatterns] = None) \
        -> Tuple[pd.DataFrame, Optional[LyingSide], Optional[LyingSide]]:
    """
    Suggested IDs of all tracked neurons in a project. Does not change the project

    With activity_patterns, the activity is also used, and the table has one more column: the ID1 without the activity

    Returns
    -------
    table with one row per neuron, the side the worm lies on, and the same side according to the manual IDs (if any)
    """
    logger = project_data.logger
    if activity_patterns is not None and list(activity_patterns.names) != list(networks.names):
        raise ValueError("The activity patterns were made for other networks: they have different names")
    tracks = project_data.final_tracks
    if tracks is None or 'raw_segmentation_id' not in tracks.columns.get_level_values(1):
        raise ValueError("The project has no final tracks with the column raw_segmentation_id: finish tracking first")
    neurons = list(dict.fromkeys(tracks.columns.get_level_values(0)))
    labels_of = tracks.loc[:, (slice(None), 'raw_segmentation_id')].droplevel(1, axis=1)[neurons]
    if activity_patterns is not None:
        logger.info("Calculating the correlations between all neurons, to also use the activity")
        correlations = activity_correlations(project_data, neurons)
    units = project_data.physical_unit_conversion
    voxel_size_um = (units.zimmer_um_per_pixel_z,) + 2 * (units.zimmer_fluroscence_um_per_pixel_xy,)
    # The channel with the nuclei
    on_green = project_data.project_config.config['dataset_params'].get('segment_and_track_on_green_channel', False)
    video = project_data.green_data if on_green else project_data.red_data
    segmentation = project_data.raw_segmentation
    if video is None or segmentation is None:
        raise ValueError("The preprocessed video or the segmentation (masks) of the project was not found")

    last_volume = min(len(video), len(segmentation), len(labels_of)) - 1
    volumes = np.unique(np.linspace(0, last_volume, num_volumes + 2).astype(int)[1:-1])
    shape = (len(volumes), len(neurons), len(networks.names) + 1)
    from_position, from_image, depth = np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape[:2], np.nan)
    for i, t in enumerate(volumes):
        logger.info(f"Predicting volume {t} ({i + 1} of {len(volumes)})")
        prediction = predict_volume(networks, np.asarray(video[t]), np.asarray(segmentation[t]), voxel_size_um)
        if prediction is None:
            logger.warning(f"Skipped volume {t}: fewer than {MIN_NEURONS} neurons")
            continue
        row = {label: k for k, label in enumerate(prediction[0])}
        for j, label in enumerate(labels_of.loc[t].to_numpy(dtype=float)):
            if np.isfinite(label) and int(label) in row:
                k = row[int(label)]
                depth[i, j], from_position[i, j], from_image[i, j] = [p[k] for p in prediction[1:]]
    if not np.isfinite(depth).any():
        raise ValueError(f"No volume could be used: each had fewer than {MIN_NEURONS} neurons, or no tracked neuron "
                         f"matches the segmentation")

    seen = np.isfinite(depth)
    mean_depth = np.where(seen.any(axis=0), np.nansum(depth, axis=0) / np.maximum(seen.sum(axis=0), 1), np.nan)
    probabilities = combine_predictions(from_position, from_image)
    manual_ids = {n: str(name).strip() for n, (name, _) in project_data.dict_numbers_to_neuron_names().items()}
    table = suggestions_table(neurons, probabilities, networks.names, manual_ids, min_confidence,
                              networks.untested_names)
    if activity_patterns is not None:
        without_activity = table['ID1']
        probabilities = add_activity(probabilities, correlations, activity_patterns)
        table = suggestions_table(neurons, probabilities, networks.names, manual_ids, min_confidence,
                                  networks.untested_names)
        table[WITHOUT_ACTIVITY] = without_activity
    # The side only from the positions: more reliable in unusual recordings
    side = lying_side(combine_predictions(from_position), mean_depth, networks.names)
    manual_side = lying_side_from_ids({i: manual_ids[n] for i, n in enumerate(neurons) if manual_ids.get(n)},
                                      mean_depth)
    return table, side, manual_side


def suggest_neuron_ids_using_config(project_config, networks_path: Union[str, Path], num_volumes=8,
                                    min_confidence=0.5, device=None,
                                    activity_patterns_path: Optional[Union[str, Path]] = None) -> Path:
    """
    Writes 3-tracking/suggested_neuron_ids.xlsx (or -1.xlsx etc.), and logs the side the worm is lying on

    Only uses the activity if activity_patterns_path is given
    """
    from wbfm.utils.projects.finished_project_data import ProjectData

    networks = load_neuron_id_networks(networks_path, device)
    patterns = None if activity_patterns_path is None else load_activity_patterns(activity_patterns_path)
    project_data = ProjectData.load_final_project_data(project_config, allow_hybrid_loading=True)
    table, side, manual_side = suggest_neuron_ids(project_data, networks, num_volumes, min_confidence, patterns)
    fname = project_data.get_suggested_ids_fname(new=True)  # the user may have edited an earlier one
    table.to_excel(fname, index=False)
    project_config.logger.info(f"Suggested IDs for {(table['ID1'] != '').sum()} of {len(table)} neurons: {fname}")
    if patterns is not None:
        num_changed = (table['ID1'] != table[WITHOUT_ACTIVITY]).sum()
        project_config.logger.info(f"The activity changed {num_changed} of them: see the column '{WITHOUT_ACTIVITY}'")
    for line in describe_side(side, manual_side):
        project_config.logger.info(line)
    return fname


def describe_side(side: Optional[LyingSide], manual_side: Optional[LyingSide], min_pairs=3) -> List[str]:
    """Sentences for the user; the last one is a warning if the manual IDs contradict the side"""
    if side is None or side.num_pairs < min_pairs:
        return ["The side the worm is lying on could not be found: too few left / right pairs"]
    text = [f"The {side.higher_side} side of the worm is at the higher z planes ({side.num_pairs} left / right pairs, "
            f"agreement {side.agreement:.2f})"]
    if side.agreement < 0.6:
        text.append("The pairs do not agree well: check the side by eye")
    if manual_side is not None and manual_side.num_pairs >= min_pairs and manual_side.higher_side != side.higher_side:
        text.append(f"WARNING: the manual IDs say {manual_side.higher_side} instead ({manual_side.num_pairs} pairs). "
                    f"Left and right may be swapped in the manual IDs")
    return text
