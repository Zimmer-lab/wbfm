"""
Which side of the worm (left or right) is at the higher z planes, from the positions of the segmented nuclei alone

1. The head is the densest group of nuclei.
2. The ventral nerve cord is the longest smooth chain of nuclei that leaves the head, in the middle of the depth of the
   worm. It gives the posterior direction.
3. The cord runs along the ventral edge of the worm: nearly all nuclei next to it are on its dorsal side.
4. If posterior and dorsal are known in the image, the handedness of the microscope (IMAGE_HANDEDNESS) gives left / right.

No neuron IDs are used, so the result can check the left / right labels of manual IDs, and the setting `ventral` that the
behavior pipeline uses. See docs/lying_side.md
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence

import numpy as np

# 1: with the axes (z, x, y) of the preprocessed data. All Zimmer lab recordings that were checked have the same
# (November 2022 to July 2025). It changes sign if a camera, a mirror or the direction of the z steps is flipped
IMAGE_HANDEDNESS = 1

OUTPUT_FNAME = '1-segmentation/lying_side.yaml'
NUM_VOLUMES = 20
MIN_NUCLEI = 30  # Volumes with fewer are not used

# Distances in um
HEAD_RADIUS = 30.
CORD_START = (15., 35.)  # Distance from the center of the head at which the chain may start
CORD_MIN_REACH = 70.  # The chain has to go further from the center of the head than the nose
CORD_MAX_DEPTH = 8.  # From the middle of the head, where the chain starts
CORD_MAX_GAP = 35.
CORD_MAX_DEPTH_STEP = 4.  # Between neighbors in the chain: the worm can be tilted, but lateral cells are deeper
CORD_MAX_TURN = 40.  # Degrees between two steps
TURN_COST = 0.15  # um per degree
CORD_MIN_SCORE = 20.  # Chains with a lower score are not taken for the cord
EXTEND_INTO_HEAD = 15.
NEXT_TO_CORD = (4., 18.)
MIN_SCORE = 0.2  # Mean one-sidedness over the volumes, below which the side is not given

# For the comparison with manual IDs
MIN_PAIR_DEPTH = 3.  # um: pairs with a smaller depth difference say nothing about the side
MIN_PAIRS = 3
MIRRORED_FRACTION = 0.8  # Of the pairs on the wrong side. Fewer: single wrong IDs, not a mirrored recording
MIDLINE_PAIRS = ('AVF',)  # Left and right are next to each other


def _find_head_center(xy: np.ndarray) -> np.ndarray:
    """The densest group of nuclei, i.e. the ganglia around the nerve ring"""
    distance = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    center = xy[np.argmax((distance < 20).sum(axis=1))]
    for _ in range(10):
        center = np.median(xy[np.linalg.norm(xy - center, axis=1) < HEAD_RADIUS], axis=0)
    return center


def _find_cord(zxy: np.ndarray, center: np.ndarray):
    """
    The best chain of nuclei that leaves the head, ordered from the head outwards, and its score

    Dynamic programming over pairs of neighbors. The score is the length of the chain (um), minus costs for gaps and turns
    """
    distance = np.linalg.norm((zxy - center)[:, 1:], axis=1)
    order = np.argsort(distance)
    zxy, distance = zxy[order], distance[order]
    step = zxy[None] - zxy[:, None]  # [i, j]: from i to j
    length = np.linalg.norm(step[..., 1:], axis=-1)
    allowed = ((length > 1.5) & (length < CORD_MAX_GAP) & (np.abs(step[..., 0]) < CORD_MAX_DEPTH_STEP)
               & (distance[None] - distance[:, None] > 0.3 * length))  # Outwards
    may_start = ((distance > CORD_START[0]) & (distance < CORD_START[1])
                 & (np.abs(zxy[:, 0] - center[0]) < CORD_MAX_DEPTH))
    direction = step[..., 1:] / np.maximum(length, 1e-6)[..., None]
    gain = length - length ** 2 / CORD_MAX_GAP  # Several short steps are better than a long one

    # score[i, j]: of the best chain that ends with the step from i to j
    score, previous = np.full(length.shape, -np.inf), np.full(length.shape, -1)
    for i in range(len(zxy)):
        before = np.flatnonzero(np.isfinite(score[:, i]))
        for j in np.flatnonzero(allowed[i]):
            if may_start[i]:
                score[i, j] = gain[i, j]
            if len(before):
                turn = np.degrees(np.arccos(np.clip(direction[before, i] @ direction[i, j], -1, 1)))
                total = np.where(turn < CORD_MAX_TURN, score[before, i] - TURN_COST * turn, -np.inf) + gain[i, j]
                if total.max() > score[i, j]:
                    score[i, j], previous[i, j] = total.max(), before[np.argmax(total)]

    complete = np.where(distance > CORD_MIN_REACH, score, -np.inf)
    if not np.isfinite(complete).any():
        return np.zeros((0, 3)), 0.
    i, j = np.unravel_index(np.argmax(complete), complete.shape)
    best, chain = score[i, j], [j, i]
    while previous[i, j] >= 0:
        i, j = previous[i, j], i
        chain.append(i)
    return zxy[chain[::-1]], float(best)


def _one_sidedness(cord_xy: np.ndarray, others_xy: np.ndarray) -> float:
    """
    From -1 to 1: whether the nuclei next to the cord are all on the same side of it. The sign tells on which side

    Only the nearest piece of the cord is used for each nucleus, so the worm can be bent
    """
    line = cord_xy.copy()
    line[1:-1] = (cord_xy[:-2] + cord_xy[1:-1] + cord_xy[2:]) / 3
    start = line[min(4, len(line) - 1)] - line[0]
    line = np.vstack([line[0] - EXTEND_INTO_HEAD * start / np.linalg.norm(start), line])
    pieces = np.diff(line, axis=0)
    length = np.linalg.norm(pieces, axis=1)
    direction = pieces / length[:, None]
    offset = others_xy[:, None] - line[None, :-1]
    along = np.clip(np.sum(offset * direction, axis=-1), 0, length)
    distance = np.linalg.norm(offset - along[..., None] * direction, axis=-1)
    nearest, k = distance.argmin(axis=1), np.arange(len(others_xy))
    side = direction[nearest, 0] * offset[k, nearest, 1] - direction[nearest, 1] * offset[k, nearest, 0]
    not_before_start = (along[k, nearest] > 0) | (nearest > 0)
    use = (not_before_start & (distance[k, nearest] > NEXT_TO_CORD[0]) & (distance[k, nearest] < NEXT_TO_CORD[1]))
    return float(np.sign(side[use]).mean()) if use.any() else 0.


def side_score_one_volume(zxy_um: np.ndarray) -> float:
    """From -1 (the right side is at the higher z planes) to 1 (left). 0 if the ventral cord was not found"""
    center = _find_head_center(zxy_um[:, 1:])
    in_head = np.linalg.norm(zxy_um[:, 1:] - center, axis=1) < HEAD_RADIUS
    center = np.array([np.median(zxy_um[in_head, 0]), *center])
    cord, score = _find_cord(zxy_um, center)
    # The first nuclei of the chain can be part of the ganglia
    outside = cord[np.linalg.norm((cord - center)[:, 1:], axis=1) > HEAD_RADIUS]
    if score <= CORD_MIN_SCORE or len(outside) < 4:
        return 0.
    is_cord = (zxy_um[:, None] == cord[None]).all(axis=-1).any(axis=1)
    return IMAGE_HANDEDNESS * _one_sidedness(outside[:, 1:], zxy_um[~is_cord, 1:])


class SideFromCord(NamedTuple):
    """
    higher_side: the side of the worm at the higher z planes, 'left' or 'right'. None: cannot tell
    score: from -1 (all volumes clearly right) to 1 (all clearly left)
    volumes_with_cord: number of volumes in which the ventral cord was found
    """
    higher_side: Optional[str]
    score: float
    volumes_with_cord: int
    num_volumes: int


def find_side_from_cord(volumes_zxy_um: Sequence[np.ndarray]) -> SideFromCord:
    """volumes_zxy_um: positions of all nuclei (z, x, y) in um, for several volumes spread over the recording"""
    scores = [side_score_one_volume(v) for v in volumes_zxy_um if len(v) >= MIN_NUCLEI]
    score = float(np.mean(scores)) if scores else 0.
    side = None if abs(score) < MIN_SCORE else ('left' if score > 0 else 'right')
    return SideFromCord(side, score, int(np.count_nonzero(scores)), len(scores))


def left_minus_right_depth(ids: Dict[str, str], depth_um: Dict[str, float]) -> Dict[str, float]:
    """
    Depth difference (um) of each left / right pair in the manual IDs, e.g. {'AVA': 15.2}. Positive: left is higher

    Uncertain IDs (AVAL_ or AVAL?) are used. Names that were given twice, and pairs at nearly the same depth or at the
    midline, are not

    Parameters
    ----------
    ids: neuron -> manual ID
    depth_um: neuron -> depth
    """
    ids = {neuron: str(name).strip().rstrip("_'? ") for neuron, name in ids.items()}
    names = list(ids.values())
    depth = {name: depth_um[neuron] for neuron, name in ids.items()
             if names.count(name) == 1 and np.isfinite(depth_um.get(neuron, np.nan))}
    pairs = {name[:-1]: float(depth[name] - depth[name[:-1] + 'R'])
             for name in depth if len(name) > 2 and name.endswith('L') and name[:-1] + 'R' in depth}
    return {name: d for name, d in pairs.items() if abs(d) >= MIN_PAIR_DEPTH and name not in MIDLINE_PAIRS}


@dataclass
class LyingSide:
    """The side from the ventral cord, compared to the manual IDs and to the setting `ventral` (None: not set)"""
    cord: SideFromCord
    pairs: Dict[str, float] = field(default_factory=dict)  # See left_minus_right_depth
    ventral_setting: Optional[str] = None
    error: Optional[str] = None  # If the check failed

    @property
    def disagreeing_pairs(self) -> List[str]:
        if self.cord.higher_side is None:
            return []
        return sorted(name for name, d in self.pairs.items() if (d > 0) != (self.cord.higher_side == 'left'))

    @property
    def ids_look_mirrored(self) -> Optional[bool]:
        """None: cannot tell, because the side or enough left / right pairs are missing"""
        if self.cord.higher_side is None or len(self.pairs) < MIN_PAIRS:
            return None
        return len(self.disagreeing_pairs) >= MIRRORED_FRACTION * len(self.pairs)

    @property
    def warnings(self) -> List[str]:
        side, wrong, n = self.cord.higher_side, self.disagreeing_pairs, len(self.pairs)
        messages = []
        if self.error is not None:
            messages.append(f"The check failed and has to be repeated: {self.error}")
        if side is None:
            return messages
        if self.ids_look_mirrored:
            messages.append(f"The manual IDs look mirrored: {len(wrong)} of {n} left / right pairs are on the wrong side. "
                            f"Check whether L and R are swapped in this recording")
            if len(wrong) < n:
                messages.append(f"Pairs that are already correct: {', '.join(sorted(set(self.pairs) - set(wrong)))}")
        elif wrong:
            messages.append(f"{len(wrong)} of {n} left / right pairs are on the wrong side, check these IDs: "
                            f"{', '.join(wrong)}")
        if self.ventral_setting is not None and self.ventral_setting != side:
            messages.append(f"`ventral` is '{self.ventral_setting}' in the config file of the raw data, but should be "
                            f"'{side}'. Dorsal and ventral are swapped in the behavior analysis if this is not corrected")
        return messages

    def describe(self) -> List[str]:
        side, score, found, total = self.cord
        if side is None:
            return [f"Cannot tell which side the worm is lying on (score {score:.2f}; ventral cord found in {found} of "
                    f"{total} volumes)"]
        return [f"The {side} side of the worm is at the higher z planes (score {score:.2f}; ventral cord found in "
                f"{found} of {total} volumes)"]

    def to_dict(self) -> dict:
        return dict(higher_side=self.cord.higher_side, score=round(self.cord.score, 2),
                    volumes_with_ventral_cord=self.cord.volumes_with_cord, num_volumes=self.cord.num_volumes,
                    ventral_setting=self.ventral_setting, num_id_pairs=len(self.pairs),
                    disagreeing_id_pairs=self.disagreeing_pairs, ids_look_mirrored=self.ids_look_mirrored,
                    warnings=self.warnings)


def _load_nuclei_positions(project_data, num_volumes: int) -> List[np.ndarray]:
    metadata = project_data.segmentation_metadata
    try:
        volumes = metadata.which_frames
    except FileNotFoundError:
        project_data.logger.warning("Cannot tell which side the worm is lying on: the segmentation metadata is missing")
        return []
    if not volumes:
        return []
    # The first and last volume are often unusual
    chosen = np.unique(np.linspace(0, len(volumes) - 1, num_volumes + 2).astype(int)[1:-1])
    positions = []
    for i in chosen:
        zxy = np.array(metadata.detect_neurons_from_file(volumes[i]), dtype=float)
        if len(zxy) == 0:
            continue
        if zxy.ndim == 3:
            zxy = zxy.mean(axis=-1)  # One centroid per channel
        positions.append(project_data.physical_unit_conversion.zimmer2physical_fluorescence(zxy))
    return positions


def _load_ventral_setting(project_config) -> Optional[str]:
    config = project_config.get_raw_data_config()
    if config.absolute_self_path is None:
        return None  # The raw data was not found, and these are hardcoded defaults
    ventral = config.config.get('ventral')
    return ventral if ventral in ('left', 'right') else None


def find_lying_side(project_data, num_volumes=NUM_VOLUMES) -> LyingSide:
    """Does not change the project. Needs the segmentation; the manual IDs and the raw data config are optional"""
    pairs = {}
    ids = {neuron: name for neuron, (name, _) in project_data.dict_numbers_to_neuron_names().items() if name}
    tracks = project_data.final_tracks
    if ids and tracks is not None:
        z = tracks.loc[:, (slice(None), 'z')].droplevel(1, axis=1).median()
        pairs = left_minus_right_depth(ids, (z * project_data.physical_unit_conversion.zimmer_um_per_pixel_z).to_dict())
    return LyingSide(find_side_from_cord(_load_nuclei_positions(project_data, num_volumes)), pairs,
                     _load_ventral_setting(project_data.project_config))


def find_lying_side_using_config(project_config, num_volumes=NUM_VOLUMES) -> LyingSide:
    """Writes 1-segmentation/lying_side.yaml in the project, and logs the result and the warnings"""
    from ruamel.yaml import YAML
    from wbfm.utils.projects.finished_project_data import ProjectData

    try:
        result = find_lying_side(ProjectData.load_final_project_data(project_config), num_volumes)
    except Exception as e:
        # The pipeline waits for this step, and an optional check should not stop the behavior steps
        project_config.logger.exception("Could not check which side the worm is lying on")
        result = LyingSide(SideFromCord(None, 0., 0, 0), error=f"{type(e).__name__}: {e}")
    fname = Path(project_config.project_dir) / OUTPUT_FNAME
    fname.parent.mkdir(exist_ok=True)  # Not there if the segmentation belongs to another project
    with open(fname, 'w') as f:
        YAML().dump(result.to_dict(), f)
    for line in result.describe():
        project_config.logger.info(line)
    for line in result.warnings:
        project_config.logger.warning(line)
    return result
