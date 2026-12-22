"""
Suggested neuron IDs: combining the networks, giving each name once, and the side the worm is lying on

The trained networks are not needed; they have random weights here
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from wbfm.utils.nn_utils.autocelllabeler import HeadPose, RedAutoCellLabeler
from wbfm.utils.nn_utils.neuron_id_suggestions import LyingSide, NeuronIdNetworks, PositionClassifier, \
    assign_names, combine_predictions, describe_side, load_neuron_id_networks, lying_side, lying_side_from_ids, \
    positions_in_head, predict_volume, suggest_neuron_ids

NAMES = ['AVAL', 'AVAR', 'RID', 'RIML', 'RIMR']


@pytest.fixture(scope='module')
def networks():
    torch.manual_seed(0)
    return NeuronIdNetworks(NAMES, RedAutoCellLabeler(num_classes=7, channels=(16, 32)).eval(), [1, 2, 3, 4, 5],
                            PositionClassifier(len(NAMES)).eval())


@pytest.fixture(scope='module')
def recording():
    """One volume with 40 neurons along x: image, segmentation"""
    rng = np.random.default_rng(0)
    segmentation = np.zeros((22, 200, 600), dtype=np.uint16)
    for label in range(1, 41):
        z, y, x = rng.integers(2, 19), rng.integers(60, 140), 40 + 13 * label
        segmentation[z:z + 2, y:y + 8, x:x + 8] = label
    return 100. + 500 * (segmentation > 0) + rng.normal(0, 5, segmentation.shape), segmentation


def test_networks_round_trip(tmp_path):
    names = [f'n{i}' for i in range(6)]
    labeler, classifier = RedAutoCellLabeler(num_classes=6), PositionClassifier(2)
    torch.save(dict(names=['n4', 'n2'], labeler_classes=names, labeler=labeler.half().state_dict(),
                    position_classifier=classifier.state_dict()), tmp_path / 'networks.pt')
    loaded = load_neuron_id_networks(tmp_path / 'networks.pt', device='cpu')
    assert loaded.labeler_classes == [4, 2]
    assert next(loaded.labeler.parameters()).dtype == torch.float32
    torch.testing.assert_close(loaded.position_classifier.state_dict(), classifier.state_dict())


def test_positions_are_relative_to_the_head():
    angle = np.deg2rad(30)
    along = np.array([0, np.sin(angle), np.cos(angle)])
    center = np.array([10., 100., 200.])
    positions, inside = positions_in_head(np.stack([center + 50 * along, center + 200 * along]),
                                          HeadPose(center, angle), middle_z_um=16)
    np.testing.assert_allclose(positions[0], [-6, 0, 50], atol=1e-9)
    assert inside.tolist() == [True, False]


def test_predict_volume(networks, recording):
    labels, depth, from_position, from_image = predict_volume(networks, *recording, (1.5, 0.325, 0.325))
    assert labels.tolist() == list(range(1, 41))
    np.testing.assert_allclose(depth[4], np.argwhere(recording[1] == 5)[:, 0].mean() * 1.5)
    assert from_position.shape == from_image.shape == (40, len(NAMES) + 1)
    seen = np.isfinite(from_image).all(axis=1)
    assert seen.sum() > 30
    # The network only sees 153 um along the worm
    assert not seen.all() or np.ptp(np.argwhere(recording[1])[:, 2]) * 0.325 < 153


def test_predict_volume_with_few_neurons(networks, recording):
    image, segmentation = recording
    assert predict_volume(networks, image, np.where(segmentation < 20, segmentation, 0), (1.5, 0.325, 0.325)) is None


def test_combined_probabilities_skip_missing_volumes():
    p = np.array([0.7, 0.2, 0.1])
    first = np.log(np.stack([[p, p], [p, p]]))  # volumes, neurons, names
    first[0, 0] = np.nan  # missing in one volume
    first[:, 1] = np.nan  # never seen by this network
    second = np.log(np.stack([[p[::-1], p], [p[::-1], p]]))
    combined = combine_predictions(first, second)
    expected = np.sqrt(p * p[::-1])
    np.testing.assert_allclose(combined, [expected / expected.sum(), p])
    assert np.isnan(combine_predictions(first)[1]).all()


def test_each_name_is_given_once():
    p = np.array([[0.9, 0.05, 0.05], [0.6, 0.35, 0.05], [0.1, 0.1, 0.8], [0.1, 0.1, 0.8], [np.nan] * 3])
    assert assign_names(p, min_confidence=0.3).tolist() == [0, 1, -1, -1, -1]
    assert assign_names(p, min_confidence=0.5).tolist() == [0, -1, -1, -1, -1]


@pytest.mark.parametrize('left_depth, higher', [(20, 'left'), (5, 'right')])
def test_lying_side(left_depth, higher):
    p = np.full((6, 6), 0.02)
    p[[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]] = 0.9
    depth = np.array([left_depth, 12, 12, left_depth, 12, np.nan], dtype=float)
    side = lying_side(p, depth, NAMES)
    assert (side.higher_side, side.num_pairs) == (higher, 2)
    assert side.agreement == pytest.approx(1)
    manual = lying_side_from_ids(dict(enumerate(NAMES)), depth)
    assert manual.higher_side == higher
    # RID is not the right one of a pair
    assert lying_side_from_ids({2: 'RID'}, depth) is None


def test_swapped_manual_ids_give_a_warning():
    left, right = LyingSide(11., 0.95, 25), LyingSide(-11., 1., 12)
    assert not any('WARNING' in line for line in describe_side(left, left))
    assert 'swapped' in describe_side(left, right)[-1]
    assert not any('WARNING' in line for line in describe_side(left, right._replace(num_pairs=1)))
    assert 'by eye' in describe_side(left._replace(agreement=0.3), None)[-1]


@pytest.mark.parametrize('on_green', [False, True])
def test_suggestions_for_a_project(networks, recording, on_green):
    image, segmentation = recording
    neurons = [f'neuron_{i:03d}' for i in range(1, 42)]
    labels = np.tile(np.r_[np.arange(1., 41), np.nan], (10, 1))  # the last neuron is never found
    tracks = pd.DataFrame(labels, columns=pd.MultiIndex.from_product([neurons, ['raw_segmentation_id']]))
    empty = [np.zeros_like(image)] * 10
    project = SimpleNamespace(
        final_tracks=tracks, raw_segmentation=[segmentation] * 10, logger=SimpleNamespace(info=print, warning=print),
        red_data=empty if on_green else [image] * 10, green_data=[image] * 10 if on_green else empty,
        project_config=SimpleNamespace(config=dict(dataset_params=dict(segment_and_track_on_green_channel=on_green))),
        physical_unit_conversion=SimpleNamespace(zimmer_um_per_pixel_z=1.5, zimmer_fluroscence_um_per_pixel_xy=0.325),
        dict_numbers_to_neuron_names=lambda: {'neuron_001': ('AVAL', 2)})
    table, side, manual_side = suggest_neuron_ids(project, networks, num_volumes=2, min_confidence=0.)
    assert table['Neuron ID'].tolist() == neurons
    assert table['Manual ID'][0] == 'AVAL'
    given = table['ID1'][table['ID1'] != '']
    assert given.is_unique
    assert table['Certainty'].max() <= 1
    assert table.iloc[-1]['ID1'] == '' and table.iloc[-1]['Most likely'] == ''
    assert side is not None and manual_side is None
