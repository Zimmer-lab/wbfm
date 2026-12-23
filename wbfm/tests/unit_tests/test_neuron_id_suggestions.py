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
from wbfm.utils.nn_utils import neuron_id_suggestions
from wbfm.utils.nn_utils.neuron_id_activity import ActivityPatterns
from wbfm.utils.nn_utils.neuron_id_suggestions import ORIENTATIONS, LyingSide, NeuronIdNetworks, PositionClassifier, \
    assign_names, combine_predictions, describe_side, load_neuron_id_networks, lying_side, lying_side_from_ids, \
    positions_in_head, predict_volume, suggest_neuron_ids, suggestions_table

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
    assert loaded.untested_names == ()  # Optional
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


def test_orientations_are_rotations():
    assert len(set(ORIENTATIONS)) == 4
    # A mirror image would exchange left and right
    assert all(np.prod(orientation) == 1 for orientation in ORIENTATIONS)


def test_image_predictions_belong_to_the_right_neuron_and_name(networks, recording, monkeypatch):
    """The labeler is replaced: neuron k gets class k % 5 + 1, in every orientation"""
    frames = []
    to_network_frame = neuron_id_suggestions.to_network_frame

    def record_frame(*args, **kwargs):
        frames.append(kwargs)
        return to_network_frame(*args, **kwargs)

    def labeler(model, image, segmentation):
        labels = np.unique(segmentation)[1:]
        p = np.full((len(labels), 7), 0.01)
        p[np.arange(len(labels)), labels % 5 + 1] = 0.94
        return labels, p

    monkeypatch.setattr(neuron_id_suggestions, 'to_network_frame', record_frame)
    monkeypatch.setattr(neuron_id_suggestions, 'predict_neurons', labeler)
    image, segmentation = recording
    # Labels with gaps, and the neurons at the ends, which the network does not see, have labels in the middle
    segmentation = np.where(segmentation > 0, 3 * ((segmentation.astype(int) + 20) % 40 + 1), 0)
    labels, _, _, from_image = predict_volume(networks, image, segmentation, (1.5, 0.325, 0.325))
    seen = np.isfinite(from_image).all(axis=1)
    assert seen.sum() > 30 and seen[-1] and not seen.all()
    # Class i + 1 is name i
    np.testing.assert_array_equal(from_image[seen].argmax(axis=1), labels[seen] % 5)
    # Our images are mirrored compared to those of the paper
    assert [frame['mirror'] for frame in frames] == [True, True]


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


def test_one_wrong_pair_does_not_decide_the_side():
    ids = {i: name for i, name in enumerate(f'N{k}{side}' for k in range(10) for side in 'LR')}
    depth = np.tile([10., 12.], 10)
    depth[0] = 36
    side = lying_side_from_ids(ids, depth)
    assert side.higher_side == 'right'
    assert side.agreement == pytest.approx(0.8)


def test_duplicate_manual_ids_are_not_used():
    assert lying_side_from_ids({0: 'AVAL', 1: 'AVAR', 2: 'AVAL'}, np.array([1., 2., 3.])) is None


def test_unlikely_pairs_are_not_counted():
    p = np.full((6, 6), 0.02)
    p[0, 0] = p[1, 1] = 0.9
    assert lying_side(p, np.arange(6.), NAMES).num_pairs == 1


def test_swapped_manual_ids_give_a_warning():
    left, right = LyingSide(11., 0.95, 25), LyingSide(-11., 1., 12)
    assert not any('WARNING' in line for line in describe_side(left, left))
    assert 'swapped' in describe_side(left, right)[-1]
    assert not any('WARNING' in line for line in describe_side(left, right._replace(num_pairs=1)))
    assert 'by eye' in describe_side(left._replace(agreement=0.3), None)[-1]
    for unknown in (None, left._replace(num_pairs=2)):
        assert ['could not be found' in line for line in describe_side(unknown, right)] == [True]


def _project(num_volumes=10, on_green=False, labels=None, **changes):
    """Volume t of each array holds t, plus 100 in the channel that was not segmented and 1000 in the masks"""
    neurons = [f'neuron_{i:03d}' for i in range(len(labels[0]))]
    tracks = pd.DataFrame(labels, columns=pd.MultiIndex.from_product([neurons, ['raw_segmentation_id']]))
    red, green, masks = [[np.full((1, 1, 1), t + offset) for t in range(num_volumes)]
                         for offset in (100 * on_green, 100 * (not on_green), 1000)]
    units = SimpleNamespace(zimmer_um_per_pixel_z=1.5, zimmer_fluroscence_um_per_pixel_xy=0.325)
    config = dict(dataset_params=dict(segment_and_track_on_green_channel=on_green))
    project = dict(final_tracks=tracks, raw_segmentation=masks, red_data=red, green_data=green,
                   logger=SimpleNamespace(info=print, warning=print), physical_unit_conversion=units,
                   project_config=SimpleNamespace(config=config), dict_numbers_to_neuron_names=lambda: {})
    return SimpleNamespace(**{**project, **changes})


@pytest.mark.parametrize('on_green', [False, True])
def test_names_and_side_of_a_project(networks, monkeypatch, on_green):
    """The label of each neuron changes over time; the network is replaced and knows the name of each label"""
    used = []

    def predict(_, image, segmentation, voxel_size_um):
        t = image.item()
        used.append(t)
        assert segmentation.item() == 1000 + t
        assert tuple(voxel_size_um) == (1.5, 0.325, 0.325)
        # Label 10 + t + i is name i; label 5 is another cell
        labels = np.r_[5, 10 + t + np.arange(5)]
        p = np.full((6, 6), 0.02)
        p[np.arange(6), [5, 0, 1, 2, 3, 4]] = 0.9
        return labels, np.array([0., 20, 10, 15, 20, 10]), np.log(p), np.log(p)

    monkeypatch.setattr(neuron_id_suggestions, 'predict_volume', predict)
    # Neurons: RIMR, another cell, AVAL, RIML, never found, AVAR, RID
    labels = np.array([[14 + t, 5, 10 + t, 13 + t, np.nan, 11 + t, 12 + t] for t in range(10)])
    manual = {'neuron_002': ('AVAR ', 2), 'neuron_005': ('AVAL', 2), 'neuron_006': ('', 0)}
    project = _project(on_green=on_green, labels=labels, dict_numbers_to_neuron_names=lambda: manual)
    table, side, manual_side = suggest_neuron_ids(project, networks, num_volumes=3)
    assert len(set(used)) == 3 and max(used) < 10
    assert table['ID1'].tolist() == ['RIMR', '', 'AVAL', 'RIML', '', 'AVAR', 'RID']
    assert table['Certainty'].tolist() == [1, 0, 1, 1, 0, 1, 1]
    assert table['Manual ID'].tolist() == ['', '', 'AVAR', '', '', 'AVAL', '']
    assert (side.higher_side, side.left_minus_right_um, side.num_pairs) == ('left', 10, 2)
    assert manual_side.higher_side == 'right'


def test_untested_names_are_never_certain():
    p = np.array([[.9, .06, .04], [.05, .9, .05]])
    table = suggestions_table(['a', 'b'], p, ['AVAL', 'I1L'], {}, untested_names=['I1L'])
    # Still suggested, also with a high minimum
    assert table['ID1'].tolist() == ['AVAL', 'I1L']
    assert suggestions_table(['a', 'b'], p, ['AVAL', 'I1L'], {}, .8, ['I1L'])['ID1'].tolist() == ['AVAL', 'I1L']
    assert table['Certainty'].tolist() == [1, 0]
    assert table['Confidence'].tolist() == [.9, .5]
    assert table['Most likely'].tolist() == ['AVAL 0.90, I1L 0.06', 'I1L 0.50, AVAL 0.05']


def test_projects_that_can_not_be_used(networks):
    labels = np.ones((10, 3))
    with pytest.raises(ValueError, match='tracks'):
        suggest_neuron_ids(_project(labels=labels, final_tracks=None), networks)
    with pytest.raises(ValueError, match='video'):
        suggest_neuron_ids(_project(labels=labels, red_data=None), networks)
    with pytest.raises(ValueError, match='fewer than'):
        suggest_neuron_ids(_project(labels=labels), networks)


def test_video_shorter_than_the_tracks(networks, monkeypatch):
    p = np.log(np.full((1, 6), 1 / 6))
    monkeypatch.setattr(neuron_id_suggestions, 'predict_volume', lambda *_: (np.array([1]), np.zeros(1), p, p))
    table, _, _ = suggest_neuron_ids(_project(num_volumes=5, labels=np.ones((10, 3))), networks, num_volumes=8)
    assert len(table) == 3


@pytest.mark.parametrize('on_green', [False, True])
def test_whole_calculation_runs_for_a_project(networks, recording, on_green):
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


def test_certainty_agrees_with_the_shown_confidence():
    """The GUI shows a question mark below 75%, and hides names by their (rounded) confidence"""
    table = suggestions_table(['a', 'b'], np.array([[.747, .1, .153], [.1, .744, .156]]), ['AVAL', 'AVAR'], {})
    assert table['Confidence'].tolist() == [.75, .74]
    assert table['Certainty'].tolist() == [1, 0]


def test_activity_is_optional_and_shown_in_the_table(networks, monkeypatch):
    """Two neurons look the same, so only the activity can tell which one is RIML"""
    p = np.full((3, 6), .01)
    p[0, 0], p[1:, 3], p[1, 4], p[2, 4] = .95, .55, .41, .41
    monkeypatch.setattr(neuron_id_suggestions, 'predict_volume',
                        lambda *_: (np.array([1, 2, 3]), np.zeros(3), np.log(p), np.log(p)))
    correlations = np.array([[np.nan, -1, 1], [-1, np.nan, -.5], [1, -.5, np.nan]])
    monkeypatch.setattr(neuron_id_suggestions, 'activity_correlations', lambda project_data, neurons: correlations)
    # RIML is correlated with AVAL, RIMR is anticorrelated (not true, but easy to test)
    mean = np.zeros((5, 5))
    mean[[3, 0], [0, 3]], mean[[4, 0], [0, 4]] = 1, -1
    known = mean != 0
    patterns = ActivityPatterns(NAMES, np.arange(5), mean, np.full((5, 5), .5), np.zeros(5), np.ones(5), known, .3)
    project = _project(labels=np.tile([1, 2, 3], (10, 1)))

    without, *sides_without = suggest_neuron_ids(project, networks, num_volumes=2)
    table, *sides = suggest_neuron_ids(project, networks, num_volumes=2, activity_patterns=patterns)
    assert table['ID1'].tolist() == ['AVAL', 'RIMR', 'RIML']
    assert table['ID1 without activity'].tolist() == without['ID1'].tolist() != table['ID1'].tolist()
    assert 'ID1 without activity' not in without
    assert sides == sides_without
    with pytest.raises(ValueError, match='other networks'):
        suggest_neuron_ids(project, networks, activity_patterns=patterns._replace(names=NAMES[::-1]))
