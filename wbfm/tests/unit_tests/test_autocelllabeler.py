"""
Red-channel neuron IDs: the network's input (head found, rotated and resampled) and output (probabilities per neuron)

The published weights are not needed; the network has random weights here
"""
import numpy as np
import pytest
import torch
from scipy import ndimage

from wbfm.utils.nn_utils.autocelllabeler import INPUT_SHAPE, NUM_CLASSES, VOXEL_SIZE_UM, HeadPose, \
    RedAutoCellLabeler, _voxel_weights, find_head_pose, load_red_autocelllabeler, predict_neurons, predict_voxels, \
    to_network_frame

VOXEL_SIZE = (1.5, 0.325, 0.325)


@pytest.fixture(scope='module')
def small_model():
    torch.manual_seed(0)
    return RedAutoCellLabeler(num_classes=5, channels=(16, 32), num_groups=16).eval()


def test_layers_match_the_published_checkpoint():
    state = RedAutoCellLabeler().state_dict()
    assert len(state) == 44
    assert state['encoders.0.basic_module.SingleConv1.conv.weight'].shape == (32, 1, 3, 3, 3)
    assert state['encoders.3.basic_module.SingleConv2.conv.weight'].shape == (512, 256, 3, 3, 3)
    assert state['decoders.0.basic_module.SingleConv1.conv.weight'].shape == (256, 768, 3, 3, 3)
    assert state['final_conv.weight'].shape == (NUM_CLASSES, 64, 1, 1, 1)


def test_checkpoint_round_trip(tmp_path):
    model = RedAutoCellLabeler(num_classes=7)
    torch.save({'model_state_dict': model.state_dict()}, tmp_path / 'weights.pytorch')
    loaded = load_red_autocelllabeler(tmp_path / 'weights.pytorch', device='cpu')
    assert not loaded.training and loaded.final_conv.out_channels == 7
    for a, b in zip(model.state_dict().values(), loaded.state_dict().values()):
        assert torch.equal(a, b)


def test_neuron_probabilities_are_weighted_voxel_averages(small_model):
    rng = np.random.default_rng(0)
    volume = rng.random(INPUT_SHAPE)
    segmentation = np.zeros(INPUT_SHAPE, dtype=int)
    segmentation[20:26, 50:57, 100:105] = 12
    segmentation[40:44, 20:25, 200:206] = 3
    labels, probabilities = predict_neurons(small_model, volume, segmentation)
    np.testing.assert_array_equal(labels, [3, 12])
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    for label, result in zip(labels, probabilities):
        voxels = np.argwhere(segmentation == label)
        expected = np.average(predict_voxels(small_model, volume, voxels), axis=0,
                              weights=_voxel_weights(segmentation, voxels))
        np.testing.assert_allclose(result, expected, rtol=1e-4)


def test_edge_voxels_have_a_low_weight():
    segmentation = np.zeros((7, 7, 7), dtype=int)
    segmentation[1:6, 1:6, 1:6] = 1
    voxels = np.argwhere(segmentation)
    weights = _voxel_weights(segmentation, voxels)
    inner = ((voxels > 1) & (voxels < 5)).all(axis=1)
    assert (weights[inner] == 1).all() and (weights[~inner] < 0.1).all()


def test_empty_input(small_model):
    empty = np.zeros(INPUT_SHAPE)
    labels, probabilities = predict_neurons(small_model, empty, empty.astype(int))
    assert len(labels) == 0 and probabilities.shape == (0, 5)
    with pytest.raises(ValueError, match='empty'):
        predict_voxels(small_model, empty, np.array([[0, 0, 0]]))
    with pytest.raises(ValueError, match='shape'):
        predict_voxels(small_model, np.zeros((10, 10, 10)), np.array([[0, 0, 0]]))


@pytest.mark.parametrize('angle', [0, 0.6, 2.0])
@pytest.mark.parametrize('mirror', [False, True])
def test_worm_is_rotated_onto_the_x_axis(angle, mirror):
    """Neurons on a line at some angle must end up along x, at the right distances from the center"""
    center = np.array([16.5, 105., 146.])
    along = np.array([-40., -15., 0., 25., 45.])
    positions = center + along[:, None] * np.array([0, np.sin(angle), np.cos(angle)])
    volume = np.zeros((22, 650, 900), dtype=np.uint16)
    for i, position in enumerate(positions):
        z, y, x = np.round(position / VOXEL_SIZE).astype(int)
        volume[z - 1:z + 2, y - 4:y + 5, x - 4:x + 5] = i + 1
    frame = to_network_frame(volume, VOXEL_SIZE, HeadPose(center, angle), mirror=mirror, order=0)
    assert frame.shape == INPUT_SHAPE
    found = np.array(ndimage.center_of_mass(frame > 0, frame, np.arange(1, 6)))
    expected = (np.array(INPUT_SHAPE) - 1) / 2 + np.outer(along, [0, 0, 1]) / VOXEL_SIZE_UM
    np.testing.assert_allclose(found, expected, atol=1.5)


def test_mirror_flips_one_axis():
    rng = np.random.default_rng(0)
    volume = rng.integers(0, 100, (22, 300, 500)).astype(np.uint16)
    pose = HeadPose(np.array([15., 48., 80.]), 0.3)
    image, mirrored = (to_network_frame(volume, VOXEL_SIZE, pose, mirror=m) for m in (False, True))
    np.testing.assert_allclose(mirrored, image[:, ::-1], atol=1e-2)


def test_find_head_pose():
    """The head is the densest group of neurons, not the middle of all neurons"""
    rng = np.random.default_rng(0)
    angle = 0.5
    direction, across = np.array([0, np.sin(angle), np.cos(angle)]), np.array([0, np.cos(angle), -np.sin(angle)])
    center = np.array([15., 100., 150.])
    head = center + rng.normal(0, 20, (120, 1)) * direction + rng.normal(0, 5, (120, 1)) * across
    nerve_cord = center + np.linspace(60, 160, 15)[:, None] * direction
    pose = find_head_pose(np.concatenate([head, nerve_cord]))
    assert np.linalg.norm(pose.center - center) < 8
    assert abs(np.sin(pose.angle - angle)) < 0.1
