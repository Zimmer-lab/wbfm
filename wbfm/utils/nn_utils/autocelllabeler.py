"""
The red-channel-only AutoCellLabeler network of Atanas et al. (eLife 2025, https://doi.org/10.7554/eLife.108159): gives
each segmented neuron in the head an ID (e.g. AVAL) from one volume of the red channel

This file only holds the network and its input / output format. The network is a standard 3D U-Net (Wolny et al. 2020),
written here from its description with the layer names of the published weights, because the published code is GPL-3.0.
The weights are CC0: https://doi.org/10.7910/DVN/8UE0H9 (AutoCellLabeler.tar.zst).

See docs/red_channel_neuron_ids.md
"""
from pathlib import Path
from typing import List, NamedTuple, Tuple, Union

import h5py
import numpy as np
import torch
from scipy import ndimage
from torch import nn
from torch.nn import functional

# Input of the network: (z, y, x) voxels, with the worm along x
INPUT_SHAPE = (64, 120, 284)
VOXEL_SIZE_UM = 0.54  # isotropic
NUM_CLASSES = 185  # background (class 0) and 184 names

# Classes with too few examples in the training data to be trusted, according to the authors
UNRELIABLE_CLASSES = frozenset([
    'glia', 'granule', 'RIFL', 'RIFR', 'AFDL', 'AFDR', 'RMFL', 'RMFR', 'SIADL', 'SIADR', 'VA01', 'VD01', 'AVG', 'DD01',
    'SABVL', 'SABVR', 'SIBDL', 'SIBDR', 'ADFL', 'RIGL', 'RIGR', 'AVFL', 'DB02'])

# Weight of the edge voxels of a neuron when its voxels are averaged
_EDGE_WEIGHT = 0.01


def _conv_layer(in_channels, out_channels, num_groups):
    layer = nn.Sequential()
    layer.add_module('groupnorm', nn.GroupNorm(num_groups if in_channels >= num_groups else 1, in_channels))
    layer.add_module('conv', nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False))
    layer.add_module('ReLU', nn.ReLU(inplace=True))
    return layer


class _Level(nn.Module):
    """Two convolutions, at one resolution"""
    def __init__(self, in_channels, mid_channels, out_channels, num_groups):
        super().__init__()
        self.basic_module = nn.Sequential()
        self.basic_module.add_module('SingleConv1', _conv_layer(in_channels, mid_channels, num_groups))
        self.basic_module.add_module('SingleConv2', _conv_layer(mid_channels, out_channels, num_groups))

    def forward(self, x):
        return self.basic_module(x)


class RedAutoCellLabeler(nn.Module):
    """3D U-Net; returns the logits of each class for each voxel"""
    def __init__(self, num_classes=NUM_CLASSES, channels=(64, 128, 256, 512), num_groups=16):
        super().__init__()
        inputs = (1,) + tuple(channels[:-1])
        self.encoders = nn.ModuleList(
            [_Level(i, max(o // 2, i), o, num_groups) for i, o in zip(inputs, channels)])
        self.decoders = nn.ModuleList(
            [_Level(low + skip, skip, skip, num_groups) for low, skip in zip(channels[:0:-1], channels[-2::-1])])
        self.final_conv = nn.Conv3d(channels[0], num_classes, 1)

    def forward(self, x):
        skipped = []
        for i, encoder in enumerate(self.encoders):
            x = encoder(x if i == 0 else functional.max_pool3d(x, 2))
            skipped.append(x)
        skipped.pop()
        for decoder in self.decoders:
            skip = skipped.pop()
            x = decoder(torch.cat([skip, functional.interpolate(x, size=skip.shape[2:], mode='nearest')], dim=1))
        return self.final_conv(x)


def load_red_autocelllabeler(weights_fname: Union[str, Path], device=None) -> RedAutoCellLabeler:
    """Loads the published checkpoint, or any file with its model_state_dict"""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    # weights_only: do not run code that is stored in a downloaded file
    state = torch.load(weights_fname, map_location='cpu', weights_only=True)
    state = state.get('model_state_dict', state)
    model = RedAutoCellLabeler(num_classes=state['final_conv.weight'].shape[0])
    model.load_state_dict(state)
    return model.eval().to(device)


def load_class_names(fname: Union[str, Path]) -> List[str]:
    """Names of all classes from the published extracted_neuron_ids file; class 0 is the background ('')"""
    with h5py.File(fname, 'r') as f:
        return [''] + [name.decode('utf-8') for name in f['neuron_ids'][:]]


def predict_voxels(model: RedAutoCellLabeler, volume: np.ndarray, voxels: np.ndarray) -> np.ndarray:
    """
    Class probabilities, shape (number of voxels, number of classes), of the given voxels of a volume

    The network is applied once to the whole volume. This gives the published predictions; the overlapping patches of
    the published config file do not.

    Parameters
    ----------
    model
    volume: red channel, shape INPUT_SHAPE. It is scaled from its minimum and maximum to [-1, 1]
    voxels: indices (z, y, x), shape (number of voxels, 3)
    """
    if volume.shape != INPUT_SHAPE:
        raise ValueError(f"Expected a volume of shape {INPUT_SHAPE}, got {volume.shape}")
    volume = volume.astype(np.float32)
    low, high = volume.min(), volume.max()
    if not high > low:
        raise ValueError("The volume is empty (all voxels have the same value)")
    device = next(model.parameters()).device
    volume = torch.from_numpy(2 * (volume - low) / (high - low) - 1).to(device)
    z, y, x = torch.from_numpy(np.asarray(voxels)).to(device).T
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
        logits = model(volume[None, None])[0][:, z, y, x]
    return torch.softmax(logits.T.float(), dim=1).cpu().numpy()


def _voxel_weights(segmentation: np.ndarray, voxels: np.ndarray) -> np.ndarray:
    """Low weight for voxels at the edge of their neuron, i.e. with only one of two opposite neighbors in it"""
    padded = np.pad(segmentation, 1, mode='edge')
    center = voxels + 1
    label = padded[tuple(center.T)]
    is_edge = np.zeros(len(voxels), dtype=bool)
    for step in np.eye(3, dtype=int):
        is_edge |= (padded[tuple((center - step).T)] == label) != (padded[tuple((center + step).T)] == label)
    return np.where(is_edge, _EDGE_WEIGHT, 1.0)


def predict_neurons(model: RedAutoCellLabeler, volume: np.ndarray,
                    segmentation: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Class probabilities of each segmented neuron in a volume, averaged over its voxels

    Returns
    -------
    labels of the segmentation (without 0), and probabilities with shape (number of labels, number of classes)
    """
    voxels = np.argwhere(segmentation > 0)
    if len(voxels) == 0:
        return np.array([], dtype=int), np.zeros((0, model.final_conv.out_channels), dtype=np.float32)
    weights = _voxel_weights(segmentation, voxels)
    order = np.argsort(segmentation[tuple(voxels.T)], kind='stable')
    voxels, weights = voxels[order], weights[order]
    labels, first_voxel = np.unique(segmentation[tuple(voxels.T)], return_index=True)
    probabilities = predict_voxels(model, volume, voxels)
    summed = np.add.reduceat(probabilities * weights[:, None], first_voxel, axis=0)
    return labels.astype(int), summed / summed.sum(axis=1, keepdims=True)


class HeadPose(NamedTuple):
    """Where the head is in a volume: center (z, y, x) in um, and angle of the worm to the x axis in the xy plane"""
    center: np.ndarray
    angle: float


def find_head_pose(centroids_um: np.ndarray, radius_um: float = 60.) -> HeadPose:
    """
    The head from the neuron positions (z, y, x) in um: the densest group of neurons, i.e. the ganglia around the nerve
    ring, and the main direction of the neurons around it. Which end is anterior is not needed: the network was trained
    on images rotated by 180 degrees around any axis
    """
    xy = centroids_um[:, 1:]
    distances = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    center = xy[np.argmax((distances < radius_um / 3).sum(axis=1))]
    for _ in range(10):
        nearby = np.linalg.norm(xy - center, axis=1) < radius_um
        center = np.median(xy[nearby], axis=0)
    offsets = xy[nearby] - xy[nearby].mean(axis=0)
    dy, dx = np.linalg.eigh(offsets.T @ offsets)[1][:, -1]
    center_z = np.median(centroids_um[nearby, 0])
    return HeadPose(np.array([center_z, *center]), float(np.arctan2(dy, dx)))


def to_network_frame(volume: np.ndarray, voxel_size_um, pose: HeadPose, mirror=False, order=1) -> np.ndarray:
    """
    Cuts out the head as the network expects it: INPUT_SHAPE isotropic voxels, with the worm along x

    Parameters
    ----------
    volume: image or segmentation, (z, y, x)
    voxel_size_um: (z, y, x)
    pose
    mirror: mirror the image, for microscopes that show the worm mirrored compared to the training data
    order: 1 (linear) for images, 0 (nearest) for a segmentation
    """
    voxel_size_um = np.asarray(voxel_size_um, dtype=float)
    cos, sin = np.cos(pose.angle), np.sin(pose.angle)
    # Network voxels to um in the volume, relative to the center of the head
    rotation = np.array([[1, 0, 0], [0, cos, sin], [0, -sin, cos]])
    if mirror:
        rotation = rotation @ np.diag([1, -1, 1])
    matrix = rotation * VOXEL_SIZE_UM / voxel_size_um[:, None]
    middle = (np.array(INPUT_SHAPE) - 1) / 2
    offset = pose.center / voxel_size_um - matrix @ middle
    if order == 0:
        return ndimage.affine_transform(volume, matrix, offset, INPUT_SHAPE, order=0, cval=0)
    volume = volume.astype(np.float32)
    # Images are padded with the background, and smoothed where the network has larger voxels
    background = np.median(volume)
    sigma = 0.5 * np.sqrt(np.maximum((VOXEL_SIZE_UM / voxel_size_um) ** 2 - 1, 0))
    return ndimage.affine_transform(ndimage.gaussian_filter(volume, sigma), matrix, offset, INPUT_SHAPE, order=order,
                                    cval=background)
