"""The Barlow frame path must preserve the metadata row index used by matching."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('barlow_track')

import torch

from wbfm.utils.neuron_matching.feature_pipeline import calculate_frame_objects_full_video
from barlow_track.utils import barlow
from barlow_track.utils.volume_data import VolumeCoordsDataset


class PositionModel(torch.nn.Module):
    def fused_descriptors(self, crops, kpts):
        assert not self.training and not torch.is_grad_enabled()
        assert crops.shape == (len(kpts), 1, 16, 4, 4)
        assert kpts.device == crops.device
        return torch.cat([kpts, crops[:, :, 8, 2, 2]], dim=1)

    def embed_with_position(self, crops, kpts):
        return 2 * self.fused_descriptors(crops, kpts)


def frames(monkeypatch, model, projected):
    points = [[], [[9., 7., 6.]], [[8., 7.8, 6.], [8., 2., 3.]]]
    metadata = SimpleNamespace(detect_neurons_from_file=lambda t, **kw: np.array(points[t]))
    project = SimpleNamespace(segmentation_metadata=metadata)
    video = np.broadcast_to(np.arange(12, dtype=np.uint32)[None, None, :, None], (3, 16, 12, 12))
    args = SimpleNamespace(target_sz_z=16, target_sz_xy=4)
    monkeypatch.setattr(barlow, 'load_barlow_model', lambda path: (torch.device('cpu'), model, args))
    opts = dict(network_path='test.pth', use_projection_space=projected)
    result = calculate_frame_objects_full_video(
        video, range(3), 'video', project_data=project, encoder_opt=opts, use_barlow_network=True,
        preprocessing_settings=SimpleNamespace(alpha_is_ready=True, alpha_red=1))
    assert opts == dict(network_path='test.pth', use_projection_space=projected)
    return result


@pytest.mark.parametrize('projected', [False, True])
def test_whole_frame_positions_and_crops(monkeypatch, projected):
    result = frames(monkeypatch, PositionModel(), projected)
    assert result[0].all_features is None
    assert result[1].all_features.shape == (1, 4)
    f = result[2]
    assert f.features_to_neurons == {0: 0, 1: 1}
    expected = VolumeCoordsDataset._normalize(torch.tensor(f.neuron_locs).float(), f.vol_shape)
    features = f.all_features / (2 if projected else 1)
    np.testing.assert_allclose(features[:, :3], expected.numpy())
    # x=7.8 truncates to 7, giving crop [5,6,7,8]. Second crop [0,1,2,3].
    np.testing.assert_allclose(features[:, 3], [7/8, 2/8])


def test_image_only_backbone(monkeypatch):
    model = torch.nn.Module()
    model.backbone = torch.nn.Flatten()
    assert frames(monkeypatch, model, False)[1].all_features.shape == (1, 16 * 4 * 4)


def test_refuse_partial_checkpoint(monkeypatch):
    model = PositionModel()
    model.partial_load = ['norm_context.weight']
    with pytest.raises(ValueError, match='norm_context'):
        frames(monkeypatch, model, False)
