from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import zarr

from wbfm.utils.segmentation.util.utils_segmentation_proxies import (
    ProxyInputs, compute_segmentation_proxies, proxy_inputs_from_project,
)


@pytest.fixture
def proxy_project(tmp_path, monkeypatch):
    from wbfm.utils.projects.finished_project_data import ProjectData
    shape = (6, 2, 8, 8)
    video = tmp_path / 'green.zarr'
    masks = tmp_path / 'masks.zarr'
    zarr.save(str(video), np.arange(np.prod(shape), dtype=np.uint16).reshape(shape))
    zarr.save(str(masks), np.ones((4, *shape[1:]), dtype=np.uint16))
    prep = SimpleNamespace(get_path_to_preprocessed_data=lambda red_not_green: 'red.zarr' if red_not_green else video)
    cfg = SimpleNamespace(config={}, project_dir=tmp_path, num_frames=4, start_volume=0,
                          get_preprocessing_class=lambda **_: prep,
                          get_traces_config=lambda: SimpleNamespace(resolve_relative_path_from_config=lambda _: masks))
    project_data = SimpleNamespace(project_config=cfg, red_data=np.empty(8))
    monkeypatch.setattr(ProjectData, 'load_final_project_data', lambda _: project_data)
    return cfg


def test_proxy_range_defaults_to_configured_frames(proxy_project):
    inp = proxy_inputs_from_project(proxy_project.project_dir, channel='green')
    assert (inp.start, inp.end) == (0, 4)
    proxy_project.start_volume, proxy_project.num_frames = 1, 3
    inp = proxy_inputs_from_project(proxy_project.project_dir, start=2, channel='green')
    assert (inp.start, inp.end) == (2, 4)
    inp = proxy_inputs_from_project(proxy_project.project_dir, channel='green')
    assert (inp.start, inp.end) == (1, 4)


@pytest.mark.parametrize('start,end,static,reason', [(0, 5, False, 'mask'), (0, 7, True, 'video'),
                                                      (-1, 2, False, 'range'), (2, 2, False, 'range')])
def test_proxy_range_checked_before_scoring(proxy_project, start, end, static, reason):
    masks = 'reindexed'
    if static:
        masks = proxy_project.project_dir / 'static.npy'
        np.save(masks, np.ones((2, 8, 8), dtype=np.uint16))
        assert proxy_inputs_from_project(proxy_project.project_dir, masks=masks, channel='green', end=6).end == 6
        proxy_project.num_frames = None
        assert proxy_inputs_from_project(proxy_project.project_dir, masks=masks, channel='green').end == 6
    with pytest.raises(ValueError, match=reason):
        proxy_inputs_from_project(proxy_project.project_dir, masks=masks, channel='green', start=start, end=end)


@pytest.mark.parametrize('n_labels', [1, 0])
def test_proxy_report_without_label_pairs(tmp_path, n_labels):
    video = str(tmp_path / 'video.zarr')
    movie = np.random.default_rng(42).normal(size=(40, 2, 8, 8)).astype(np.float32)
    movie[:, 1, 3, 4] += 10
    zarr.save(video, movie)
    masks = str(tmp_path / 'masks.zarr')
    labels = np.zeros(movie.shape, np.uint16)
    labels[:, 1, 3, 4] = n_labels
    zarr.save(masks, labels)
    out = tmp_path / 'report'
    compute_segmentation_proxies(ProxyInputs(video, masks, 0, 40, n_workers=1, baseline_window=8), out)
    summary = pd.read_csv(out / 'summary.csv', index_col=0, header=None).iloc[:, 0]
    neurons = pd.read_csv(out / 'per_neuron.csv', index_col='label')
    assert summary.n_labels == len(neurons) == n_labels
    assert summary.n_volumes == 40 and summary.n_adjacent_pairs == 0
    assert np.isnan(summary.median_distant_corr) and np.isnan(summary.median_adjacent_corr)
    if n_labels:
        assert neurons.loc[1, 'presence'] == 1 and neurons.loc[1, 'mean_size_vox'] == 1
        assert neurons.loc[1, 'iou_halves'] == 1 and neurons.loc[1, 'voxel_corr'] == pytest.approx(1)
        assert neurons.loc[1, 'n_neighbours_corr_gt_0.9'] == 0
