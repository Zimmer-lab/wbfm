"""Lossless reference labels and crossfades from moved or migrated per-run stores."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wbfm.tests.unit_tests.test_reference_segmentation_segments import _blend_fixture
from wbfm.utils.external.utils_zarr import zip_raw_data_zarr
from wbfm.utils.segmentation.util.utils_reference_segmentation import load_reference_labels, save_reference_labels
from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import LABEL_VIDEO_TRACES, blend_segment_traces


@pytest.mark.parametrize('name', ['masks_ref', 'masks_ref_shared', 'masks_ref_propagated'])
def test_compressed_and_legacy_labels(tmp_path, name):
    labels = np.zeros((4, 16, 16), dtype=np.uint32)
    labels[:, 2, 5] = 65537
    path = tmp_path / name
    np.save(path, labels)
    legacy = load_reference_labels(path)
    assert legacy.dtype == labels.dtype
    np.testing.assert_array_equal(legacy, labels)

    updated = labels + 3
    save_reference_labels(path, updated)
    assert path.with_suffix('.npz').stat().st_size < updated.nbytes
    actual = load_reference_labels(path.with_suffix('.npy'))
    assert actual.dtype == updated.dtype
    np.testing.assert_array_equal(actual, updated)


def test_trace_manifest_reads_directory_or_zip_in_either_direction(tmp_path):
    root, red, df, _, _ = _blend_fixture(tmp_path)

    def traces():
        return blend_segment_traces(root, df.copy(), None, red, None, n_workers=1, **LABEL_VIDEO_TRACES)[0]

    expected = traces()  # legacy manifest and directory stores
    assert expected[('neuron_001', 'intensity_image')].max() > 0
    with np.load(root / 'segments.npz') as archive:
        manifest = dict(archive)
    first, second = manifest['segment_masks']
    zip_raw_data_zarr(root / first)
    pd.testing.assert_frame_equal(traces(), expected)  # legacy path, only the zip exists
    manifest['segment_masks'] = [first + '.zip', second + '.zip']
    np.savez(root / 'segments.npz', **manifest)
    pd.testing.assert_frame_equal(traces(), expected)  # zip path, second run is a directory


def test_napari_raw_layer_from_zipped_project(tmp_path):
    from napari.components import ViewerModel
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util.utils_pipeline import zip_mask_folder_and_update_config
    from wbfm.utils.visualization.napari_from_project_data_class import NapariLayerInitializer

    project = make_synthetic_project(tmp_path, num_frames=3)
    cfg = ModularProjectConfig(str(project.project_config_fname))
    segment = cfg.get_segmentation_config()
    zip_mask_folder_and_update_config(segment, segment.resolve_relative_path_from_config('output_masks'))
    data = ProjectData.load_final_project_data_from_config(cfg)
    viewer = ViewerModel()
    NapariLayerInitializer.add_layers_to_viewer(data, viewer, which_layers=['Raw segmentation'])
    layer = viewer.layers['Raw segmentation']
    assert not layer.editable
    np.testing.assert_array_equal(layer.data[1], project.masks[1])


@pytest.mark.parametrize('storage', ['zip', 'directory'])
def test_project_reads_borrowed_masks_when_config_names_sibling(tmp_path, storage):
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.projects.utils_project_status import check_segmentation

    sp = make_synthetic_project(tmp_path, num_frames=3)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    seg = cfg.get_segmentation_config()
    other = tmp_path / 'owner'
    other.mkdir()
    folder = other / 'custom.zarr'
    Path(seg.resolve_relative_path_from_config('output_masks')).rename(folder)
    configured = folder.with_suffix('.zarr.zip')
    if storage == 'zip':
        zip_raw_data_zarr(folder)
        configured = folder
    seg.config['output_masks'] = str(configured)
    seg.update_self_on_disk()
    assert not configured.exists()
    assert check_segmentation(cfg)
    data = ProjectData.load_final_project_data_from_config(cfg)
    assert data.check_segmentation()
    np.testing.assert_array_equal(data.raw_segmentation[:], sp.masks)
