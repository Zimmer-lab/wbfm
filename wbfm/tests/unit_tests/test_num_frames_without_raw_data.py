"""
The number of volumes (num_frames) and z slices of a project must be known without the raw data, which may be deleted
after the pipeline ran

The config keys are only set by users (preprocessing does not write them). get_num_frames_robust /
get_num_slices_robust read the config, then the raw data, then the preprocessed red data; the last must give the same
number as the raw data. Uses the tiny synthetic projects of test_single_channel_preprocessing
"""
import shutil
from pathlib import Path

import dask.array as da
import pandas as pd
import pytest
import zarr

from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
from wbfm.utils.general.preprocessing.utils_preprocessing import PREPROCESSED_ATTR_REMOVED_VOLUMES, PreprocessingSettings
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
# Fixtures and helpers (use_local_project_defaults is autouse)
from wbfm.tests.unit_tests.test_single_channel_preprocessing import use_local_project_defaults, warp_mat_spy, \
    synthetic_video, create_project, run_preprocessing, NUM_VOLUMES, NUM_PLANES, SZ


@pytest.fixture
def raw_data(monkeypatch):
    """Synthetic raw data that can be 'deleted': then opening it raises FileNotFoundError, like the real reader"""
    state = {'deleted': False}
    videos = {True: synthetic_video(0), False: synthetic_video(1)}

    def fake_open(self, red_not_green=True, DEBUG=False):
        if state['deleted']:
            raise FileNotFoundError("File ..._Ch0 does not exist")
        return da.from_array(videos[red_not_green], chunks=(1, NUM_PLANES, SZ, SZ))

    monkeypatch.setattr(PreprocessingSettings, 'open_raw_data_as_4d_dask', fake_open)
    return state


def reload(cfg):
    return ModularProjectConfig(cfg.absolute_self_path)


def stored_num_frames(cfg):
    return cfg.config['dataset_params'].get('num_frames'), cfg.config['deprecated_dataset_params'].get('num_frames')


def preprocessed_red(cfg):
    return cfg.get_preprocessing_class().get_path_to_preprocessed_data(red_not_green=True)


def preprocessed_project_without_num_frames(tmp_path, raw_data, zip_zarr=True, config_edits=(), padded=False):
    """A preprocessed project whose raw data was then deleted; num_frames and num_slices are not in the config"""
    cfg = create_project(tmp_path, channels=(0, 1))
    for section, key, value in config_edits:
        cfg.config[section][key] = value
    cfg.config['deprecated_dataset_params']['num_slices'] = None
    cfg.update_self_on_disk()
    if padded:
        prep = cfg.get_preprocessing_config()
        prep.config['pad_to_align_with_original'] = True
        prep.update_self_on_disk()
    cfg = run_preprocessing(reload(cfg), zip_zarr)
    # Preprocessing does not write num_frames; only users set it
    assert stored_num_frames(cfg) == (None, None)
    raw_data['deleted'] = True
    return reload(cfg)


@pytest.mark.parametrize('channels', [(0, 1), (0,)])
def test_preprocessing_does_not_write_num_frames(tmp_path, raw_data, warp_mat_spy, channels):
    cfg = run_preprocessing(create_project(tmp_path, channels=channels), zip_zarr=True)
    assert stored_num_frames(cfg) == (None, None)
    raw_data['deleted'] = True
    assert reload(cfg).get_num_frames_robust() == NUM_VOLUMES


@pytest.mark.parametrize('zip_zarr', [True, False])
def test_robust_getters_fall_back_to_preprocessed_data(tmp_path, raw_data, warp_mat_spy, zip_zarr):
    cfg = preprocessed_project_without_num_frames(tmp_path, raw_data, zip_zarr)
    assert cfg.num_frames is None and cfg.num_slices is None

    assert cfg.get_num_frames_robust() == NUM_VOLUMES
    assert cfg.get_num_slices_robust() == NUM_PLANES
    # Only reads; nothing is written to the config
    assert stored_num_frames(reload(cfg)) == (None, None)


@pytest.mark.parametrize('config_edits, preprocessed_length', [
    ([('deprecated_dataset_params', 'bigtiff_start_volume', 2)], NUM_VOLUMES - 2),
    ([('dataset_params', 'start_volume', 2)], NUM_VOLUMES),
    ([('deprecated_dataset_params', 'start_volume', 2)], NUM_VOLUMES),
    ([('deprecated_dataset_params', 'bigtiff_start_volume', 2), ('dataset_params', 'start_volume', 3)],
     NUM_VOLUMES - 2),
])
def test_fallback_matches_raw_data_with_start_volumes(tmp_path, raw_data, warp_mat_spy, config_edits,
                                                      preprocessed_length):
    # Preprocessing does not write the first bigtiff_start_volume volumes, but the raw data has them; start_volume
    # changes neither length
    cfg = preprocessed_project_without_num_frames(tmp_path, raw_data, config_edits=config_edits)
    red = zarr_reader_folder_or_zipstore(preprocessed_red(cfg))
    assert red.shape[0] == preprocessed_length
    assert red.attrs[PREPROCESSED_ATTR_REMOVED_VOLUMES] == NUM_VOLUMES - preprocessed_length
    raw_data['deleted'] = False
    from_raw_data = reload(cfg).get_num_frames_robust()
    assert from_raw_data == NUM_VOLUMES

    raw_data['deleted'] = True
    cfg = reload(cfg)
    assert cfg.get_num_frames_robust() == from_raw_data
    assert cfg.get_num_slices_robust() == NUM_PLANES


def test_fallback_with_padded_preprocessed_data(tmp_path, raw_data, warp_mat_spy):
    config_edits = [('deprecated_dataset_params', 'bigtiff_start_volume', 2)]
    cfg = preprocessed_project_without_num_frames(tmp_path, raw_data, config_edits=config_edits, padded=True)
    red = zarr_reader_folder_or_zipstore(preprocessed_red(cfg))
    assert red.shape[0] == NUM_VOLUMES
    assert red.attrs[PREPROCESSED_ATTR_REMOVED_VOLUMES] == 0
    raw_data['deleted'] = False
    from_raw = reload(cfg).get_num_frames_robust()
    raw_data['deleted'] = True
    assert cfg.get_num_frames_robust() == from_raw == NUM_VOLUMES

    # A recorded zero takes precedence even if the current settings would trim the video.
    cfg.get_preprocessing_class().pad_to_align_with_original = False
    assert cfg.get_num_frames_robust() == NUM_VOLUMES


@pytest.mark.parametrize('padded, offset', [(False, 2), (True, 2), (False, -1)])
def test_fallback_for_older_store_without_attribute(tmp_path, raw_data, warp_mat_spy, padded, offset):
    edits = [('deprecated_dataset_params', 'bigtiff_start_volume', offset)]
    cfg = preprocessed_project_without_num_frames(tmp_path, raw_data, zip_zarr=False, config_edits=edits, padded=padded)
    red = zarr.open(preprocessed_red(cfg), mode='r+')
    del red.attrs[PREPROCESSED_ATTR_REMOVED_VOLUMES]

    assert cfg.get_num_frames_robust() == NUM_VOLUMES
    assert PREPROCESSED_ATTR_REMOVED_VOLUMES not in zarr.open(preprocessed_red(cfg), mode='r').attrs


@pytest.mark.parametrize('broken', ['empty_zip', 'empty_folder', 'bad_attrs'])
def test_unreadable_preprocessed_data_counts_as_missing(tmp_path, raw_data, warp_mat_spy, broken):
    cfg = preprocessed_project_without_num_frames(tmp_path, raw_data, zip_zarr=(broken == 'empty_zip'),
                                                 config_edits=[('physical_units', 'volumes_per_second', 3.5)])
    red = Path(preprocessed_red(cfg))
    if broken == 'empty_zip':
        red.write_bytes(b'')  # BadZipFile
    elif broken == 'empty_folder':
        red.rename(red.with_suffix('.original'))
        red.mkdir()  # PathNotFoundError
    else:
        (red / '.zattrs').write_bytes(b'{')  # Only the frame count needs the attributes

    with pytest.raises(FileNotFoundError):
        cfg.get_num_frames_robust()
    if broken == 'bad_attrs':
        assert cfg.get_num_slices_robust() == NUM_PLANES
    else:
        with pytest.raises(FileNotFoundError):
            cfg.get_num_slices_robust()

    traces = pd.DataFrame({('neuron_1', 'intensity_image'): range(24)})
    traces_cfg = cfg.get_traces_config()
    for channel in ('red', 'green'):
        path = tmp_path / f'{channel}_traces.h5'
        traces.to_hdf(path, key='df')
        traces_cfg.config['traces'][channel] = str(path)
    traces_cfg.update_self_on_disk()
    project_data = ProjectData.load_final_project_data(reload(cfg), require_step4_traces=True)
    assert project_data.red_data is None
    assert project_data.num_frames == len(traces)


def test_robust_num_slices_ignores_rescaled_preprocessed_data(tmp_path, raw_data, warp_mat_spy):
    cfg = preprocessed_project_without_num_frames(tmp_path, raw_data)
    cfg.get_preprocessing_class().rescale_to_target_z = 2 * NUM_PLANES

    assert cfg.get_num_frames_robust() == NUM_VOLUMES
    with pytest.raises(FileNotFoundError):
        cfg.get_num_slices_robust()


def test_robust_getters_prefer_raw_data(tmp_path, raw_data, warp_mat_spy):
    cfg = preprocessed_project_without_num_frames(tmp_path, raw_data)
    raw_data['deleted'] = False
    longer = da.zeros((NUM_VOLUMES + 3, NUM_PLANES + 1, SZ, SZ), dtype='uint16')
    p = cfg.get_preprocessing_class()
    p.open_raw_data_as_4d_dask = lambda *args, **kwargs: longer

    assert cfg.get_num_frames_robust() == NUM_VOLUMES + 3
    assert cfg.get_num_slices_robust() == NUM_PLANES + 1


def test_robust_getters_raise_without_any_data(tmp_path, raw_data, warp_mat_spy):
    cfg = preprocessed_project_without_num_frames(tmp_path, raw_data)
    red = cfg.get_preprocessing_class().get_path_to_preprocessed_data(red_not_green=True)
    Path(red).unlink()

    with pytest.raises(FileNotFoundError):
        cfg.get_num_frames_robust()
    with pytest.raises(FileNotFoundError):
        cfg.get_num_slices_robust()


def test_real_reader_with_deleted_raw_folder(tmp_path, raw_data, warp_mat_spy, monkeypatch):
    """Without the fake reader: the raw ndtiff folder is gone, as in the real case"""
    cfg = preprocessed_project_without_num_frames(tmp_path, raw_data)
    monkeypatch.undo()  # Real reader (and the installed project defaults, which are not needed anymore)
    raw_folder, _ = cfg.get_raw_data_fname(red_not_green=True)
    assert Path(raw_folder).name.endswith('_Ch0')
    shutil.rmtree(Path(raw_folder).parent)

    cfg = reload(cfg)
    assert cfg.get_num_frames_robust() == NUM_VOLUMES
    assert cfg.get_num_slices_robust() == NUM_PLANES
    # The loaded project uses the preprocessed data directly
    assert ProjectData.load_final_project_data(cfg).num_frames == NUM_VOLUMES


@pytest.mark.parametrize('num_slices', [None, NUM_PLANES])
def test_deleted_bigtiff_falls_back_to_preprocessed_data(tmp_path, raw_data, warp_mat_spy, monkeypatch, num_slices):
    """Legacy bigtiff projects: without num_slices, the reader raises TiffFormatError before looking for the file"""
    cfg = preprocessed_project_without_num_frames(tmp_path, raw_data)
    monkeypatch.undo()  # Real reader
    cfg.config['red_bigtiff_fname'] = str(tmp_path / 'deleted_red.btf')
    cfg.config['green_bigtiff_fname'] = str(tmp_path / 'deleted_green.btf')
    cfg.config['deprecated_dataset_params']['num_slices'] = num_slices
    cfg.update_self_on_disk()

    cfg = reload(cfg)
    assert cfg.get_raw_data_fname(red_not_green=True)[1]  # Is a bigtiff
    assert cfg.get_num_frames_robust() == NUM_VOLUMES
    assert cfg.get_num_slices_robust() == NUM_PLANES
