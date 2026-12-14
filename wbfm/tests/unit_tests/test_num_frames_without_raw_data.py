"""
The number of volumes (num_frames) and z slices of a project must be known without the raw data, which may be deleted
after the pipeline ran

Preprocessing stores num_frames in the project config (ndtiff projects; the deprecated bigtiff path did it already), and
get_num_frames_robust / get_num_slices_robust fall back to the preprocessed red data for projects made before that.
Uses the tiny synthetic projects of test_single_channel_preprocessing
"""
import shutil
from pathlib import Path

import dask.array as da
import pytest

from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
from wbfm.utils.general.preprocessing.utils_preprocessing import PreprocessingSettings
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


def recorded_num_frames(cfg):
    return cfg.config['deprecated_dataset_params'].get(PreprocessingSettings.RECORDED_NUM_FRAMES_KEY)


def preprocessed_red_length(cfg):
    red = cfg.get_preprocessing_class().get_path_to_preprocessed_data(red_not_green=True)
    return zarr_reader_folder_or_zipstore(red).shape[0]


@pytest.mark.parametrize('channels, zip_zarr', [((0, 1), True), ((0, 1), False), ((0,), True)])
def test_preprocessing_stores_num_frames(tmp_path, raw_data, warp_mat_spy, channels, zip_zarr):
    cfg = create_project(tmp_path, channels=channels)
    assert cfg.num_frames is None

    cfg = run_preprocessing(cfg, zip_zarr)

    # Same place as the bigtiff path: deprecated_dataset_params.num_frames
    assert stored_num_frames(cfg) == (None, NUM_VOLUMES)
    assert recorded_num_frames(cfg) == NUM_VOLUMES
    assert cfg.num_frames == NUM_VOLUMES
    red = cfg.get_preprocessing_class().get_path_to_preprocessed_data(red_not_green=True)
    assert zarr_reader_folder_or_zipstore(red).shape[0] == NUM_VOLUMES

    raw_data['deleted'] = True
    assert reload(cfg).get_num_frames_robust() == NUM_VOLUMES


@pytest.mark.parametrize('section', ['dataset_params', 'deprecated_dataset_params'])
def test_preprocessing_keeps_user_num_frames(tmp_path, raw_data, warp_mat_spy, section):
    cfg = create_project(tmp_path, channels=(0, 1))
    cfg.config[section]['num_frames'] = 5
    cfg.update_self_on_disk()

    cfg = run_preprocessing(reload(cfg), zip_zarr=False)

    assert cfg.config[section]['num_frames'] == 5
    assert cfg.num_frames == 5
    other = 'deprecated_dataset_params' if section == 'dataset_params' else 'dataset_params'
    assert cfg.config[other].get('num_frames') is None
    assert recorded_num_frames(cfg) is None

    # Also when preprocessing runs again
    cfg = run_preprocessing(cfg, zip_zarr=False)
    assert cfg.num_frames == 5
    assert recorded_num_frames(cfg) is None


def set_and_rerun(cfg, section, key, value):
    cfg.config[section][key] = value
    cfg.update_self_on_disk()
    # Zipped, so that the red video is preprocessed again (the unzipped one would be reused)
    return run_preprocessing(reload(cfg), zip_zarr=True)


def test_preprocessing_again_updates_stored_num_frames(tmp_path, raw_data, warp_mat_spy):
    # A stored num_frames is not a user choice: if the video gets shorter, it must too
    cfg = run_preprocessing(create_project(tmp_path, channels=(0, 1)), zip_zarr=True)
    assert cfg.num_frames == NUM_VOLUMES

    cfg = set_and_rerun(cfg, 'deprecated_dataset_params', 'bigtiff_start_volume', 2)

    assert preprocessed_red_length(cfg) == NUM_VOLUMES - 2
    assert stored_num_frames(cfg) == (None, NUM_VOLUMES - 2)
    assert recorded_num_frames(cfg) == NUM_VOLUMES - 2
    raw_data['deleted'] = True
    assert reload(cfg).get_num_frames_robust() == NUM_VOLUMES - 2


@pytest.mark.parametrize('section', ['dataset_params', 'deprecated_dataset_params'])
def test_preprocessing_again_keeps_edited_num_frames(tmp_path, raw_data, warp_mat_spy, section):
    cfg = run_preprocessing(create_project(tmp_path, channels=(0, 1)), zip_zarr=True)
    cfg.config[section]['num_frames'] = 5
    cfg.update_self_on_disk()

    cfg = set_and_rerun(reload(cfg), 'deprecated_dataset_params', 'bigtiff_start_volume', 2)

    assert cfg.num_frames == 5
    assert cfg.config[section]['num_frames'] == 5
    # The old record is dropped, so the edited value can never be taken for a stored one
    assert recorded_num_frames(cfg) is None


def test_preprocessing_again_with_start_volume_removes_stored_num_frames(tmp_path, raw_data, warp_mat_spy):
    # The stored value would count from volume 0, so it is removed instead of kept
    cfg = run_preprocessing(create_project(tmp_path, channels=(0, 1)), zip_zarr=True)
    assert cfg.num_frames == NUM_VOLUMES

    cfg = set_and_rerun(cfg, 'dataset_params', 'start_volume', 2)

    assert stored_num_frames(cfg) == (None, None)
    assert recorded_num_frames(cfg) is None


@pytest.mark.parametrize('section', ['dataset_params', 'deprecated_dataset_params'])
def test_preprocessing_does_not_store_num_frames_with_start_volume(tmp_path, raw_data, warp_mat_spy, section):
    # num_frames counts the volumes after start_volume, so the length of the video is not the right value
    cfg = create_project(tmp_path, channels=(0, 1))
    cfg.config[section]['start_volume'] = 2
    cfg.update_self_on_disk()

    cfg = run_preprocessing(reload(cfg), zip_zarr=False)

    assert stored_num_frames(cfg) == (None, None)


def preprocessed_project_without_num_frames(tmp_path, raw_data, zip_zarr=True):
    """Like a project preprocessed before num_frames was stored, whose raw data was then deleted"""
    cfg = run_preprocessing(create_project(tmp_path, channels=(0, 1)), zip_zarr)
    cfg.config['deprecated_dataset_params']['num_frames'] = None
    cfg.config['deprecated_dataset_params']['num_slices'] = None
    cfg.update_self_on_disk()
    raw_data['deleted'] = True
    return reload(cfg)


@pytest.mark.parametrize('zip_zarr', [True, False])
def test_robust_getters_fall_back_to_preprocessed_data(tmp_path, raw_data, warp_mat_spy, zip_zarr):
    cfg = preprocessed_project_without_num_frames(tmp_path, raw_data, zip_zarr)
    assert cfg.num_frames is None and cfg.num_slices is None

    assert cfg.get_num_frames_robust() == NUM_VOLUMES
    assert cfg.get_num_slices_robust() == NUM_PLANES
    # Only reads; nothing is written to the config
    assert stored_num_frames(reload(cfg)) == (None, None)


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
