"""
Background subtraction in preprocessing (step 0b): applied to every volume of both channels

Previously perform_preprocessing turned do_background_subtraction off after its first call (a `finally:`), and the
preprocessing step got the settings object that loading the project had cached with subtraction off, so no volume was
subtracted
"""
import dask.array as da
import numpy as np
import pytest
import tifffile

from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
from wbfm.utils.general.preprocessing.utils_preprocessing import PreprocessingSettings, perform_preprocessing, \
    preprocess_all_frames
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.pipeline.project_initialization import build_project_structure_from_config
from wbfm.tests.unit_tests.test_single_channel_creation import make_raw_folder, make_config
from wbfm.tests.unit_tests.test_single_channel_preprocessing import use_local_project_defaults, fake_raw_data, \
    warp_mat_spy, run_preprocessing, NUM_VOLUMES, NUM_PLANES, SZ  # noqa: F401 (fixtures)

BACKGROUND_VALUE = 100  # Camera offset in the synthetic background recording


def _settings_with_background(bg_red=25, bg_green=30):
    s = PreprocessingSettings(do_rigid_alignment=False, align_green_red_cameras=False)
    s.background_red = np.full((SZ, SZ), bg_red, dtype='uint16')
    s.background_green = np.full((SZ, SZ), bg_green, dtype='uint16')
    return s


def test_perform_preprocessing_subtracts_every_call_and_does_not_change_the_settings():
    s = _settings_with_background()
    vol = np.full((NUM_PLANES, SZ, SZ), 300, dtype='uint16')
    for i in range(3):
        assert np.all(perform_preprocessing(vol, s, i, which_channel='red') == 275)
        assert np.all(perform_preprocessing(vol, s, i, which_channel='green') == 270)
    assert s.do_background_subtraction


def test_subtraction_clips_at_zero():
    s = _settings_with_background(bg_red=25)
    vol = np.full((NUM_PLANES, SZ, SZ), 10, dtype='uint16')
    out = perform_preprocessing(vol, s, 0, which_channel='red')
    assert out.dtype == np.uint16
    assert np.all(out == 0)


def test_preprocess_all_frames_subtracts_all_volumes(tmp_path, monkeypatch):
    """The threaded loop over volumes: every volume is subtracted, in both channels"""
    monkeypatch.setattr(PreprocessingSettings, 'calculate_alpha_from_data', lambda self, *args, **kwargs: None)
    s = _settings_with_background()
    s.raw_number_of_planes = NUM_PLANES
    video = da.from_array(np.full((NUM_VOLUMES, NUM_PLANES, SZ, SZ), 300, dtype='uint16'),
                          chunks=(1, NUM_PLANES, SZ, SZ))
    for channel, expected in (('red', 275), ('green', 270)):
        out = preprocess_all_frames(video, s, channel, str(tmp_path / f'{channel}.zarr'))
        assert np.all(np.array(out) == expected), channel
    assert s.do_background_subtraction


def test_wrong_background_shape_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(PreprocessingSettings, 'calculate_alpha_from_data', lambda self, *args, **kwargs: None)
    s = _settings_with_background()
    s.raw_number_of_planes = NUM_PLANES
    video = da.zeros((2, NUM_PLANES, SZ + 1, SZ), dtype='uint16', chunks=(1, NUM_PLANES, SZ + 1, SZ))
    with pytest.raises(ValueError, match='shape'):
        preprocess_all_frames(video, s, 'red', str(tmp_path / 'red.zarr'))


def _create_project_with_background(tmp_path, channels):
    """<day>/raw/<dataset>/<channels> and <day>/raw/background/<background channel folders>"""
    parent = make_raw_folder(tmp_path, channels=channels)
    for c in channels:
        sub = parent.parent / 'background' / f'2026-01-01_background_Ch{c}'
        sub.mkdir(parents=True)
        # 10 volumes of NUM_PLANES planes (the background is the mean image over the first 10 volumes)
        tifffile.imwrite(str(sub / f'2026-01-01_background_Ch{c}bigtiff.btf'),
                         np.full((10 * NUM_PLANES, SZ, SZ), BACKGROUND_VALUE, dtype='uint16'))
    cfg = ModularProjectConfig(str(build_project_structure_from_config(make_config(parent, tmp_path))))
    pre = cfg.get_preprocessing_config()
    pre.config['do_rigid_alignment'] = False
    pre.config['raw_number_of_planes'] = NUM_PLANES
    pre.update_self_on_disk()
    return ModularProjectConfig(cfg.absolute_self_path)


@pytest.mark.parametrize('channels', [(0, 1), (0,)])
@pytest.mark.parametrize('do_background_subtraction', [True, False])
def test_preprocessing_step_subtracts_background_from_every_volume(tmp_path, fake_raw_data, warp_mat_spy, channels,
                                                                   do_background_subtraction):
    videos, _ = fake_raw_data
    cfg = _create_project_with_background(tmp_path, channels)
    if not do_background_subtraction:
        pre = cfg.get_preprocessing_config()
        pre.config['do_background_subtraction'] = False
        pre.update_self_on_disk()
        cfg = ModularProjectConfig(cfg.absolute_self_path)
    cfg = run_preprocessing(cfg, zip_zarr=False)

    p = cfg.get_preprocessing_class(do_background_subtraction=False)
    reset = p.reset_background_per_pixel
    offset = (BACKGROUND_VALUE - reset) if do_background_subtraction else 0
    for red in (True, False) if len(channels) == 2 else (True,):
        dat = np.array(zarr_reader_folder_or_zipstore(p.get_path_to_preprocessed_data(red_not_green=red)))
        # Identity camera alignment (warp_mat_spy) and no mirroring: only the subtraction
        np.testing.assert_array_equal(dat, videos[red].astype(int) - offset)
    if do_background_subtraction:
        assert cfg.get_preprocessing_config().config['background_fname_red'] is not None
