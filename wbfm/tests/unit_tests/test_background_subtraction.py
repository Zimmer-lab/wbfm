"""
Background subtraction in preprocessing (step 0b): applied to every volume of both channels

Previously perform_preprocessing turned do_background_subtraction off after its first call (a `finally:`), and the
preprocessing step got the settings object that loading the project had cached with subtraction off, so no volume was
subtracted
"""
import logging
from pathlib import Path
from types import SimpleNamespace

import dask.array as da
import numpy as np
import pytest
import tifffile

import wbfm.utils.general.preprocessing.utils_preprocessing as utils_preprocessing

from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
from wbfm.utils.general.preprocessing.utils_preprocessing import PreprocessingSettings, perform_preprocessing, \
    preprocess_all_frames, find_background_for_channel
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


@pytest.fixture
def fake_ndtiff_backgrounds(monkeypatch):
    """The NDTiff reader for background folders: (position, time, channel, z, y, x) like MicroscopeDataReader, with
    BACKGROUND_VALUE + 10 * channel index; records the folders read"""
    opened = []

    def fake_reader(fname, as_raw_tiff=False, verbose=0):
        fname = str(fname)
        opened.append(fname)
        assert Path(fname, 'NDTiff.index').exists()
        channel_index = 1 if fname.endswith('_Ch1') else 0
        return SimpleNamespace(dask_array=da.full((1, 3, 1, NUM_PLANES, SZ, SZ), BACKGROUND_VALUE + 10 * channel_index,
                                                  dtype='uint16'))

    monkeypatch.setattr(utils_preprocessing, 'MicroscopeDataReader', fake_reader)
    return opened


def _make_background_folder(day_folder, channels, background_format='btf', with_behavior=False):
    """<day>/background/<background channel folders>: a .btf file inside, or NDTiff recordings (layout of e.g.
    2025-06-18_16-06_background_Ch0/{..._NDTiffStack.tif, NDTiff.index})"""
    background = Path(day_folder) / 'background'
    names = [f'2026-01-01_background_Ch{c}' for c in channels]
    if with_behavior:
        names.append('2026-01-01_background_BH')
    for name in names:
        sub = background / name
        sub.mkdir(parents=True)
        if background_format == 'btf':
            # 10 volumes of NUM_PLANES planes (the background is the mean image over the first 10 volumes)
            tifffile.imwrite(str(sub / f'{name}bigtiff.btf'),
                             np.full((10 * NUM_PLANES, SZ, SZ), BACKGROUND_VALUE, dtype='uint16'))
        else:
            (sub / 'NDTiff.index').write_bytes(b'')
            (sub / f'{name}_NDTiffStack.tif').write_bytes(b'')
    return background


def _create_project_with_background(tmp_path, channels, background_format='btf'):
    """<day>/raw/<dataset>/<channels> and <day>/raw/background/<background channel folders>"""
    parent = make_raw_folder(tmp_path, channels=channels)
    _make_background_folder(parent.parent, channels, background_format, with_behavior=True)
    cfg = ModularProjectConfig(str(build_project_structure_from_config(make_config(parent, tmp_path))))
    pre = cfg.get_preprocessing_config()
    pre.config['do_rigid_alignment'] = False
    pre.config['raw_number_of_planes'] = NUM_PLANES
    pre.update_self_on_disk()
    return ModularProjectConfig(cfg.absolute_self_path)


@pytest.mark.parametrize('background_format', ['btf', 'ndtiff'])
@pytest.mark.parametrize('channels', [(0, 1), (0,)])
@pytest.mark.parametrize('do_background_subtraction', [True, False])
def test_preprocessing_step_subtracts_background_from_every_volume(tmp_path, fake_raw_data, warp_mat_spy,
                                                                   fake_ndtiff_backgrounds, channels,
                                                                   do_background_subtraction, background_format):
    videos, _ = fake_raw_data
    cfg = _create_project_with_background(tmp_path, channels, background_format)
    if not do_background_subtraction:
        pre = cfg.get_preprocessing_config()
        pre.config['do_background_subtraction'] = False
        pre.update_self_on_disk()
        cfg = ModularProjectConfig(cfg.absolute_self_path)
    cfg = run_preprocessing(cfg, zip_zarr=False)

    p = cfg.get_preprocessing_class(do_background_subtraction=False)
    reset = p.reset_background_per_pixel
    for red in (True, False) if len(channels) == 2 else (True,):
        offset = 0
        if do_background_subtraction:
            # The fake NDTiff green background is 10 brighter (Ch1), to check the channels are not swapped
            offset = BACKGROUND_VALUE - reset + (10 if background_format == 'ndtiff' and not red else 0)
        dat = np.array(zarr_reader_folder_or_zipstore(p.get_path_to_preprocessed_data(red_not_green=red)))
        # Identity camera alignment (warp_mat_spy) and no mirroring: only the subtraction
        np.testing.assert_array_equal(dat, videos[red].astype(int) - offset)
    pre_config = cfg.get_preprocessing_config().config
    assert pre_config['background_subtraction_applied'] is do_background_subtraction
    if do_background_subtraction:
        day = cfg.get_folder_with_background()
        expected_red = day / '2026-01-01_background_Ch0'
        if background_format == 'btf':
            expected_red = expected_red / '2026-01-01_background_Ch0bigtiff.btf'
        assert pre_config['background_fname_red'] == str(expected_red)
        if len(channels) == 2:
            assert pre_config['background_fname_green'] == pre_config['background_fname_red'].replace('Ch0', 'Ch1')
        if background_format == 'ndtiff':
            assert sorted(set(fake_ndtiff_backgrounds)) == sorted({str(day / f'2026-01-01_background_Ch{c}')
                                                                   for c in channels})


def test_preprocessing_without_background_warns_and_records_it(tmp_path, fake_raw_data, warp_mat_spy, caplog):
    """On by default: with no background folder, preprocessing continues unsubtracted and says so in the config"""
    videos, _ = fake_raw_data
    parent = make_raw_folder(tmp_path, channels=(0, 1))
    cfg = ModularProjectConfig(str(build_project_structure_from_config(make_config(parent, tmp_path))))
    pre = cfg.get_preprocessing_config()
    assert pre.config['do_background_subtraction'] is True  # The default for new projects
    pre.config['do_rigid_alignment'] = False
    pre.config['raw_number_of_planes'] = NUM_PLANES
    pre.update_self_on_disk()
    cfg = ModularProjectConfig(cfg.absolute_self_path)
    with caplog.at_level(logging.WARNING):
        cfg = run_preprocessing(cfg, zip_zarr=False)
    assert 'NOT be background subtracted' in caplog.text
    pre_config = cfg.get_preprocessing_config().config
    assert pre_config['background_subtraction_applied'] is False
    assert pre_config['do_background_subtraction'] is True  # The request is kept
    p = cfg.get_preprocessing_class(do_background_subtraction=False)
    for red in (True, False):
        dat = np.array(zarr_reader_folder_or_zipstore(p.get_path_to_preprocessed_data(red_not_green=red)))
        np.testing.assert_array_equal(dat, videos[red])


def test_loading_the_settings_does_not_search_for_the_background(tmp_path, fake_ndtiff_backgrounds):
    """A project must load without its raw data: get_preprocessing_class neither searches nor reads backgrounds"""
    cfg = _create_project_with_background(tmp_path, (0, 1), 'ndtiff')
    p = cfg.get_preprocessing_class()
    assert p.do_background_subtraction
    assert p.background_fname_red is None
    assert fake_ndtiff_backgrounds == []
    # Preprocessing finds them
    p.find_background_or_disable()
    assert p.background_fname_red.endswith('_Ch0')
    assert np.all(p.background_red == BACKGROUND_VALUE - p.reset_background_per_pixel)
    assert np.all(p.background_green == BACKGROUND_VALUE + 10 - p.reset_background_per_pixel)


def test_find_background_for_channel_layouts(tmp_path):
    """btf files and NDTiff folders; behavior (BH) folders and other channels are skipped; a .btf file in the channel
    folder is preferred"""
    btf = _make_background_folder(tmp_path / 'btf_day', (0, 1), 'btf', with_behavior=True)
    assert find_background_for_channel(btf, 0) == str(btf / '2026-01-01_background_Ch0' /
                                                     '2026-01-01_background_Ch0bigtiff.btf')
    nd = _make_background_folder(tmp_path / 'nd_day', (0, 1), 'ndtiff', with_behavior=True)
    assert find_background_for_channel(nd, 0) == str(nd / '2026-01-01_background_Ch0')
    assert find_background_for_channel(nd, 1) == str(nd / '2026-01-01_background_Ch1')
    # Older naming, and names with a prefix (e.g. background2025-02-12_..._background_Ch0)
    other = tmp_path / 'other_day' / 'background'
    for name in ('background-channel-0', 'background2025-02-12_14-41_worm1_background_Ch1'):
        (other / name).mkdir(parents=True)
        (other / name / 'NDTiff.index').write_bytes(b'')
    assert find_background_for_channel(other, 0) == str(other / 'background-channel-0')
    assert find_background_for_channel(other, 1).endswith('worm1_background_Ch1')
    # Only behavior, or an empty channel folder: not found
    only_bh = _make_background_folder(tmp_path / 'bh_day', (), 'ndtiff', with_behavior=True)
    with pytest.raises(FileNotFoundError):
        find_background_for_channel(only_bh, 0)
    (only_bh / '2026-01-01_background_Ch0').mkdir()
    with pytest.raises(FileNotFoundError):
        find_background_for_channel(only_bh, 0)


def test_background_brighter_than_the_data_is_not_subtracted(tmp_path, fake_raw_data, warp_mat_spy,
                                                              fake_ndtiff_backgrounds, monkeypatch, caplog):
    """A background recorded under other conditions (brighter than the data's empty pixels, like the barlow test
    data's green background) would push most voxels to 0: preprocessing warns and subtracts nothing"""
    videos, _ = fake_raw_data
    monkeypatch.setattr(utils_preprocessing, 'MicroscopeDataReader', lambda fname, **kwargs: SimpleNamespace(
        dask_array=da.full((1, 3, 1, NUM_PLANES, SZ, SZ), 190 if str(fname).endswith('_Ch1') else 100, dtype='uint16')))
    cfg = _create_project_with_background(tmp_path, (0, 1), 'ndtiff')
    with caplog.at_level(logging.WARNING):
        cfg = run_preprocessing(cfg, zip_zarr=False)
    assert 'green background' in caplog.text and 'brighter than the empty pixels' in caplog.text
    assert cfg.get_preprocessing_config().config['background_subtraction_applied'] is False
    p = cfg.get_preprocessing_class(do_background_subtraction=False)
    for red in (True, False):
        dat = np.array(zarr_reader_folder_or_zipstore(p.get_path_to_preprocessed_data(red_not_green=red)))
        np.testing.assert_array_equal(dat, videos[red])
