"""
Background subtraction in preprocessing (step 0b): applied to every volume of both channels

Previously perform_preprocessing turned do_background_subtraction off after its first call (a `finally:`), and the
preprocessing step got the settings object that loading the project had cached with subtraction off, so no volume was
subtracted
"""
import logging
from pathlib import Path

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import tifffile
from ndstorage import NDTiffDataset
from ruamel.yaml import YAML

import wbfm.utils.general.preprocessing.utils_preprocessing as utils_preprocessing
import zarr

from wbfm.utils.external.custom_errors import BackgroundSubtractionError

from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
from wbfm.utils.general.preprocessing.utils_preprocessing import PreprocessingSettings, perform_preprocessing, \
    preprocess_all_frames, find_background_for_channel, read_background, preprocess_all_frames_using_config
from wbfm.utils.general.utils_filenames import get_single_channel_background_fname
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.projects.utils_project_status import check_preprocessed_data
from wbfm.pipeline.project_initialization import build_project_structure_from_config, write_data_subset_using_config
from wbfm.tests.unit_tests.test_single_channel_creation import make_raw_folder, make_config, create_from_parent, \
    direct_btf_config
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


def test_perform_preprocessing_warns_and_skips_missing_background():
    s = PreprocessingSettings()
    vol = np.full((NUM_PLANES, SZ, SZ), 100, dtype='uint16')
    with pytest.warns(RuntimeWarning, match='no red background'):
        np.testing.assert_array_equal(perform_preprocessing(vol, s), vol)
    assert s.do_background_subtraction
    s.background_red = np.zeros((1, SZ), dtype='uint16')
    with pytest.raises(BackgroundSubtractionError, match='shape'):
        perform_preprocessing(vol, s)
    s.do_background_subtraction = False
    np.testing.assert_array_equal(perform_preprocessing(vol, s), vol)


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
    # An existing output (e.g. from an earlier run) must not be overwritten before the background is validated
    out_fname = str(tmp_path / 'red.zarr')
    zarr.save_array(out_fname, np.full((2, NUM_PLANES, SZ, SZ), 7, dtype='uint16'))
    with pytest.raises(BackgroundSubtractionError, match='shape'):
        preprocess_all_frames(video, s, 'red', out_fname)
    assert np.all(np.array(zarr.open(out_fname)) == 7)


def test_missing_background_warns_once_for_standalone_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(PreprocessingSettings, 'calculate_alpha_from_data', lambda self, *args, **kwargs: None)
    s = PreprocessingSettings(do_rigid_alignment=False, align_green_red_cameras=False)
    video = da.ones((2, NUM_PLANES, SZ, SZ), dtype='uint16', chunks=(1, NUM_PLANES, SZ, SZ))
    with pytest.warns(RuntimeWarning, match='do_background_subtraction: false') as caught:
        out = preprocess_all_frames(video, s, 'red', str(tmp_path / 'red.zarr'))
    assert len(caught) == 1
    np.testing.assert_array_equal(out[:], video.compute())
    assert s.do_background_subtraction
    s.background_fname_red = str(tmp_path / 'missing.btf')
    with pytest.raises(BackgroundSubtractionError, match='missing.btf'):
        preprocess_all_frames(video, s, 'red', str(tmp_path / 'red.zarr'))


@pytest.fixture
def fake_ndtiff_backgrounds(monkeypatch):
    """Stand in for the indexed reads, recording which folders are opened."""
    opened = []

    def fake_reader(fname, num_frames):
        fname = str(fname)
        opened.append(fname)
        assert Path(fname, 'NDTiff.index').exists()
        channel_index = 1 if fname.endswith('_Ch1') else 0
        return [np.full((NUM_PLANES, SZ, SZ), BACKGROUND_VALUE + 10 * channel_index, dtype='uint16')]

    monkeypatch.setattr(utils_preprocessing, '_read_ndtiff_background_volumes', fake_reader)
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
            assert sorted(fake_ndtiff_backgrounds) == [str(day / f'2026-01-01_background_Ch{c}') for c in channels]


def _config_without_background(tmp_path, channels=(0, 1)):
    parent = make_raw_folder(tmp_path, channels=channels)
    cfg = ModularProjectConfig(str(build_project_structure_from_config(make_config(parent, tmp_path))))
    pre = cfg.get_preprocessing_config()
    assert pre.config['do_background_subtraction'] is True  # The default for new projects
    pre.config['do_rigid_alignment'] = False
    pre.config['raw_number_of_planes'] = NUM_PLANES
    pre.update_self_on_disk()
    return ModularProjectConfig(cfg.absolute_self_path)


@pytest.mark.parametrize('channels, available', [((0, 1), ()), ((0, 1), (0,)), ((0, 1), (1,)), ((1,), ())])
def test_missing_background_warns_and_leaves_all_channels_unsubtracted(tmp_path, fake_raw_data, warp_mat_spy,
                                                                      caplog, channels, available):
    cfg = _config_without_background(tmp_path, channels)
    day = cfg.get_folder_for_entire_day()
    if available:
        _make_background_folder(day, available)
    with pytest.warns(RuntimeWarning, match='will NOT be background subtracted') as caught:
        cfg = run_preprocessing(cfg, zip_zarr=False)
    messages = [r.message for r in caplog.records if r.levelno == logging.WARNING
                and 'will NOT be background subtracted' in r.message]
    assert len(messages) == 1
    assert messages[0] in [str(w.message) for w in caught]
    for detail in (str(day / 'background'), 'Record a background', 'background_fname_red', 'background_fname_green',
                   'do_background_subtraction: false'):
        assert detail in messages[0]
    if available:
        assert f'Ch{1 - available[0]}' in messages[0]

    saved = cfg.get_preprocessing_config().config
    assert saved['do_background_subtraction'] is True
    assert saved['background_subtraction_applied'] is False
    assert saved['background_fname_red'] is saved['background_fname_green'] is None
    assert saved['background_offsets'] is None
    fingerprint = saved['red_background_fingerprint']
    assert fingerprint['applied'] is False
    assert fingerprint['filename'] is fingerprint['retained_offset'] is fingerprint['image_sha256'] is None
    project = ProjectData.load_final_project_data(cfg)
    np.testing.assert_array_equal(project.red_data[:], fake_raw_data[0][True])
    np.testing.assert_array_equal(project.green_data[:], fake_raw_data[0][cfg.is_single_channel])
    assert project.background_per_pixel == saved['reset_background_per_pixel']


@pytest.mark.parametrize('problem', ['missing.btf', 'ambiguous', 'brighter'])
def test_absent_red_background_does_not_hide_green_error(tmp_path, fake_raw_data, problem):
    cfg = _config_without_background(tmp_path)
    if problem == 'missing.btf':
        pre = cfg.get_preprocessing_config()
        pre.config['background_fname_green'] = str(tmp_path / problem)
        pre.update_self_on_disk()
        match = problem
    else:
        folder = _make_background_folder(cfg.get_folder_for_entire_day(), (1,))
        if problem == 'ambiguous':
            (folder / 'another_background_Ch1').mkdir()
            (folder / 'another_background_Ch1' / 'NDTiff.index').touch()
            match = '2 Ch1 backgrounds'
        else:
            tifffile.imwrite(find_background_for_channel(folder, 1),
                             np.full((10 * NUM_PLANES, SZ, SZ), 190, dtype='uint16'))
            match = 'brighter'
    with pytest.raises(BackgroundSubtractionError, match=match):
        run_preprocessing(cfg, zip_zarr=False)
    assert cfg.get_preprocessing_config().config['background_subtraction_applied'] is None


@pytest.mark.parametrize('recording', ['stack_without_index', 'partial_volume'])
def test_incomplete_recording_is_not_a_missing_background(tmp_path, fake_raw_data, recording):
    cfg = _config_without_background(tmp_path, (0,))
    folder = cfg.get_folder_for_entire_day() / 'background' / 'background_Ch0'
    folder.mkdir(parents=True)
    if recording == 'stack_without_index':
        (folder / 'background_NDTiffStack.tif').touch()
    else:
        tifffile.imwrite(str(folder / 'background.btf'), np.full((NUM_PLANES + 1, SZ, SZ), 100, dtype='uint16'))
    with pytest.raises(BackgroundSubtractionError, match='incomplete.*background_Ch0'):
        run_preprocessing(cfg, zip_zarr=False)


def test_direct_preprocessing_restores_setting_after_project_load(tmp_path, fake_raw_data):
    cfg = ProjectData.load_final_project_data(_config_without_background(tmp_path)).project_config
    assert not cfg.get_preprocessing_class().do_background_subtraction
    out = tmp_path / 'red.zarr'
    with pytest.warns(RuntimeWarning, match='background folder'):
        preprocess_all_frames_using_config(cfg, which_channel='red', out_fname=str(out))
    np.testing.assert_array_equal(zarr.open(str(out), mode='r')[:], fake_raw_data[0][True])


@pytest.mark.parametrize('enabled', [True, False])
def test_subset_uses_current_config_despite_cached_settings(tmp_path, fake_raw_data, enabled):
    if enabled:
        cfg = ProjectData.load_final_project_data(_create_project_with_background(tmp_path, (0,))).project_config
        assert not cfg.get_preprocessing_class().do_background_subtraction
    else:
        cfg = _config_without_background(tmp_path, (0,))
        assert cfg.get_preprocessing_class().do_background_subtraction
        pre = cfg.get_preprocessing_config()
        pre.config['do_background_subtraction'] = False
        pre.update_self_on_disk()
    out = tmp_path / 'subset.zarr'
    write_data_subset_using_config(cfg, out_fname=str(out), which_channel='red')
    np.testing.assert_array_equal(zarr.open(str(out), mode='r')[:], fake_raw_data[0][True] - (25 if enabled else 0))


@pytest.mark.parametrize('legacy', [False, True])
def test_direct_preprocessing_resolves_explicit_background_in_project(tmp_path, fake_raw_data, monkeypatch, legacy):
    cfg = _config_without_background(tmp_path, (0,))
    relative = 'dat/custom.btf'
    pre = cfg.get_preprocessing_config()
    pre.config['background_fname_red'] = relative
    pre.update_self_on_disk()
    if legacy:
        Path(pre.absolute_self_path).rename(Path(cfg.project_dir) / 'preprocessing_config.yaml')
    # A same-named recording in the working directory must never be selected.
    (tmp_path / 'dat').mkdir()
    for folder, value in [(Path(cfg.project_dir), 100), (tmp_path, 90)]:
        tifffile.imwrite(str(folder / relative), np.full((10 * NUM_PLANES, SZ, SZ), value, dtype='uint16'))
    monkeypatch.chdir(tmp_path)
    out = preprocess_all_frames_using_config(cfg, which_channel='red', out_fname=str(tmp_path / 'red.zarr'))
    np.testing.assert_array_equal(out[:], fake_raw_data[0][True] - 25)
    assert cfg.get_preprocessing_config().config['background_fname_red'] == relative


def test_background_check_uses_only_retained_planes(tmp_path, fake_raw_data):
    cfg = _create_project_with_background(tmp_path, (0,))
    pre = cfg.get_preprocessing_config()
    pre.config.update(starting_plane=1, rescale_to_target_z=NUM_PLANES - 1)
    pre.update_self_on_disk()
    raw = fake_raw_data[0][True]
    raw[:, 0] = 0
    cfg = run_preprocessing(cfg, zip_zarr=False)
    assert ProjectData.load_final_project_data(cfg).red_data.shape[1] == NUM_PLANES - 1
    raw[:, 0] = 100
    raw[:, 1:] = 0
    with pytest.raises(BackgroundSubtractionError, match='sampled red raw volumes .* are empty'):
        run_preprocessing(cfg, zip_zarr=False)


def test_null_does_not_disable_background_subtraction(tmp_path, fake_raw_data):
    cfg = _config_without_background(tmp_path)
    pre = cfg.get_preprocessing_config()
    pre.config['do_background_subtraction'] = None
    pre.update_self_on_disk()
    with pytest.raises(BackgroundSubtractionError, match='must be true or false'):
        run_preprocessing(cfg, zip_zarr=False)


def test_raw_read_failure_during_background_check_raises(tmp_path, monkeypatch):
    cfg = _create_project_with_background(tmp_path, (0, 1))

    def unreadable(self, red_not_green):
        raise OSError('unreadable raw video')

    monkeypatch.setattr(PreprocessingSettings, 'open_raw_data_as_4d_dask', unreadable)
    with pytest.raises(BackgroundSubtractionError, match='unreadable raw video'):
        cfg.get_preprocessing_class().prepare_background_subtraction()
    assert cfg.get_preprocessing_config().config['background_fname_red'] is None


@pytest.mark.parametrize('method', ['prepare_background_subtraction', 'find_background_files_from_raw_data_path'])
def test_stale_discovery_preserves_published_preprocessing(tmp_path, fake_raw_data, warp_mat_spy, method):
    cfg = _create_project_with_background(tmp_path, (0, 1))
    cached = cfg.get_preprocessing_class()
    published = run_preprocessing(ModularProjectConfig(cfg.absolute_self_path), zip_zarr=False)
    pre = published.get_preprocessing_config()
    expected = dict(pre.config)
    pre.config['background_fname_red'] = None
    pre.update_self_on_disk()

    with utils_preprocessing.preprocessing_writer(published):
        with pytest.raises(RuntimeError, match='preprocessing.*in progress'):
            getattr(cached, method)()
    getattr(cached, method)()
    assert cfg.get_preprocessing_config().config == expected
    assert cached.cfg_preprocessing.config == expected


def test_subset_with_cached_settings_respects_new_background_selection(tmp_path, fake_raw_data):
    cfg = _create_project_with_background(tmp_path, (0, 1))
    cached = cfg.get_preprocessing_class()
    selected = tmp_path / 'selected.btf'
    tifffile.imwrite(str(selected), np.full((10 * NUM_PLANES, SZ, SZ), 90, dtype='uint16'))
    pre = cfg.get_preprocessing_config()
    pre.config['background_fname_red'] = str(selected)
    pre.update_self_on_disk()

    out = str(tmp_path / 'subset.zarr')
    write_data_subset_using_config(cfg, out_fname=out, which_channel='red', preprocessing_settings=cached)
    assert cfg.get_preprocessing_config().config['background_fname_red'] == str(selected)
    np.testing.assert_array_equal(zarr.open(out, mode='r')[:], fake_raw_data[0][True] - 15)


def test_subset_rejects_conflicting_background_overrides(tmp_path):
    cfg = _create_project_with_background(tmp_path, (0, 1))
    cached = cfg.get_preprocessing_class()
    cached.background_fname_green = str(tmp_path / 'override.btf')
    pre = cfg.get_preprocessing_config()
    pre.config.update(background_fname_red=str(tmp_path / 'new_red.btf'),
                      background_fname_green=str(tmp_path / 'selected.btf'))
    pre.update_self_on_disk()
    with pytest.raises(BackgroundSubtractionError, match='background_fname_green changed'):
        write_data_subset_using_config(cfg, out_fname=str(tmp_path / 'subset.zarr'), which_channel='red',
                                       preprocessing_settings=cached)
    assert cached.background_fname_red is None
    assert cfg.get_preprocessing_config().config == pre.config


def test_stale_discovery_rejects_conflicting_background_selection(tmp_path):
    cfg = _create_project_with_background(tmp_path, (0, 1))
    cached = cfg.get_preprocessing_class()
    pre = cfg.get_preprocessing_config()
    pre.config['background_fname_green'] = str(tmp_path / 'selected.btf')
    pre.update_self_on_disk()
    with pytest.raises(BackgroundSubtractionError, match='background_fname_green changed'):
        cached.find_background_files_from_raw_data_path()
    assert cfg.get_preprocessing_config().config == pre.config


@pytest.mark.parametrize('channel, index', [('red', 0), ('green', 1)])
def test_discovery_preserves_explicit_channel(tmp_path, fake_raw_data, channel, index):
    cfg = _create_project_with_background(tmp_path, (0, 1))
    folder = cfg.get_folder_with_background()
    # This channel would be ambiguous if searched again.
    selected = folder / f'other_background_Ch{index}' / 'background.btf'
    selected.parent.mkdir()
    tifffile.imwrite(str(selected), np.full((10 * NUM_PLANES, SZ, SZ), 90, dtype='uint16'))
    pre = cfg.get_preprocessing_config()
    pre.config[f'background_fname_{channel}'] = str(selected)
    pre.update_self_on_disk()
    p = ModularProjectConfig(cfg.absolute_self_path).get_preprocessing_class()
    p.prepare_background_subtraction()
    assert np.all(p.get_background(channel) == 90 - p.reset_background_per_pixel)
    saved = cfg.get_preprocessing_config().config
    assert saved[f'background_fname_{channel}'] == str(selected)
    other = 'green' if index == 0 else 'red'
    assert saved[f'background_fname_{other}'] == find_background_for_channel(folder, 1 - index)


def test_single_channel_ignores_stale_green_background(tmp_path, fake_raw_data, fake_ndtiff_backgrounds):
    cfg = _create_project_with_background(tmp_path, (1,), 'ndtiff')
    red = find_background_for_channel(cfg.get_folder_with_background(), 1)
    pre = cfg.get_preprocessing_config()
    pre.config.update(background_fname_red=red, background_fname_green=str(tmp_path / 'stale.btf'))
    pre.update_self_on_disk()
    p = ModularProjectConfig(cfg.absolute_self_path).get_preprocessing_class()
    p.prepare_background_subtraction()
    assert p.background_green is p.background_red
    assert p.background_fname_green == red
    assert fake_ndtiff_backgrounds == [red]


def test_single_channel_rejects_both_background_formats_in_one_folder(tmp_path, fake_raw_data):
    cfg = _create_project_with_background(tmp_path, (1,))
    folder = cfg.get_folder_with_background() / '2026-01-01_background_Ch1'
    (folder / 'NDTiff.index').touch()
    with pytest.raises(BackgroundSubtractionError, match=r'NDTiff.*Ch1.*\.btf'):
        run_preprocessing(cfg, zip_zarr=False)
    assert cfg.get_preprocessing_config().config['background_fname_red'] is None
    assert not list((Path(cfg.project_dir) / 'dat').glob('*.zarr*'))


def test_single_channel_choice_saves_selected_background_calibration(tmp_path, fake_raw_data):
    parent = make_raw_folder(tmp_path, channels=(0, 2))
    folder = _make_background_folder(parent.parent, (0, 2, 20))
    cfg = create_from_parent(parent, tmp_path, single_channel_folder='Ch2')
    pre = cfg.get_preprocessing_config()
    pre.config.update(do_rigid_alignment=False, raw_number_of_planes=NUM_PLANES)
    pre.update_self_on_disk()

    selected = folder / '2026-01-01_background_Ch2' / '2026-01-01_background_Ch2bigtiff.btf'
    background = np.full((10 * NUM_PLANES, SZ, SZ), BACKGROUND_VALUE, dtype='uint16')
    background[:, 0, 0] = 55  # Only Ch2 limits the retained offset below the default of 75.
    tifffile.imwrite(str(selected), background)
    cfg = run_preprocessing(cfg, zip_zarr=False)

    saved = cfg.get_preprocessing_config().config
    assert saved['background_fname_red'] == saved['background_fname_green'] == str(selected)
    assert saved['background_offsets'] == {'red': 55, 'green': 55}
    fingerprint = saved['red_background_fingerprint']
    assert fingerprint['filename'] == str(selected)
    assert fingerprint['retained_offset'] == 55
    video = ProjectData.load_final_project_data(cfg).red_data
    np.testing.assert_array_equal(video[:], fake_raw_data[0][True] - (background[0] - 55))


@pytest.mark.parametrize('explicit', [True, False])
def test_single_channel_rerun_preserves_green_selection(tmp_path, fake_raw_data, warp_mat_spy,
                                                       fake_ndtiff_backgrounds, explicit):
    cfg = _create_project_with_background(tmp_path, (0, 1), 'ndtiff')
    green = find_background_for_channel(cfg.get_folder_with_background(), 1)
    if explicit:
        pre = cfg.get_preprocessing_config()
        pre.config['background_fname_green'] = green
        pre.update_self_on_disk()
        # Rediscovery would now be ambiguous.
        other = Path(green).with_name('other_background_Ch1')
        other.mkdir()
        (other / 'NDTiff.index').touch()
        (other / 'other_NDTiffStack.tif').touch()
    cfg.config['dataset_params']['single_channel'] = True
    cfg.update_self_on_disk()
    cfg = run_preprocessing(cfg, zip_zarr=False)
    assert cfg.get_preprocessing_config().config['background_fname_green'] == (green if explicit else None)
    cfg.config['dataset_params']['single_channel'] = False
    cfg.update_self_on_disk()
    cfg = run_preprocessing(cfg, zip_zarr=False)
    assert cfg.get_preprocessing_config().config['background_fname_green'] == green
    np.testing.assert_array_equal(ProjectData.load_final_project_data(cfg).green_data[:], fake_raw_data[0][False] - 35)


def test_explicit_missing_recording_is_not_replaced_by_discovery(tmp_path, fake_raw_data):
    cfg = _create_project_with_background(tmp_path, (0, 1))
    pre = cfg.get_preprocessing_config()
    pre.config['background_fname_red'] = str(tmp_path / 'missing.btf')
    pre.update_self_on_disk()
    with pytest.raises(BackgroundSubtractionError, match='missing.btf'):
        run_preprocessing(cfg, zip_zarr=False)


def test_preprocessing_with_subtraction_off_records_it(tmp_path, fake_raw_data, warp_mat_spy, caplog):
    """Explicitly disabling subtraction silences the missing-background warning."""
    videos, _ = fake_raw_data
    cfg = _config_without_background(tmp_path)
    pre = cfg.get_preprocessing_config()
    pre.config['do_background_subtraction'] = False
    pre.update_self_on_disk()
    cfg = run_preprocessing(ModularProjectConfig(cfg.absolute_self_path), zip_zarr=False)
    assert 'will NOT be background subtracted' not in caplog.text
    assert cfg.get_preprocessing_config().config['background_subtraction_applied'] is False
    p = cfg.get_preprocessing_class(do_background_subtraction=False)
    for red in (True, False):
        dat = np.array(zarr_reader_folder_or_zipstore(p.get_path_to_preprocessed_data(red_not_green=red)))
        np.testing.assert_array_equal(dat, videos[red])


def test_loading_the_settings_does_not_search_for_the_background(tmp_path, fake_raw_data, fake_ndtiff_backgrounds):
    """A project must load without its raw data: get_preprocessing_class neither searches nor reads backgrounds"""
    cfg = _create_project_with_background(tmp_path, (0, 1), 'ndtiff')
    p = cfg.get_preprocessing_class()
    assert p.do_background_subtraction
    assert p.background_fname_red is None
    assert fake_ndtiff_backgrounds == []
    # Preprocessing finds them
    p.prepare_background_subtraction()
    assert p.background_fname_red.endswith('_Ch0')
    assert np.all(p.background_red == BACKGROUND_VALUE - p.reset_background_per_pixel)
    assert np.all(p.background_green == BACKGROUND_VALUE + 10 - p.reset_background_per_pixel)


def test_direct_bigtiffs_use_their_own_camera_backgrounds(tmp_path, fake_raw_data, fake_ndtiff_backgrounds):
    config, parent, btf = direct_btf_config(tmp_path, None)
    config.update(red_bigtiff_fname=btf[1], green_bigtiff_fname=btf[0])
    _make_background_folder(parent.parent, (0, 1), 'ndtiff')
    cfg = ModularProjectConfig(str(build_project_structure_from_config(config)))
    settings = cfg.get_preprocessing_class()
    settings.prepare_background_subtraction()
    assert settings.background_fname_red.endswith('_Ch1')
    assert settings.background_fname_green.endswith('_Ch0')
    np.testing.assert_array_equal(settings.background_red, 35)
    np.testing.assert_array_equal(settings.background_green, 25)


def test_direct_bigtiff_with_conflicting_camera_indices_raises(tmp_path):
    config, _, btf = direct_btf_config(tmp_path, None)
    red = Path(btf[0])
    config['red_bigtiff_fname'] = str(red.rename(red.with_name('other_Ch2bigtiff.btf')))
    cfg = ModularProjectConfig(str(build_project_structure_from_config(config)))
    with pytest.raises(BackgroundSubtractionError, match='other_Ch2bigtiff'):
        cfg.get_preprocessing_class().prepare_background_subtraction()


@pytest.mark.parametrize('prefix', ['background_Ch', 'background-channel-'])
def test_two_channel_background_requires_complete_index(tmp_path, prefix):
    wrong = tmp_path / f'{prefix}10'
    wrong.mkdir()
    (wrong / 'NDTiff.index').touch()
    with pytest.warns(RuntimeWarning, match='no Ch1 background folder'):
        assert find_background_for_channel(tmp_path, 1) is None

    correct = tmp_path / f'{prefix}1'
    correct.mkdir()
    (correct / 'NDTiff.index').touch()
    assert find_background_for_channel(tmp_path, 1) == str(correct)


@pytest.mark.parametrize('lookup', [get_single_channel_background_fname, find_background_for_channel])
def test_background_lookup_excludes_behavior_recordings(tmp_path, lookup):
    for suffix in ('BH', 'behavior', 'behaviour'):
        folder = tmp_path / f'background_Ch1-{suffix}'
        folder.mkdir()
        (folder / 'NDTiff.index').touch()
    with pytest.warns(RuntimeWarning, match='no Ch1 background folder'):
        assert lookup(tmp_path, 1) is None
    valid = tmp_path / 'background_Ch1'
    valid.mkdir()
    (valid / 'NDTiff.index').touch()
    assert lookup(tmp_path, 1) == str(valid)


def test_find_background_for_channel_layouts(tmp_path):
    """Find a BigTIFF or NDTiff recording, skipping behavior (BH) folders and other channels."""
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
    with pytest.warns(RuntimeWarning, match='no Ch0 background folder'):
        assert find_background_for_channel(only_bh, 0) is None
    (only_bh / '2026-01-01_background_Ch0').mkdir()
    with pytest.warns(RuntimeWarning, match='no Ch0 background file'):
        assert find_background_for_channel(only_bh, 0) is None
    # Ambiguous: two Ch0 backgrounds, or two .btf files in one folder
    (nd / '2026-01-02_background_Ch0').mkdir()
    (nd / '2026-01-02_background_Ch0' / 'NDTiff.index').write_bytes(b'')
    with pytest.raises(BackgroundSubtractionError, match='2 Ch0 backgrounds'):
        find_background_for_channel(nd, 0)
    tifffile.imwrite(str(btf / '2026-01-01_background_Ch1' / 'other_background.btf'), np.zeros((2, 4, 4), 'uint16'))
    with pytest.raises(BackgroundSubtractionError, match='several background .btf files'):
        find_background_for_channel(btf, 1)


def _bright_green_backgrounds(monkeypatch):
    def read_volumes(fname, num_frames):
        return [np.full((NUM_PLANES, SZ, SZ), 190 if str(fname).endswith('_Ch1') else 100, dtype='uint16')]

    monkeypatch.setattr(utils_preprocessing, '_read_ndtiff_background_volumes', read_volumes)


def test_background_brighter_than_the_data_raises(tmp_path, fake_raw_data, warp_mat_spy, fake_ndtiff_backgrounds,
                                                  monkeypatch):
    """A background recorded under other conditions (brighter than the data's empty pixels, like the barlow test
    data's green background) would push most voxels to 0: preprocessing stops before writing anything"""
    _bright_green_backgrounds(monkeypatch)
    cfg = _create_project_with_background(tmp_path, (0, 1), 'ndtiff')
    config_path = Path(cfg.get_preprocessing_config_filename())
    before = config_path.read_bytes()
    with pytest.raises(BackgroundSubtractionError, match='green background .* is brighter than the empty pixels'):
        run_preprocessing(cfg, zip_zarr=False)
    assert config_path.read_bytes() == before
    pre_config = cfg.get_preprocessing_config().config
    assert pre_config['preprocessed_red_fname'] is None
    assert pre_config['background_subtraction_applied'] is None


@pytest.mark.parametrize('channels,channel', [((0,), 'red'), ((0, 1), 'green'), (None, 'red')])
def test_preprocess_all_frames_validates_supplied_video_before_overwrite(tmp_path, fake_raw_data, channels, channel):
    if channels is None:
        folder = _make_background_folder(tmp_path, (0,))
        settings = PreprocessingSettings(background_fname_red=find_background_for_channel(folder, 0),
                                         raw_number_of_planes=NUM_PLANES)
    else:
        settings = _create_project_with_background(tmp_path, channels).get_preprocessing_class()
    videos, opened = fake_raw_data
    video = da.full(videos[True].shape, 5, dtype='uint16')
    out = str(tmp_path / f'{channel}.zarr')
    zarr.save_array(out, np.full(video.shape, 7, dtype='uint16'))
    with pytest.raises(BackgroundSubtractionError, match=f'{channel} background .* is brighter'):
        preprocess_all_frames(video, settings, channel, out)
    assert (channel == 'red') not in opened  # No read of that channel's original recording.
    np.testing.assert_array_equal(zarr.open(out, mode='r')[:], 7)


def test_direct_preprocessing_validates_saved_backgrounds(tmp_path, fake_raw_data, fake_ndtiff_backgrounds,
                                                          monkeypatch):
    """Backgrounds already named in the config are validated again by a direct
    call of preprocess_all_frames_using_config, not just loaded"""
    monkeypatch.setattr(PreprocessingSettings, 'calculate_alpha_from_data', lambda self, *args, **kwargs: None)
    _bright_green_backgrounds(monkeypatch)
    cfg = _create_project_with_background(tmp_path, (0, 1), 'ndtiff')
    cfg.get_preprocessing_class().find_background_files_from_raw_data_path()
    with pytest.raises(BackgroundSubtractionError):
        cfg.get_preprocessing_class().prepare_background_subtraction()
    assert cfg.get_preprocessing_config().config['background_fname_green'].endswith('_Ch1')
    cfg = ModularProjectConfig(cfg.absolute_self_path)
    out_fname = str(tmp_path / 'green.zarr')
    with pytest.raises(BackgroundSubtractionError, match='brighter'):
        preprocess_all_frames_using_config(cfg, which_channel='green', out_fname=out_fname)
    assert not Path(out_fname).exists()


@pytest.mark.parametrize('invalid', [-2, np.inf, -np.inf, np.nan, True, 'invalid', None])
def test_invalid_retained_offset_leaves_published_video_intact(tmp_path, fake_raw_data, warp_mat_spy, invalid):
    cfg = run_preprocessing(_create_project_with_background(tmp_path, (0,)), zip_zarr=False)
    before = _red_chunk_mtime(cfg)
    pre = cfg.get_preprocessing_config()
    pre.config['reset_background_per_pixel'] = invalid
    pre.update_self_on_disk()
    with pytest.raises(BackgroundSubtractionError, match='reset_background_per_pixel.*finite.*nonnegative'):
        run_preprocessing(cfg, zip_zarr=False)
    assert check_preprocessed_data(cfg)
    assert _red_chunk_mtime(cfg) == before
    assert cfg.get_preprocessing_config().config['background_offsets'] == {'red': 75, 'green': 75}


def test_reset_background_false_keeps_no_offset(tmp_path, fake_raw_data, warp_mat_spy, fake_ndtiff_backgrounds):
    """reset_background: false subtracts the whole background (the empty pixels go to ~0); a matching background must
    pass the brightness check"""
    videos, _ = fake_raw_data
    cfg = _create_project_with_background(tmp_path, (0,), 'ndtiff')
    pre = cfg.get_preprocessing_config()
    pre.config['reset_background'] = False
    pre.update_self_on_disk()
    cfg = run_preprocessing(ModularProjectConfig(cfg.absolute_self_path), zip_zarr=False)
    assert cfg.get_preprocessing_config().config['background_subtraction_applied'] is True
    p = cfg.get_preprocessing_class(do_background_subtraction=False)
    dat = np.array(zarr_reader_folder_or_zipstore(p.get_path_to_preprocessed_data(red_not_green=True)))
    np.testing.assert_array_equal(dat, np.maximum(videos[True].astype(int) - BACKGROUND_VALUE, 0))
    assert cfg.get_preprocessing_config().config['background_offsets'] == {'red': 0, 'green': 0}
    assert ProjectData.load_final_project_data(cfg).background_per_pixel == 0


def test_traces_use_each_channels_retained_offset(tmp_path, fake_raw_data, warp_mat_spy):
    cfg = _create_project_with_background(tmp_path, (0, 1))
    # A fractional minimum of 50.5 limits the red offset to 50 whole counts. Green keeps 75.
    red = find_background_for_channel(cfg.get_folder_with_background(), 0)
    background = np.full((10 * NUM_PLANES, SZ, SZ), BACKGROUND_VALUE, dtype='uint16')
    background[:, 0, 0] = 50
    background[::2, 0, 0] = 51
    tifffile.imwrite(red, background)
    for video in fake_raw_data[0].values():
        video[0, 0, 1, :2] = BACKGROUND_VALUE
        video[1, 0, 1, :2] = BACKGROUND_VALUE + 25
    cfg = run_preprocessing(cfg, zip_zarr=False)
    project = ProjectData.load_final_project_data(cfg)
    for channel, video in [('red', project.red_data), ('green', project.green_data)]:
        sums = video[:2, 0, 1, :2].sum(axis=1).astype(float)
        frame = pd.DataFrame({('neuron_001', 'intensity_image'): sums, ('neuron_001', 'area'): [2., 2.]})
        setattr(project, f'{channel}_traces', frame)
    for mode in ('red', 'green'):
        _, y = project.calculate_traces(mode, 'integration', 'neuron_001', bleach_correct=False)
        np.testing.assert_allclose(y, [0, 50])
    _, ratio = project.calculate_traces('ratio', 'integration', 'neuron_001', bleach_correct=False)
    np.testing.assert_allclose(np.asarray(ratio)[1], 1)
    assert cfg.get_preprocessing_config().config['background_offsets'] == {'red': 50, 'green': 75}

    # Already corrected step-4 traces still take precedence over either retained offset.
    traces = cfg.get_traces_config()
    traces.config['traces']['subtracted_offsets'] = {'red': 50, 'green': 75}
    traces.update_self_on_disk()
    assert ProjectData.load_final_project_data(cfg).background_per_pixel == 0


def test_legacy_trace_offset_without_recorded_background_offsets(tmp_path):
    cfg = _config_without_background(tmp_path)
    pre = cfg.get_preprocessing_config()
    pre.config.pop('background_offsets', None)
    pre.config.update(reset_background=False, reset_background_per_pixel=61)
    # update_self_on_disk merges keys, so write the legacy file without the new key directly.
    YAML().dump(pre.config, Path(pre.absolute_self_path))
    assert ProjectData.load_final_project_data(ModularProjectConfig(cfg.absolute_self_path)).background_per_pixel == 61


def test_unsubtracted_videos_use_legacy_offset_in_extraction_and_plotting(tmp_path):
    from wbfm.pipeline.traces import full_step_4_make_traces_from_config
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project

    sp = make_synthetic_project(tmp_path, num_frames=12, shape_xy=(24, 24), background_per_pixel=61)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    pre = cfg.get_preprocessing_config()
    pre.config.update(background_subtraction_applied=False, background_offsets=None)
    pre.update_self_on_disk()
    full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True, make_paper_traces=False)
    project = ProjectData.load_final_project_data(str(sp.project_config_fname))
    for channel in ('red', 'green'):
        table = getattr(project, f'{channel}_traces')
        assert table.attrs['background_per_pixel'] == 61
        frame = table[sp.neuron_names[0]]
        _, y = project.calculate_traces(channel, 'integration', sp.neuron_names[0], bleach_correct=False)
        np.testing.assert_allclose(y, frame.intensity_image - 61 * frame.area)


@pytest.mark.parametrize('first, second', [(False, True), (True, False)])
def test_rerun_does_not_reuse_red_preprocessed_differently(tmp_path, fake_raw_data, warp_mat_spy,
                                                           fake_ndtiff_backgrounds, first, second):
    """An unzipped project preprocessed again with background subtraction switched: red is preprocessed again too,
    so that both channels match"""
    videos, _ = fake_raw_data
    cfg = _create_project_with_background(tmp_path, (0, 1), 'ndtiff')
    mtimes = []
    for do_background_subtraction in (first, second):
        pre = cfg.get_preprocessing_config()
        pre.config['do_background_subtraction'] = do_background_subtraction
        pre.update_self_on_disk()
        cfg = run_preprocessing(ModularProjectConfig(cfg.absolute_self_path), zip_zarr=False)
        assert cfg.get_preprocessing_config().config['background_subtraction_applied'] is do_background_subtraction
        mtimes.append(_red_chunk_mtime(cfg))
    assert mtimes[1] != mtimes[0]  # Red was written again
    p = cfg.get_preprocessing_class(do_background_subtraction=False)
    for red in (True, False):
        offset = (BACKGROUND_VALUE - p.reset_background_per_pixel + (0 if red else 10)) if second else 0
        dat = np.array(zarr_reader_folder_or_zipstore(p.get_path_to_preprocessed_data(red_not_green=red)))
        np.testing.assert_array_equal(dat, videos[red].astype(int) - offset)


def _red_chunk_mtime(cfg):
    red = cfg.get_preprocessing_class(do_background_subtraction=False).get_path_to_preprocessed_data(red_not_green=True)
    return (Path(red) / '0.0.0.0').stat().st_mtime_ns


@pytest.mark.parametrize('change', ['filename', 'reset', 'offset', 'minimum', 'in_place', 'unknown'])
def test_red_and_alignment_regenerated_when_background_changes(tmp_path, fake_raw_data, warp_mat_spy, change):
    cfg = run_preprocessing(_create_project_with_background(tmp_path, (0, 1)), zip_zarr=False)
    matrices, = (Path(cfg.project_dir) / 'dat').glob('*_preprocessed.pickle')
    matrices.write_bytes(b'stale alignment must not be loaded')
    pre = cfg.get_preprocessing_config()
    if change == 'offset':
        cfg.get_preprocessing_class(do_background_subtraction=False)  # Cached before the YAML edit
    subtract = 25
    if change in ('filename', 'in_place'):
        selected = tmp_path / 'another.btf' if change == 'filename' else pre.config['background_fname_red']
        tifffile.imwrite(str(selected), np.full((10 * NUM_PLANES, SZ, SZ), 90, dtype='uint16'))
        pre.config['background_fname_red'] = str(selected)
        subtract = 15
    elif change == 'reset':
        pre.config['reset_background'] = False
        subtract = 100
    elif change == 'offset':
        pre.config['reset_background_per_pixel'] = 60
        subtract = 40
    elif change == 'minimum':
        background = np.full((10 * NUM_PLANES, SZ, SZ), 100, dtype='uint16')
        background[:, 0, 0] = 55
        tifffile.imwrite(pre.config['background_fname_red'], background)
        subtract = 45
    else:
        pre.config['red_background_fingerprint'] = None
    pre.update_self_on_disk()
    cfg = run_preprocessing(cfg, zip_zarr=False)
    assert matrices.read_bytes() != b'stale alignment must not be loaded'
    red = zarr.open(cfg.get_preprocessing_class().get_path_to_preprocessed_data(red_not_green=True))
    expected = np.maximum(fake_raw_data[0][True].astype(int) - subtract, 0)
    if change == 'minimum':
        expected[:, :, 0, 0] = fake_raw_data[0][True][:, :, 0, 0]
    np.testing.assert_array_equal(red[:], expected)


@pytest.mark.parametrize('interrupted', ['red', 'green'])
def test_failed_rerun_hides_both_videos_until_retry(tmp_path, fake_raw_data, warp_mat_spy, monkeypatch, interrupted):
    from wbfm.utils.segmentation.util.utils_reference_segmentation import reference_preprocessed_paths
    cfg = run_preprocessing(_create_project_with_background(tmp_path, (0, 1)), zip_zarr=False)
    cached = ProjectData.load_final_project_data(cfg)
    before = _red_chunk_mtime(cfg)
    red_path = Path(cfg.get_preprocessing_class().get_path_to_preprocessed_data())
    if interrupted == 'red':
        pre = cfg.get_preprocessing_config()
        pre.config['reset_background'] = False
        pre.update_self_on_disk()

    def fail_after_overwrite(self, video, which_channel, **kwargs):
        assert which_channel == interrupted
        raise RuntimeError(f'interrupted {which_channel}')

    with monkeypatch.context() as patch:
        patch.setattr(PreprocessingSettings, 'calculate_alpha_from_data', fail_after_overwrite)
        with pytest.raises(RuntimeError, match=f'interrupted {interrupted}'):
            run_preprocessing(cfg, zip_zarr=False)
    saved = cfg.get_preprocessing_config().config
    if interrupted == 'green':
        assert (red_path / '0.0.0.0').stat().st_mtime_ns == before
    assert saved['background_subtraction_applied'] is None
    assert saved['background_offsets'] is None
    assert saved['red_background_fingerprint'] is None
    assert not cached.check_preprocessed_data()
    cfg = ModularProjectConfig(cfg.absolute_self_path)
    assert not ProjectData.load_final_project_data(cfg).check_preprocessed_data()
    assert not check_preprocessed_data(cfg)
    assert not any(reference_preprocessed_paths(cfg).values())
    cfg = run_preprocessing(cfg, zip_zarr=False)
    assert check_preprocessed_data(cfg)
    project = ProjectData.load_final_project_data(cfg)
    assert project.check_preprocessed_data()
    for red, video in [(True, project.red_data), (False, project.green_data)]:
        correction = 100 if interrupted == 'red' else 25
        np.testing.assert_array_equal(video[:], np.maximum(fake_raw_data[0][red].astype(int) - correction, 0))


def test_preprocessing_excludes_other_writers_until_publication(tmp_path, fake_raw_data, warp_mat_spy, monkeypatch):
    import wbfm.pipeline.project_initialization as initialization
    cfg = run_preprocessing(_create_project_with_background(tmp_path, (0, 1)), zip_zarr=False)
    red = cfg.get_preprocessing_class().get_path_to_preprocessed_data()
    other = ModularProjectConfig(cfg.absolute_self_path)
    original = initialization.calculate_bounding_boxes_and_save

    def competing_writers(*args):
        assert not check_preprocessed_data(other)
        settings = other.get_preprocessing_class()
        with pytest.raises(RuntimeError, match='preprocessing.*in progress'):
            preprocess_all_frames(da.from_array(fake_raw_data[0][True]), settings, 'red', red)
        with pytest.raises(RuntimeError, match='preprocessing.*in progress'):
            preprocess_all_frames_using_config(other, which_channel='red', out_fname=red)
        with pytest.raises(RuntimeError, match='preprocessing.*in progress'):
            write_data_subset_using_config(other, out_fname=red, which_channel='red')
        with pytest.raises(RuntimeError, match='preprocessing.*in progress'):
            initialization.zip_zarr_using_config(settings)
        with pytest.raises(RuntimeError, match='preprocessing.*in progress'):
            initialization.crop_zarr_using_config(other)
        with pytest.raises(RuntimeError, match='preprocessing.*in progress'):
            run_preprocessing(other, zip_zarr=False)
        return original(*args)

    monkeypatch.setattr(initialization, 'calculate_bounding_boxes_and_save', competing_writers)
    cfg = run_preprocessing(cfg, zip_zarr=False)
    assert check_preprocessed_data(cfg)
    np.testing.assert_array_equal(ProjectData.load_final_project_data(cfg).red_data[:], fake_raw_data[0][True] - 25)


def test_first_direct_single_channel_write_stays_incomplete(tmp_path, fake_raw_data):
    cfg = _create_project_with_background(tmp_path, (0,))
    pre = cfg.get_preprocessing_config()
    pre.config['reset_background'] = False
    pre.update_self_on_disk()
    out = str(tmp_path / 'first.zarr')
    write_data_subset_using_config(cfg, out_fname=out, which_channel='red', save_fname_in_red_not_green=True)
    assert cfg.get_preprocessing_config().config['preprocessed_red_fname'] == out
    assert not check_preprocessed_data(cfg)
    loaded = ProjectData.load_final_project_data(cfg.absolute_self_path)
    assert loaded.red_data is loaded.green_data is None
    assert check_preprocessed_data(run_preprocessing(cfg, zip_zarr=False))


@pytest.mark.parametrize('rediscover', [False, True])
def test_explicit_settings_revalidate_before_each_write(tmp_path, fake_raw_data, rediscover):
    cfg = _create_project_with_background(tmp_path, (0,))
    settings = cfg.get_preprocessing_class()
    out = str(tmp_path / 'subset.zarr')

    def write():
        write_data_subset_using_config(cfg, out_fname=out, which_channel='red', preprocessing_settings=settings)

    write()
    original = zarr.open(out, mode='r')[:]
    tifffile.imwrite(settings.background_fname_red, np.full((NUM_PLANES, SZ, SZ), 500, dtype='uint16'))
    if rediscover:
        settings.find_background_files_from_raw_data_path(force_search=True)
    with pytest.raises(BackgroundSubtractionError, match='brighter'):
        write()
    np.testing.assert_array_equal(zarr.open(out, mode='r')[:], original)


@pytest.mark.parametrize('red', [True, False])
def test_subset_replacing_channel_path_invalidates_pair(tmp_path, fake_raw_data, warp_mat_spy, red):
    cfg = run_preprocessing(_create_project_with_background(tmp_path, (0, 1)), zip_zarr=False)
    out = str(tmp_path / 'replacement.zarr')
    channel = 'red' if red else 'green'
    write_data_subset_using_config(cfg, out_fname=out, which_channel=channel, save_fname_in_red_not_green=red)
    pre = cfg.get_preprocessing_config().config
    assert pre[f'preprocessed_{channel}_fname'] == out
    assert not check_preprocessed_data(cfg)
    for key in ('background_subtraction_applied', 'background_offsets', 'red_background_fingerprint'):
        assert pre[key] is None
    assert check_preprocessed_data(run_preprocessing(cfg, zip_zarr=False))


def test_only_overwriting_a_published_channel_invalidates_reuse(tmp_path, fake_raw_data, warp_mat_spy):
    cfg = run_preprocessing(_create_project_with_background(tmp_path, (0, 1)), zip_zarr=False)
    pre = cfg.get_preprocessing_config()
    red = pre.resolve_relative_path_from_config('preprocessed_red_fname')
    pre.config['do_background_subtraction'] = False
    pre.update_self_on_disk()
    preprocess_all_frames_using_config(cfg, which_channel='red', out_fname=str(tmp_path / 'other.zarr'))
    saved = cfg.get_preprocessing_config().config
    assert saved['background_subtraction_applied'] is True
    assert saved['red_background_fingerprint'] == pre.config['red_background_fingerprint']
    assert check_preprocessed_data(cfg)
    out = preprocess_all_frames_using_config(cfg, which_channel='red', out_fname=red)
    np.testing.assert_array_equal(out[:], fake_raw_data[0][True])
    assert not check_preprocessed_data(cfg)
    pre = cfg.get_preprocessing_config()
    for key in ('background_subtraction_applied', 'background_offsets', 'red_background_fingerprint'):
        assert pre.config[key] is None
    pre.config['do_background_subtraction'] = True
    pre.update_self_on_disk()
    cfg = run_preprocessing(cfg, zip_zarr=False)
    np.testing.assert_array_equal(ProjectData.load_final_project_data(cfg).red_data[:], fake_raw_data[0][True] - 25)


def test_rerun_with_the_same_settings_reuses_red(tmp_path, fake_raw_data, warp_mat_spy, fake_ndtiff_backgrounds):
    """(So that the test above does check that red is not reused)"""
    cfg = _create_project_with_background(tmp_path, (0, 1), 'ndtiff')
    cfg = run_preprocessing(cfg, zip_zarr=False)
    before = _red_chunk_mtime(cfg)
    cfg = run_preprocessing(cfg, zip_zarr=False)
    assert _red_chunk_mtime(cfg) == before
    assert cfg.get_preprocessing_config().config['background_subtraction_applied'] is True


@pytest.mark.parametrize('index_bytes', [b'', b'\x00\x01\x02'])
def test_unreadable_ndtiff_background_raises_with_its_path(tmp_path, index_bytes):
    """The real NDTiff reader on an incomplete recording (empty or truncated NDTiff.index; ndstorage raises a plain
    Exception or struct.error): a BackgroundSubtractionError that names the folder"""
    folder = tmp_path / 'day' / 'background' / '2026-01-01_background_Ch0'
    folder.mkdir(parents=True)
    (folder / 'NDTiff.index').write_bytes(index_bytes)
    with pytest.raises(BackgroundSubtractionError, match=str(folder)):
        read_background(str(folder), 10, NUM_PLANES)
    with pytest.raises(BackgroundSubtractionError, match='does not exist'):
        read_background(str(folder.parent / 'missing'), 10, NUM_PLANES)


def _write_ndtiff(folder, coordinates):
    with NDTiffDataset(str(folder), writable=True, summary_metadata={}) as dataset:
        for axes in coordinates:
            value = 100 + 10 * axes.get('time', 0) + axes.get('z', 0)
            dataset.put_image(axes, np.full((SZ, SZ), value, dtype='uint16'), {})
        dataset.finish()


def test_incomplete_ndtiff_background_raises(tmp_path):
    _write_ndtiff(tmp_path, [dict(time=t, z=z) for t, z in [(0, 0), (0, 1), (1, 0)]])
    with pytest.raises(BackgroundSubtractionError, match=f'incomplete.*{tmp_path}'):
        read_background(str(tmp_path), 10, NUM_PLANES)


@pytest.mark.parametrize('axis', ['channel', 'position'])
def test_ndtiff_background_rejects_multiple_channels_or_positions(tmp_path, axis):
    _write_ndtiff(tmp_path, [{'time': t, axis: index} for t in range(2) for index in range(2)])
    with pytest.raises(BackgroundSubtractionError, match=axis):
        read_background(str(tmp_path), 10, NUM_PLANES)


@pytest.mark.parametrize('axes', [('time', 'channel', 'z'), ('time',), ('z',), ('position', 'channel')])
def test_ndtiff_background_uses_named_axes(tmp_path, axes):
    times = range(3) if 'time' in axes else range(1)
    planes = range(2) if 'z' in axes else range(1)
    _write_ndtiff(tmp_path, [{k: v for k, v in dict(time=t, z=z, position=4, channel=1).items() if k in axes}
                             for t in times for z in planes])
    volumes = read_background(str(tmp_path), 10, NUM_PLANES)
    assert np.shape(volumes) == (len(times), len(planes), SZ, SZ)
    np.testing.assert_array_equal(np.array(volumes)[:, :, 0, 0], [[100 + 10*t + z for z in planes] for t in times])


def test_single_plane_ndtiff_background_keeps_the_time_axis(tmp_path):
    """(position, time, channel, z=1, y, x): the first 10 time points are 10 volumes of one plane"""
    folder = tmp_path / 'bg_Ch0'
    folder.mkdir()
    _write_ndtiff(folder, [dict(position=0, time=t, channel=0, z=0) for t in range(30)])
    volumes = read_background(str(folder), 10, None)
    assert len(volumes) == 10
    assert volumes[0].shape == (1, SZ, SZ)
    assert [int(v[0, 0, 0]) for v in volumes] == [100 + 10 * t for t in range(10)]


def test_project_from_nwb_turns_background_subtraction_off(tmp_path, monkeypatch):
    """An nwb file holds no background recording: its project is created with do_background_subtraction false"""
    import wbfm.pipeline.project_initialization as project_initialization
    from wbfm.tests.unit_tests.test_single_channel_creation import WORKTREE_DEFAULTS
    from wbfm.utils.external.utils_yaml import load_config
    monkeypatch.setattr(project_initialization, '_fill_physical_units_from_nwb_file', lambda *args, **kwargs: None)
    nwb_file = tmp_path / 'recording.nwb'
    nwb_file.write_bytes(b'')
    config = load_config(Path(WORKTREE_DEFAULTS) / 'project_config.yaml')
    config.update(project_dir=str(tmp_path / 'projects'), experimenter='test')
    (tmp_path / 'projects').mkdir()
    project_fname = project_initialization.build_project_structure_from_nwb_file(config, str(nwb_file),
                                                                                 copy_nwb_file=True)
    pre_config = ModularProjectConfig(str(project_fname)).get_preprocessing_config().config
    assert pre_config['do_background_subtraction'] is False
