"""
Background subtraction in preprocessing (step 0b): applied to every volume of both channels

Previously perform_preprocessing turned do_background_subtraction off after its first call (a `finally:`), and the
preprocessing step got the settings object that loading the project had cached with subtraction off, so no volume was
subtracted
"""
from pathlib import Path

import dask.array as da
import numpy as np
import pytest
import tifffile
from ndstorage import NDTiffDataset

from wbfm.pipeline.project_initialization import build_project_structure_from_config, preprocess_fluorescence_data
from wbfm.utils.external.custom_errors import BackgroundSubtractionError
from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
from wbfm.utils.general.preprocessing.utils_preprocessing import PreprocessingSettings, perform_preprocessing, \
    preprocess_all_frames, preprocess_all_frames_using_config
from wbfm.utils.general.utils_filenames import find_background_for_channel
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.tests.unit_tests.test_single_channel_creation import make_raw_folder, make_btf_raw_folder, make_config, \
    create_from_parent
from wbfm.tests.unit_tests.test_single_channel_preprocessing import use_local_project_defaults, fake_raw_data, \
    warp_mat_spy, run_preprocessing, NUM_VOLUMES, NUM_PLANES, SZ  # noqa: F401 (fixtures)

# Camera offset of the synthetic background recording of each raw channel (different, to catch swapped channels)
BACKGROUND = {0: 100, 1: 110}
RESET = 75  # reset_background_per_pixel of the project defaults: kept in the subtracted data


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
    # Clipped at zero
    assert np.all(perform_preprocessing(np.full_like(vol, 10), s, 0, which_channel='red') == 0)


def test_perform_preprocessing_without_a_loaded_background_raises():
    s = PreprocessingSettings()
    vol = np.full((NUM_PLANES, SZ, SZ), 100, dtype='uint16')
    with pytest.raises(BackgroundSubtractionError, match='prepare_background_subtraction'):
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


def _write_background(folder, value, background_format='btf', shape=(SZ, SZ)):
    """A background channel folder with a .btf file, or an NDTiff recording (3 volumes) in the folder itself"""
    folder.mkdir(parents=True)
    if background_format == 'btf':
        tifffile.imwrite(str(folder / f'{folder.name}bigtiff.btf'),
                         np.full((10 * NUM_PLANES,) + shape, value, dtype='uint16'))
    else:
        with NDTiffDataset(str(folder), writable=True, summary_metadata={}) as dataset:
            for t in range(3):
                for z in range(NUM_PLANES):
                    dataset.put_image(dict(time=t, z=z), np.full(shape, value, dtype='uint16'), {})
            dataset.finish()


def _create_project(tmp_path, channels, backgrounds=(), background_format='btf', **preprocessing):
    """<tmp>/raw/<dataset>/<channel folders>, and <tmp>/raw/background/<...>background_Ch<i> for each of backgrounds
    (plus a brighter behavior background, which must never be used)"""
    parent = make_raw_folder(tmp_path, channels=channels)
    background = parent.parent / 'background'
    for c in backgrounds:
        _write_background(background / f'2026-01-01_background_Ch{c}', BACKGROUND[c], background_format)
        _write_background(background / f'2026-01-01_background_Ch{c}-BH', 1000)
    cfg = ModularProjectConfig(str(build_project_structure_from_config(make_config(parent, tmp_path))))
    pre = cfg.get_preprocessing_config()
    assert pre.config['do_background_subtraction'] is True  # The default for new projects
    pre.config.update(do_rigid_alignment=False, raw_number_of_planes=NUM_PLANES, **preprocessing)
    pre.update_self_on_disk()
    return ModularProjectConfig(cfg.absolute_self_path)


def _preprocessed(cfg, red):
    p = cfg.get_preprocessing_class(do_background_subtraction=False)
    return np.array(zarr_reader_folder_or_zipstore(p.get_path_to_preprocessed_data(red_not_green=red)))


def test_configured_background_uses_mount_resolver(tmp_path, fake_raw_data, monkeypatch):
    mounted = 'Z:/recordings/background.btf'
    _write_background(tmp_path / 'recording', BACKGROUND[0])
    local = tmp_path / 'recording' / 'recordingbigtiff.btf'
    cfg = _create_project(tmp_path, (0,), background_fname_red=mounted)
    monkeypatch.setattr('wbfm.utils.projects.project_config_classes.resolve_mounted_path_in_current_os',
                        lambda path: str(local) if path == mounted else path)
    p = cfg.get_preprocessing_class()
    p.prepare_background_subtraction()
    assert np.all(p.background_red == BACKGROUND[0] - RESET)
    assert cfg.get_preprocessing_config().config['background_fname_red'] == mounted


def test_direct_preprocessing_checks_backgrounds_before_overwriting(tmp_path, fake_raw_data):
    videos, _ = fake_raw_data
    cfg = _create_project(tmp_path, (0, 1))
    out = str(tmp_path / 'red.zarr')
    with pytest.warns(RuntimeWarning, match='will NOT be background subtracted'):
        result = preprocess_all_frames_using_config(cfg, which_channel='red', out_fname=out)
    np.testing.assert_array_equal(result[:], videos[True])

    pre = cfg.get_preprocessing_config()
    pre.config['background_fname_green'] = str(tmp_path / 'missing.btf')
    pre.update_self_on_disk()
    cfg = ModularProjectConfig(cfg.absolute_self_path)
    before = Path(pre.absolute_self_path).read_bytes()
    with pytest.raises(BackgroundSubtractionError, match='missing.btf does not exist'):
        preprocess_all_frames_using_config(cfg, cfg.get_preprocessing_class(), which_channel='red', out_fname=out)
    np.testing.assert_array_equal(result[:], videos[True])
    assert Path(pre.absolute_self_path).read_bytes() == before


@pytest.mark.parametrize('background_format', ['btf', 'ndtiff'])
@pytest.mark.parametrize('channels', [(0, 1), (0,), (1,)])
def test_step_0b_subtracts_background_from_every_volume(tmp_path, fake_raw_data, warp_mat_spy, channels,
                                                        background_format):
    videos, _ = fake_raw_data
    cfg = _create_project(tmp_path, channels, backgrounds=channels, background_format=background_format)
    # Loading the project (ProjectData, inside step 0b) caches the settings with background subtraction off
    cfg = run_preprocessing(cfg, zip_zarr=False)

    pre = cfg.get_preprocessing_config().config
    assert pre['background_subtraction_applied'] is True
    for red in (True, False):
        # Single channel: the one raw channel's background for both names
        c = channels[0] if len(channels) == 1 else (0 if red else 1)
        video = videos[red or len(channels) == 1].astype(int)
        # Identity camera alignment (warp_mat_spy) and no mirroring: only the subtraction, in every volume
        np.testing.assert_array_equal(_preprocessed(cfg, red), video - (BACKGROUND[c] - RESET))
        assert f'2026-01-01_background_Ch{c}' in pre[f"background_fname_{'red' if red else 'green'}"]


def test_step_0b_with_subtraction_off(tmp_path, fake_raw_data, warp_mat_spy):
    videos, _ = fake_raw_data
    cfg = _create_project(tmp_path, (0, 1), backgrounds=(0, 1), do_background_subtraction=False)
    cfg = run_preprocessing(cfg, zip_zarr=False)
    assert cfg.get_preprocessing_config().config['background_subtraction_applied'] is False
    for red in (True, False):
        np.testing.assert_array_equal(_preprocessed(cfg, red), videos[red])


@pytest.mark.parametrize('channels, available', [((0, 1), ()), ((0, 1), (0,)), ((1,), (0,))])
def test_missing_background_warns_and_continues_unsubtracted(tmp_path, fake_raw_data, warp_mat_spy, channels,
                                                             available):
    videos, _ = fake_raw_data
    cfg = _create_project(tmp_path, channels, backgrounds=available)
    with pytest.warns(RuntimeWarning, match='will NOT be background subtracted') as caught:
        cfg = run_preprocessing(cfg, zip_zarr=False)
    assert 'do_background_subtraction: false' in str(caught[0].message)
    pre = cfg.get_preprocessing_config().config
    assert pre['do_background_subtraction'] is True
    assert pre['background_subtraction_applied'] is False
    assert pre['background_fname_red'] is pre['background_fname_green'] is None
    for red in (True, False):
        np.testing.assert_array_equal(_preprocessed(cfg, red), videos[red or len(channels) == 1])


@pytest.mark.parametrize('problem, match', [('ambiguous', 'several Ch1 backgrounds'),
                                            ('unreadable', 'could not read'),
                                            ('wrong_shape', 'shape'),
                                            ('brighter', 'brighter than the data'),
                                            ('configured_missing', 'missing.btf does not exist'),
                                            ('reset_background_false', 'reset_background')])
def test_background_problems_raise_before_anything_is_written(tmp_path, fake_raw_data, warp_mat_spy, problem, match):
    cfg = _create_project(tmp_path, (0, 1), backgrounds=(0, 1))
    green_folder = cfg.get_folder_with_background() / '2026-01-01_background_Ch1'
    green_btf = green_folder / f'{green_folder.name}bigtiff.btf'
    pre = cfg.get_preprocessing_config()
    if problem == 'ambiguous':
        _write_background(green_folder.parent / 'another_background_Ch1', BACKGROUND[1], 'ndtiff')
    elif problem == 'unreadable':
        green_btf.write_bytes(b'not a tiff')
    elif problem == 'wrong_shape':
        green_btf.unlink()
        green_folder.rmdir()
        _write_background(green_folder, BACKGROUND[1], shape=(SZ // 2, SZ))
    elif problem == 'brighter':
        tifffile.imwrite(str(green_btf), np.full((10 * NUM_PLANES, SZ, SZ), 200, dtype='uint16'))
    elif problem == 'configured_missing':
        pre.config['background_fname_green'] = str(tmp_path / 'missing.btf')
    elif problem == 'reset_background_false':
        pre.config['reset_background'] = False
    pre.update_self_on_disk()
    cfg = ModularProjectConfig(cfg.absolute_self_path)
    config_fname = Path(cfg.get_preprocessing_config_filename())
    before = config_fname.read_bytes()

    with pytest.raises(BackgroundSubtractionError, match=match):
        preprocess_fluorescence_data(cfg, to_zip_zarr_using_7z=False)

    assert not list((Path(cfg.project_dir) / 'dat').glob('*.zarr*'))
    assert config_fname.read_bytes() == before


def test_bigtiff_checks_background_before_saving_num_frames(tmp_path, fake_raw_data):
    cfg = create_from_parent(make_btf_raw_folder(tmp_path, channels=(0,)), tmp_path)
    assert cfg.num_frames is None
    tifffile.imwrite(cfg.config['red_bigtiff_fname'], np.ones((2 * cfg.num_slices, SZ, SZ), dtype='uint16'))
    pre = cfg.get_preprocessing_config()
    pre.config['background_fname_red'] = str(tmp_path / 'missing.btf')
    pre.update_self_on_disk()
    configs = [Path(cfg.absolute_self_path), Path(pre.absolute_self_path)]
    before = [path.read_bytes() for path in configs]
    with pytest.raises(BackgroundSubtractionError, match='missing.btf does not exist'):
        preprocess_fluorescence_data(cfg.absolute_self_path, to_zip_zarr_using_7z=False)
    assert [path.read_bytes() for path in configs] == before
    assert not list((Path(cfg.project_dir) / 'dat').glob('*.zarr*'))


def _red_mtime(cfg):
    red = cfg.get_preprocessing_class(do_background_subtraction=False).get_path_to_preprocessed_data(red_not_green=True)
    return (Path(red) / '0.0.0.0').stat().st_mtime_ns


def test_red_is_only_reused_if_preprocessed_without_subtraction(tmp_path, fake_raw_data, warp_mat_spy):
    videos, _ = fake_raw_data
    cfg = _create_project(tmp_path, (0, 1), backgrounds=(0, 1), do_background_subtraction=False)
    cfg = run_preprocessing(cfg, zip_zarr=False)
    first = _red_mtime(cfg)
    cfg = run_preprocessing(cfg, zip_zarr=False)
    assert _red_mtime(cfg) == first  # Reused: still not subtracted

    for _ in range(2):  # Turned on: red is preprocessed again, every time
        pre = cfg.get_preprocessing_config()
        pre.config['do_background_subtraction'] = True
        pre.update_self_on_disk()
        before = _red_mtime(cfg)
        cfg = run_preprocessing(ModularProjectConfig(cfg.absolute_self_path), zip_zarr=False)
        assert _red_mtime(cfg) != before
        assert cfg.get_preprocessing_config().config['background_subtraction_applied'] is True
        np.testing.assert_array_equal(_preprocessed(cfg, True), videos[True].astype(int) - (BACKGROUND[0] - RESET))


def test_turning_subtraction_off_replaces_subtracted_red(tmp_path, fake_raw_data, warp_mat_spy):
    videos, _ = fake_raw_data
    cfg = _create_project(tmp_path, (0, 1), backgrounds=(0, 1))
    cfg = run_preprocessing(cfg, zip_zarr=False)
    np.testing.assert_array_equal(_preprocessed(cfg, True), videos[True].astype(int) - (BACKGROUND[0] - RESET))

    pre = cfg.get_preprocessing_config()
    pre.config['do_background_subtraction'] = False
    pre.update_self_on_disk()
    cfg = run_preprocessing(ModularProjectConfig(cfg.absolute_self_path), zip_zarr=False)
    assert cfg.get_preprocessing_config().config['background_subtraction_applied'] is False
    np.testing.assert_array_equal(_preprocessed(cfg, True), videos[True])


def test_find_background_for_channel(tmp_path):
    files = {'2026-01-01_background_Ch0': '2026-01-01_background_Ch0bigtiff.btf',
             '2026-01-01_background_Ch0-BH': 'background.btf',  # Behavior
             'background-channel-1': 'NDTiff.index',
             '2026-01-01_background_Ch20': 'background.btf',  # Not Ch2
             '2026-01-01_Ch2': 'background.btf'}  # Not a background folder
    for folder, file in files.items():
        (tmp_path / folder).mkdir()
        (tmp_path / folder / file).touch()
    assert find_background_for_channel(tmp_path, 0) == str(tmp_path / '2026-01-01_background_Ch0' /
                                                         '2026-01-01_background_Ch0bigtiff.btf')
    assert find_background_for_channel(tmp_path, 1) == str(tmp_path / 'background-channel-1')
    assert find_background_for_channel(tmp_path, 2) is None
    assert find_background_for_channel(tmp_path / 'missing', 0) is None
    (tmp_path / 'background-channel-1' / 'background.btf').touch()
    with pytest.raises(BackgroundSubtractionError, match='several Ch1'):
        find_background_for_channel(tmp_path, 1)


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
