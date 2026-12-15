"""
Step 0a (project creation) for single-channel recordings, using synthetic raw folder layouts in tmp_path

The raw channel is chosen with dataset_params.single_channel_folder (a string contained in the folder name); old
projects have the bool dataset_params.single_channel, which is still read but not accepted at creation.

See docs/single_channel_design.md
"""
import copy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import wbfm
import wbfm.pipeline.project_initialization as project_initialization
from wbfm.pipeline.project_initialization import build_project_structure_from_config, _resolve_single_channel, \
    _select_single_channel_by_name, raise_if_legacy_single_channel_argument
from wbfm.utils.general.preprocessing.utils_preprocessing import PreprocessingSettings
from wbfm.utils.general.utils_filenames import parse_single_channel_folder, generate_output_data_names, \
    is_single_channel_from_dataset_params, raw_channel_index_from_fname, is_behavior_folder_name
from wbfm.utils.external.custom_errors import BackgroundSubtractionError, IncompleteConfigFileError
from wbfm.utils.external.utils_yaml import load_config
from wbfm.utils.projects.project_config_classes import ModularProjectConfig

DATASET_NAME = '2026-01-01_12-00_testworm_worm1'
WORKTREE_DEFAULTS = str(Path(wbfm.__file__).parent / 'new_project_defaults')
RAW_CONFIG = "num_z_planes: 24\nflyback_saved: True\nnum_flyback_planes_discarded: 2\nz_step_size: 1.5\nexposure_time: 12\n"
_UNSET = object()


@pytest.fixture(autouse=True)
def use_local_project_defaults(monkeypatch):
    # By default the template is taken from the pip-installed package, which may be another checkout
    monkeypatch.setattr(project_initialization, 'get_location_of_new_project_defaults', lambda: WORKTREE_DEFAULTS)


def make_raw_folder(tmp_path, channels=(0, 1), raw_config_in_parent=True, raw_config_in_channel=False):
    """Synthetic raw data folder: one ndtiff folder per channel (only NDTiff.index is needed for discovery)"""
    parent = tmp_path / 'raw' / DATASET_NAME
    parent.mkdir(parents=True)
    for c in channels:
        ch_folder = parent / f'{DATASET_NAME}_Ch{c}'
        ch_folder.mkdir()
        (ch_folder / 'NDTiff.index').write_bytes(b'')
        if raw_config_in_channel:
            (ch_folder / 'config.yaml').write_text(RAW_CONFIG)
    if raw_config_in_parent:
        (parent / 'config.yaml').write_text(RAW_CONFIG)
    return parent


def make_config(parent, tmp_path, single_channel_folder=_UNSET, legacy_single_channel=_UNSET):
    config = copy.deepcopy(load_config(Path(WORKTREE_DEFAULTS) / 'project_config.yaml'))
    config['parent_data_folder'] = str(parent) if parent is not None else None
    project_dir = tmp_path / 'projects'
    project_dir.mkdir(exist_ok=True)
    config['project_dir'] = str(project_dir)
    config['experimenter'] = 'test'
    if single_channel_folder is not _UNSET:
        config['dataset_params']['single_channel_folder'] = single_channel_folder
    if legacy_single_channel is not _UNSET:
        config['dataset_params']['single_channel'] = legacy_single_channel
    return config


def create(tmp_path, **kwargs):
    config_kwargs = {k: kwargs.pop(k) for k in ('single_channel_folder', 'legacy_single_channel') if k in kwargs}
    parent = make_raw_folder(tmp_path, **kwargs)
    config = make_config(parent, tmp_path, **config_kwargs)
    project_fname = build_project_structure_from_config(config)
    return ModularProjectConfig(str(project_fname)), parent


def create_from_parent(parent, tmp_path, single_channel_folder=_UNSET):
    config = make_config(parent, tmp_path, single_channel_folder=single_channel_folder)
    return ModularProjectConfig(str(build_project_structure_from_config(config)))


def add_behavior_folder(parent, ndtiff=True, name_suffix='_Ch0-BH'):
    """Behavior folder like the real ones (..._Ch0-BH), which must never be chosen as a fluorescence channel"""
    bh = parent / f'{DATASET_NAME}{name_suffix}'
    bh.mkdir()
    if ndtiff:
        (bh / 'NDTiff.index').write_bytes(b'')
    else:
        (bh / f'{bh.name}bigtiff.btf').write_bytes(b'')
    return bh


def make_btf_raw_folder(tmp_path, channels=(0, 1), underscore=False, behavior=True, stage_position=False):
    """Deprecated bigtiff layout: <parent>/<dataset>_Ch0/<dataset>_Ch0bigtiff.btf (or ..._Ch0_bigtiff.btf)"""
    parent = tmp_path / 'raw' / DATASET_NAME
    parent.mkdir(parents=True)
    for c in channels:
        ch_folder = parent / f'{DATASET_NAME}_Ch{c}'
        ch_folder.mkdir()
        sep = '_' if underscore else ''
        (ch_folder / f'{ch_folder.name}{sep}bigtiff.btf').write_bytes(b'')
        (ch_folder / 'comments.txt').write_text('')
    if behavior:
        add_behavior_folder(parent, ndtiff=False)
    if stage_position:
        (parent / f'{DATASET_NAME}-TablePosRecord.txt').write_text('stage positions\n')
    (parent / 'config.yaml').write_text(RAW_CONFIG)
    return parent


def preprocessing_class(cfg):
    p = PreprocessingSettings.load_from_yaml(cfg.get_preprocessing_config_filename())
    p.cfg_preprocessing = cfg.get_preprocessing_config()
    p.cfg_project = cfg
    return p


def projects_created(tmp_path):
    return list((tmp_path / 'projects').iterdir())


# Pure logic


def test_resolve_two_channels_unchanged():
    assert _resolve_single_channel('g', 'r') == ('g', 'r', False)


def test_resolve_only_red():
    assert _resolve_single_channel(None, 'r') == ('r', 'r', True)


def test_resolve_only_green():
    assert _resolve_single_channel('g', None) == ('g', 'g', True)


def test_resolve_nothing_found():
    assert _resolve_single_channel(None, None) == (None, None, False)


@pytest.mark.parametrize('value, expected', [(None, None), ('Ch1', 'Ch1'), (' Ch0 ', 'Ch0'),
                                             ('worm1_Ch1', 'worm1_Ch1')])
def test_parse_single_channel_folder(value, expected):
    assert parse_single_channel_folder(value) == expected


@pytest.mark.parametrize('value, error', [(True, TypeError), (False, TypeError), (0, TypeError), (1, TypeError),
                                          (1.5, TypeError), (['Ch1'], TypeError), ('', ValueError),
                                          ('   ', ValueError)])
def test_parse_single_channel_folder_wrong_values(value, error):
    with pytest.raises(error, match='must be null .* or a non-empty string'):
        parse_single_channel_folder(value)


@pytest.mark.parametrize('dataset_params, expected', [
    (None, False), ({}, False),
    ({'single_channel': True}, True), ({'single_channel': False}, False), ({'single_channel': np.bool_(True)}, True),
    ({'single_channel_folder': None}, False), ({'single_channel_folder': 'Ch1'}, True),
    ({'single_channel_folder': None, 'single_channel': True}, True),
    ({'single_channel_folder': 'Ch1', 'single_channel': True}, True),
])
def test_is_single_channel_from_dataset_params(dataset_params, expected):
    assert is_single_channel_from_dataset_params(dataset_params) is expected


@pytest.mark.parametrize('dataset_params, error', [
    ({'single_channel': 'true'}, TypeError), ({'single_channel': 'Ch1'}, TypeError), ({'single_channel': 1}, TypeError),
    ({'single_channel_folder': True}, TypeError), ({'single_channel_folder': ''}, ValueError),
    ({'single_channel_folder': 'Ch1', 'single_channel': False}, ValueError),
])
def test_is_single_channel_from_dataset_params_wrong_values(dataset_params, error):
    with pytest.raises(error):
        is_single_channel_from_dataset_params(dataset_params)


@pytest.mark.parametrize('fname, is_btf, expected', [
    ('/a/x_Ch0', False, 0), ('/a/x_Ch1', False, 1), ('/a/x_Ch2', False, 2),
    ('/a/x_Ch1/x_Ch1bigtiff.btf', True, 1), ('/a/x_Ch0/x_Ch0_bigtiff.btf', True, 0),
    ('/a/x_GCaMP', False, None), ('/a/x_Ch0-BH', False, None), ('/a/x_Ch1_extra', False, None),
    ('/a/x_Ch0/x_Ch1bigtiff.btf', True, None),  # contradicting folder and file names
])
def test_raw_channel_index_from_fname(fname, is_btf, expected):
    assert raw_channel_index_from_fname(fname, is_btf) == expected


@pytest.mark.parametrize('name, expected', [('x_Ch0-BH', True), ('x_Ch0-behaviour', True), ('x_behavior', True),
                                            ('x_Ch0', False), ('x_Ch1', False)])
def test_is_behavior_folder_name(name, expected):
    assert is_behavior_folder_name(name) is expected


# Full project creation: automatic detection (no single_channel_folder)


def test_two_channel_project_unchanged(tmp_path):
    cfg, parent = create(tmp_path, channels=(0, 1))
    assert not cfg.is_single_channel
    assert cfg.single_channel_folder is None
    assert cfg.config['red_fname'] == str(parent / f'{DATASET_NAME}_Ch0')
    assert cfg.config['green_fname'] == str(parent / f'{DATASET_NAME}_Ch1')
    assert cfg.config['dataset_params']['single_channel_folder'] is None
    assert 'single_channel' not in cfg.config['dataset_params']
    # Other dataset params are kept
    assert 'red_and_green_mirrored' in cfg.config['dataset_params']
    # Project name from the date of the red channel
    assert Path(cfg.project_dir).name == 'test-2026-01-01'
    assert Path(cfg.get_local_raw_data_config_filename()).exists()


@pytest.mark.parametrize('channel', [0, 1])
def test_single_raw_channel_creates_single_channel_project(tmp_path, channel):
    cfg, parent = create(tmp_path, channels=(channel,))
    expected = str(parent / f'{DATASET_NAME}_Ch{channel}')
    assert cfg.is_single_channel
    assert cfg.config['red_fname'] == expected
    assert cfg.config['green_fname'] == expected
    # The folder used is recorded with the new key
    assert cfg.single_channel_folder == f'{DATASET_NAME}_Ch{channel}'
    assert 'single_channel' not in cfg.config['dataset_params']
    # Other dataset params are kept
    assert 'red_and_green_mirrored' in cfg.config['dataset_params']
    assert 'segment_and_track_on_green_channel' in cfg.config['dataset_params']

    # Everything anchored on the red filename still works
    assert Path(cfg.project_dir).name == 'test-2026-01-01'
    assert cfg.get_folder_for_all_channels() == parent
    assert cfg.get_raw_data_fname(red_not_green=True) == cfg.get_raw_data_fname(red_not_green=False)
    assert Path(cfg.get_local_raw_data_config_filename()).exists()
    assert cfg.config['physical_units']['exposure_time'] == 12
    # No behavior folder in this raw data: same answer as for a two-channel immobilized recording
    assert cfg.get_behavior_raw_parent_folder_from_red_fname() == (None, False)
    assert preprocessing_class(cfg)._single_channel_raw_index() == channel


def test_single_channel_raw_config_inside_channel_folder(tmp_path):
    """Some single-channel recordings only have the raw data config inside the ndtiff folder"""
    cfg, parent = create(tmp_path, channels=(0,), raw_config_in_parent=False, raw_config_in_channel=True)
    assert cfg.is_single_channel
    assert cfg.config['physical_units']['exposure_time'] == 12
    assert Path(cfg.get_local_raw_data_config_filename()).exists()


def test_two_channel_raw_config_inside_channel_folder(tmp_path):
    """Two-channel recordings with the raw data config only inside the channel folders (e.g. 20261126/emccd)"""
    cfg, parent = create(tmp_path, channels=(0, 1), raw_config_in_parent=False, raw_config_in_channel=True)
    assert not cfg.is_single_channel
    assert cfg.config['physical_units']['exposure_time'] == 12
    assert Path(cfg.get_local_raw_data_config_filename()).exists()


def test_no_raw_config_anywhere_rejected(tmp_path):
    with pytest.raises(IncompleteConfigFileError):
        create(tmp_path, channels=(0, 1), raw_config_in_parent=False, raw_config_in_channel=False)


def test_no_channels_still_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        create(tmp_path, channels=())


def test_btf_two_channels_unchanged(tmp_path):
    parent = make_btf_raw_folder(tmp_path)
    cfg = create_from_parent(parent, tmp_path)
    assert not cfg.is_single_channel
    assert cfg.config['red_bigtiff_fname'].endswith('_Ch0bigtiff.btf')
    assert cfg.config['green_bigtiff_fname'].endswith('_Ch1bigtiff.btf')


@pytest.mark.parametrize('single_channel_folder', [_UNSET, None])
def test_relative_parent_data_folder(tmp_path, monkeypatch, single_channel_folder):
    """A relative parent_data_folder is made absolute (the raw names were doubled before)"""
    parent = make_raw_folder(tmp_path, channels=(0, 1))
    monkeypatch.chdir(tmp_path)
    cfg = create_from_parent(Path('raw') / DATASET_NAME, tmp_path, single_channel_folder)
    assert cfg.config['parent_data_folder'] == str(parent)
    assert cfg.config['red_fname'] == str(parent / f'{DATASET_NAME}_Ch0')
    assert cfg.config['green_fname'] == str(parent / f'{DATASET_NAME}_Ch1')


# Errors at creation: the old key and wrong types


@pytest.mark.parametrize('legacy', [True, False, 'Ch1'])
def test_legacy_key_rejected_at_creation(tmp_path, legacy):
    """The old bool silently chose Ch0 when both channels exist; it is not accepted for new projects"""
    with pytest.raises(ValueError, match='single_channel_folder') as e:
        create(tmp_path, channels=(0, 1), legacy_single_channel=legacy)
    assert 'no longer accepted' in str(e.value)
    assert projects_created(tmp_path) == []


def test_legacy_key_rejected_on_command_line():
    """0a-create_new_project.py checks its arguments, because sacred would reject the unknown key unhelpfully"""
    raise_if_legacy_single_channel_argument(['with', 'parent_data_folder=/x', 'dataset_params.single_channel_folder=Ch1'])
    with pytest.raises(ValueError, match='no longer accepted.*single_channel_folder'):
        raise_if_legacy_single_channel_argument(['with', 'parent_data_folder=/x', 'dataset_params.single_channel=True'])


@pytest.mark.parametrize('value, error', [(True, TypeError), (False, TypeError), (1, TypeError), ('', ValueError),
                                          (['Ch1'], TypeError)])
def test_wrong_single_channel_folder_type_rejected_at_creation(tmp_path, value, error):
    with pytest.raises(error, match='non-empty string') as e:
        create(tmp_path, channels=(0, 1), single_channel_folder=value)
    assert 'single_channel_folder=Ch1' in str(e.value)  # Example of the accepted value
    assert projects_created(tmp_path) == []


def test_parent_folder_and_raw_filenames_rejected(tmp_path):
    """Raw filenames would compete with the ones found in parent_data_folder (bigtiff keys are read first)"""
    parent = make_raw_folder(tmp_path, channels=(0, 1))
    old = str(tmp_path / 'old_recording_Ch0' / 'old_recording_Ch0bigtiff.btf')
    for single_channel_folder in (_UNSET, 'Ch1'):
        config = make_config(parent, tmp_path, single_channel_folder=single_channel_folder)
        config['red_bigtiff_fname'] = old
        with pytest.raises(ValueError, match='not both'):
            build_project_structure_from_config(config)
    assert projects_created(tmp_path) == []


# Choosing the channel: dataset_params.single_channel_folder


@pytest.mark.parametrize('channel', [0, 1])
def test_string_selects_channel_ndtiff(tmp_path, channel):
    parent = make_raw_folder(tmp_path, channels=(0, 1))
    add_behavior_folder(parent)
    cfg = create_from_parent(parent, tmp_path, f'Ch{channel}')
    expected = str(parent / f'{DATASET_NAME}_Ch{channel}')
    assert cfg.is_single_channel is True
    assert cfg.config['red_fname'] == expected
    assert cfg.config['green_fname'] == expected
    assert 'red_bigtiff_fname' not in cfg.config or cfg.config['red_bigtiff_fname'] is None
    # The choice is kept in the project config, also on disk
    assert cfg.single_channel_folder == f'Ch{channel}'
    assert load_config(cfg.absolute_self_path)['dataset_params']['single_channel_folder'] == f'Ch{channel}'
    assert 'single_channel' not in load_config(cfg.absolute_self_path)['dataset_params']
    assert ModularProjectConfig(str(cfg.absolute_self_path)).is_single_channel is True
    # Other dataset params are kept
    assert 'red_and_green_mirrored' in cfg.config['dataset_params']
    # Everything anchored on the red filename uses the chosen channel
    assert Path(cfg.project_dir).name == 'test-2026-01-01'
    assert cfg.get_folder_for_all_channels() == parent
    assert cfg.get_raw_data_fname(red_not_green=True) == (Path(expected), False)
    assert cfg.get_raw_data_fname(red_not_green=False) == (Path(expected), False)
    assert Path(generate_output_data_names(cfg)[0]).name == f'{DATASET_NAME}_Ch{channel}_preprocessed.zarr'
    assert cfg.get_behavior_raw_parent_folder_from_red_fname() == (parent / f'{DATASET_NAME}_Ch0-BH', True)
    # The single-channel background lookup reads the raw channel index from the chosen red filename
    p = preprocessing_class(cfg)
    assert p.is_single_channel
    assert p._single_channel_raw_index() == channel


@pytest.mark.parametrize('underscore', [False, True])
@pytest.mark.parametrize('channel', [0, 1])
def test_string_selects_channel_btf(tmp_path, channel, underscore):
    parent = make_btf_raw_folder(tmp_path, underscore=underscore)
    cfg = create_from_parent(parent, tmp_path, f'Ch{channel}')
    ch_folder = parent / f'{DATASET_NAME}_Ch{channel}'
    expected = str(ch_folder / f"{ch_folder.name}{'_' if underscore else ''}bigtiff.btf")
    assert cfg.is_single_channel
    assert cfg.config['red_bigtiff_fname'] == expected
    assert cfg.config['green_bigtiff_fname'] == expected
    assert cfg.single_channel_folder == f'Ch{channel}'
    assert cfg.get_raw_data_fname(red_not_green=True) == (Path(expected), True)
    assert cfg.get_folder_for_all_channels() == parent
    assert preprocessing_class(cfg)._single_channel_raw_index() == channel


def test_string_any_distinguishing_substring(tmp_path):
    parent = make_raw_folder(tmp_path, channels=(0, 1))
    cfg = create_from_parent(parent, tmp_path, 'worm1_Ch1')
    assert cfg.config['red_fname'] == str(parent / f'{DATASET_NAME}_Ch1')
    assert cfg.single_channel_folder == 'worm1_Ch1'


def test_string_selects_folder_without_channel_suffix(tmp_path, caplog):
    """
    Any channel folder can be chosen; then the background channel can not be told from the name: a warning at
    creation, and an error (not another channel's background) when the background is looked up
    """
    day = tmp_path / 'day'
    parent = make_raw_folder(day, channels=(0, 1))
    other = parent / f'{DATASET_NAME}_GCaMP'
    other.mkdir()
    (other / 'NDTiff.index').write_bytes(b'')
    # A background folder of the day, as for freely moving recordings
    background = parent.parent / 'background' / '2026-01-01_background_Ch0'
    background.mkdir(parents=True)
    (background / '2026-01-01_background_Ch0bigtiff.btf').write_bytes(b'')
    with caplog.at_level('WARNING'):
        cfg = create_from_parent(parent, tmp_path, 'GCaMP')
    assert cfg.config['red_fname'] == str(other)
    assert 'does not end in _Ch<i>' in caplog.text
    p = preprocessing_class(cfg)
    with pytest.raises(BackgroundSubtractionError, match='does not end in _Ch<i>.*background_fname_red'):
        p._single_channel_raw_index()
    with pytest.raises(BackgroundSubtractionError, match='do_background_subtraction'):
        p.find_background_files_from_raw_data_path(force_search=True)
    assert p.background_fname_red is None


@pytest.mark.parametrize('suffix', ['_Ch0-BH', '_Ch0-behaviour'])
def test_string_behavior_folder_excluded(tmp_path, suffix):
    """'Ch0' is also in the behavior folder name (..._Ch0-BH, ..._Ch0-behaviour), which is not a candidate"""
    parent = make_raw_folder(tmp_path, channels=(0, 1))
    add_behavior_folder(parent, name_suffix=suffix)
    cfg = create_from_parent(parent, tmp_path, 'Ch0')
    assert cfg.config['red_fname'] == str(parent / f'{DATASET_NAME}_Ch0')
    # Even a string only in the behavior folder name never selects it
    with pytest.raises(ValueError, match='matches none'):
        create_from_parent(parent, tmp_path, suffix.strip('_Ch0-'))


def test_string_no_match(tmp_path):
    parent = make_raw_folder(tmp_path, channels=(0, 1))
    with pytest.raises(ValueError, match='matches none') as e:
        create_from_parent(parent, tmp_path, 'Ch2')
    # The candidates are listed
    assert f'{DATASET_NAME}_Ch0' in str(e.value) and f'{DATASET_NAME}_Ch1' in str(e.value)
    assert projects_created(tmp_path) == []


def test_string_multiple_matches(tmp_path):
    parent = make_raw_folder(tmp_path, channels=(0, 1))
    with pytest.raises(ValueError, match='more than one') as e:
        create_from_parent(parent, tmp_path, 'worm1')
    assert f'{DATASET_NAME}_Ch0' in str(e.value) and f'{DATASET_NAME}_Ch1' in str(e.value)
    assert projects_created(tmp_path) == []


def test_string_multiple_matches_mixed_ndtiff_and_btf(tmp_path):
    """NDTiff and bigtiff folders are both candidates: no format is preferred silently"""
    parent = make_raw_folder(tmp_path, channels=(0,))
    btf_folder = parent / f'{DATASET_NAME}_Ch0_old'
    btf_folder.mkdir()
    (btf_folder / f'{btf_folder.name}bigtiff.btf').write_bytes(b'')
    with pytest.raises(ValueError, match='more than one'):
        create_from_parent(parent, tmp_path, 'Ch0')
    cfg = create_from_parent(parent, tmp_path, 'Ch0_old')
    assert cfg.config['red_bigtiff_fname'] == str(btf_folder / f'{btf_folder.name}bigtiff.btf')


@pytest.mark.parametrize('suffix', ['bigtiff.btf', '_bigtiff.btf'])
def test_mixed_formats_only_rejected_in_selected_folder(tmp_path, suffix):
    parent = make_raw_folder(tmp_path)
    ch0 = parent / f'{DATASET_NAME}_Ch0'
    btf = ch0 / f'{ch0.name}{suffix}'
    btf.touch()
    cfg = create_from_parent(parent, tmp_path, 'Ch1')
    assert cfg.get_raw_data_fname(True) == (parent / f'{DATASET_NAME}_Ch1', False)
    with pytest.raises(ValueError, match='NDTiff and BigTIFF') as exc:
        create_from_parent(parent, tmp_path, 'Ch0')
    assert btf.name in str(exc.value)


def test_duplicate_bigtiffs_only_rejected_in_selected_folder(tmp_path):
    parent = make_raw_folder(tmp_path, channels=(1,))
    ch0 = parent / f'{DATASET_NAME}_Ch0'
    ch0.mkdir()
    variants = [ch0 / f'{ch0.name}{suffix}' for suffix in ('bigtiff.btf', '_bigtiff.btf')]
    for path in variants:
        path.touch()

    cfg = create_from_parent(parent, tmp_path, 'Ch1')
    assert cfg.get_raw_data_fname(True) == (parent / f'{DATASET_NAME}_Ch1', False)
    with pytest.raises(ValueError, match='more than one raw bigtiff') as e:
        create_from_parent(parent, tmp_path, 'Ch0')
    assert all(path.name in str(e.value) for path in variants)


@pytest.mark.parametrize('btf_behavior', [False, True])
def test_string_no_channel_folders(tmp_path, btf_behavior):
    parent = make_raw_folder(tmp_path, channels=())
    add_behavior_folder(parent, ndtiff=not btf_behavior)
    with pytest.raises(FileNotFoundError, match='no raw fluorescence channel folder') as e:
        create_from_parent(parent, tmp_path, 'Ch0')
    # All subfolders are listed, to help find the problem
    assert f'{DATASET_NAME}_Ch0-BH' in str(e.value)
    assert projects_created(tmp_path) == []


def test_string_with_only_one_channel_folder(tmp_path):
    parent = make_raw_folder(tmp_path, channels=(1,))
    cfg = create_from_parent(parent, tmp_path, 'Ch1')
    assert cfg.config['red_fname'] == str(parent / f'{DATASET_NAME}_Ch1')
    with pytest.raises(ValueError, match='matches none'):
        create_from_parent(parent, tmp_path, 'Ch0')


# Raw filenames passed directly (no parent_data_folder)


def direct_btf_config(tmp_path, single_channel_folder, stage_position=True):
    parent = make_btf_raw_folder(tmp_path, stage_position=stage_position)
    btf = {c: str(parent / f'{DATASET_NAME}_Ch{c}' / f'{DATASET_NAME}_Ch{c}bigtiff.btf') for c in (0, 1)}
    config = make_config(None, tmp_path, single_channel_folder=single_channel_folder)
    config['red_bigtiff_fname'], config['green_bigtiff_fname'] = btf[0], btf[1]
    return config, parent, btf


def test_direct_bigtiffs_cannot_share_output_name(tmp_path):
    config, _, btf = direct_btf_config(tmp_path, None)
    for channel, file in zip(('red', 'green'), btf.values()):
        src = Path(file)
        config[f'{channel}_bigtiff_fname'] = str(src.rename(src.with_name('recording.btf')))
    with pytest.raises(ValueError, match='same preprocessed.*recording'):
        build_project_structure_from_config(config)
    assert projects_created(tmp_path) == []


@pytest.mark.parametrize('channel', [0, 1])
def test_sole_direct_bigtiff_keeps_format_for_both_channels(tmp_path, channel):
    config, parent, btf = direct_btf_config(tmp_path, None)
    config.pop('red_bigtiff_fname' if channel else 'green_bigtiff_fname')
    cfg = ModularProjectConfig(str(build_project_structure_from_config(config)))
    assert cfg.is_single_channel
    assert cfg.get_raw_data_fname(True) == cfg.get_raw_data_fname(False) == (Path(btf[channel]), True)
    assert cfg.get_folder_for_all_channels() == parent


@pytest.mark.parametrize('channel', [0, 1])
def test_string_with_direct_raw_filenames_creates_project(tmp_path, channel):
    config, parent, btf = direct_btf_config(tmp_path, f'Ch{channel}')
    cfg = ModularProjectConfig(str(build_project_structure_from_config(config)))
    assert cfg.is_single_channel
    assert cfg.config['red_bigtiff_fname'] == btf[channel]
    assert cfg.config['green_bigtiff_fname'] == btf[channel]
    assert cfg.single_channel_folder == f'Ch{channel}'
    assert cfg.get_folder_for_all_channels() == parent
    # The stage position is found in the recording folder (derived from the selected file)
    beh_folder = Path(cfg.get_behavior_config().absolute_subfolder)
    assert (beh_folder / f'{DATASET_NAME}-TablePosRecord.txt').exists()
    assert preprocessing_class(cfg)._single_channel_raw_index() == channel


@pytest.mark.parametrize('direct_bigtiffs', [True, False])
def test_optional_direct_bigtiffs_on_command_line(tmp_path, direct_bigtiffs):
    if direct_bigtiffs:
        config, _, btf = direct_btf_config(tmp_path, 'Ch1')
        args = [f'red_bigtiff_fname={btf[0]}', f'green_bigtiff_fname={btf[1]}']
        expected = (Path(btf[1]), True)
    else:
        parent = make_raw_folder(tmp_path)
        config = make_config(parent, tmp_path)
        args = [f'parent_data_folder={parent}']
        expected = (parent / f'{DATASET_NAME}_Ch1', False)
    script = Path(wbfm.__file__).parent / 'scripts' / '0a-create_new_project.py'
    subprocess.run([sys.executable, str(script), 'with', *args, f"project_dir={config['project_dir']}",
                    'dataset_params.single_channel_folder=Ch1'], cwd=tmp_path, check=True)
    project_dir, = projects_created(tmp_path)
    cfg = ModularProjectConfig(str(project_dir / 'project_config.yaml'))
    assert cfg.single_channel_folder == 'Ch1'
    assert cfg.get_raw_data_fname(True) == cfg.get_raw_data_fname(False) == expected
    if not direct_bigtiffs:
        assert 'red_bigtiff_fname' not in cfg.config and 'green_bigtiff_fname' not in cfg.config


@pytest.mark.parametrize('is_directory', [False, True])
@pytest.mark.parametrize('selector,sole', [('Ch1', False), (None, True), (None, False)])
def test_selected_direct_bigtiff_must_be_a_file(tmp_path, is_directory, selector, sole):
    config, _, btf = direct_btf_config(tmp_path, selector)
    if sole:
        config.pop('red_bigtiff_fname')
    selected = Path(btf[1]).with_name('missing_Ch1bigtiff.btf')
    if is_directory:
        selected.mkdir()
    config['green_bigtiff_fname'] = str(selected)
    with pytest.raises(FileNotFoundError) as e:
        build_project_structure_from_config(config)
    assert str(selected) in str(e.value)
    assert projects_created(tmp_path) == []


@pytest.mark.parametrize('sole', [True, False])
def test_direct_behavior_bigtiff_without_selector_rejected(tmp_path, sole):
    config, parent, _ = direct_btf_config(tmp_path, None)
    if sole:
        config.pop('red_bigtiff_fname')
    config['green_bigtiff_fname'] = str(next(parent.glob('*_Ch0-BH/*.btf')))
    with pytest.raises(ValueError, match='behavior.*Ch0-BH'):
        build_project_structure_from_config(config)
    assert projects_created(tmp_path) == []


def test_direct_raw_filenames_selector(tmp_path):
    _, parent, btf = direct_btf_config(tmp_path, 'Ch1')
    assert _select_single_channel_by_name(None, 'Ch1', btf[1], btf[0]) == (btf[1], btf[1], True)
    assert _select_single_channel_by_name(None, 'Ch0', btf[1], btf[0]) == (btf[0], btf[0], True)
    with pytest.raises(ValueError, match='exactly one'):
        _select_single_channel_by_name(None, 'worm1', btf[1], btf[0])
    with pytest.raises(ValueError, match='exactly one'):
        _select_single_channel_by_name(None, 'Ch2', btf[1], btf[0])
    # A behavior folder is never a candidate
    bh = str(parent / f'{DATASET_NAME}_Ch0-BH' / f'{DATASET_NAME}_Ch0-BHbigtiff.btf')
    with pytest.raises(ValueError, match='exactly one'):
        _select_single_channel_by_name(None, 'BH', btf[1], bh)


def test_direct_relative_raw_filenames_rejected(tmp_path, monkeypatch):
    config, parent, btf = direct_btf_config(tmp_path, 'Ch1')
    monkeypatch.chdir(parent)
    config['red_bigtiff_fname'] = str(Path(btf[0]).relative_to(parent))
    config['green_bigtiff_fname'] = str(Path(btf[1]).relative_to(parent))
    with pytest.raises(ValueError, match='must be absolute'):
        build_project_structure_from_config(config)


# Existing projects


@pytest.mark.parametrize('dataset_params, expected', [
    ({'single_channel': True}, True), ({'single_channel': False}, False), ({'single_channel_folder': 'Ch1'}, True),
    ({'single_channel_folder': None}, False), ({}, False),
    ({'single_channel_folder': None, 'single_channel': True}, True),
])
def test_existing_projects_load(tmp_path, dataset_params, expected):
    """Old projects (bool single_channel), new ones (single_channel_folder) and missing keys load with a bool flag"""
    cfg, _ = create(tmp_path, channels=(0, 1))
    for key in ('single_channel', 'single_channel_folder'):
        cfg.config['dataset_params'].pop(key, None)
    cfg.config['dataset_params'].update(dataset_params)
    cfg.update_self_on_disk()
    reloaded = ModularProjectConfig(str(cfg.absolute_self_path))
    assert reloaded.is_single_channel is expected
    assert reloaded.single_channel_folder == dataset_params.get('single_channel_folder', None)


@pytest.mark.parametrize('dataset_params, error', [
    ({'single_channel': 'yes'}, TypeError), ({'single_channel_folder': True}, TypeError),
    ({'single_channel_folder': 'Ch1', 'single_channel': False}, ValueError),
])
def test_existing_projects_with_wrong_values_raise(tmp_path, dataset_params, error):
    cfg, _ = create(tmp_path, channels=(0, 1))
    cfg.config['dataset_params'].update(dataset_params)
    with pytest.raises(error):
        _ = cfg.is_single_channel
