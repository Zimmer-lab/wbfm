"""
Step 0a (project creation) for single-channel recordings, using synthetic raw folder layouts in tmp_path

See docs/single_channel_design.md
"""
import copy
from pathlib import Path

import pytest

import wbfm
import wbfm.pipeline.project_initialization as project_initialization
from wbfm.pipeline.project_initialization import build_project_structure_from_config, _resolve_single_channel, \
    _select_single_channel_by_name
from wbfm.utils.general.preprocessing.utils_preprocessing import PreprocessingSettings
from wbfm.utils.general.utils_filenames import parse_single_channel_setting, generate_output_data_names
from wbfm.utils.external.custom_errors import IncompleteConfigFileError
from wbfm.utils.external.utils_yaml import load_config
from wbfm.utils.projects.project_config_classes import ModularProjectConfig

DATASET_NAME = '2026-01-01_12-00_testworm_worm1'
WORKTREE_DEFAULTS = str(Path(wbfm.__file__).parent / 'new_project_defaults')


@pytest.fixture(autouse=True)
def use_local_project_defaults(monkeypatch):
    # By default the template is taken from the pip-installed package, which may be another checkout
    monkeypatch.setattr(project_initialization, 'get_location_of_new_project_defaults', lambda: WORKTREE_DEFAULTS)


def make_raw_folder(tmp_path, channels=(0, 1), raw_config_in_parent=True, raw_config_in_channel=False):
    """Synthetic raw data folder: one ndtiff folder per channel (only NDTiff.index is needed for discovery)"""
    parent = tmp_path / 'raw' / DATASET_NAME
    parent.mkdir(parents=True)
    raw_config = (
        "num_z_planes: 24\nflyback_saved: True\nnum_flyback_planes_discarded: 2\nz_step_size: 1.5\nexposure_time: 12\n"
    )
    for c in channels:
        ch_folder = parent / f'{DATASET_NAME}_Ch{c}'
        ch_folder.mkdir()
        (ch_folder / 'NDTiff.index').write_bytes(b'')
        if raw_config_in_channel:
            (ch_folder / 'config.yaml').write_text(raw_config)
    if raw_config_in_parent:
        (parent / 'config.yaml').write_text(raw_config)
    return parent


def make_config(parent, tmp_path, single_channel=None):
    config = copy.deepcopy(load_config(Path(WORKTREE_DEFAULTS) / 'project_config.yaml'))
    config['parent_data_folder'] = str(parent)
    project_dir = tmp_path / 'projects'
    project_dir.mkdir(exist_ok=True)
    config['project_dir'] = str(project_dir)
    config['experimenter'] = 'test'
    if single_channel is not None:
        config['dataset_params']['single_channel'] = single_channel
    return config


def create(tmp_path, **kwargs):
    single_channel = kwargs.pop('single_channel', None)
    parent = make_raw_folder(tmp_path, **kwargs)
    config = make_config(parent, tmp_path, single_channel=single_channel)
    project_fname = build_project_structure_from_config(config)
    return ModularProjectConfig(str(project_fname)), parent


# Pure logic


def test_resolve_two_channels_unchanged():
    assert _resolve_single_channel('g', 'r', False) == ('g', 'r', False)


def test_resolve_only_red():
    assert _resolve_single_channel(None, 'r', False) == ('r', 'r', True)


def test_resolve_only_green():
    assert _resolve_single_channel('g', None, False) == ('g', 'g', True)


def test_resolve_requested_uses_ch0():
    assert _resolve_single_channel('g', 'r', True) == ('r', 'r', True)


def test_resolve_nothing_found():
    assert _resolve_single_channel(None, None, False) == (None, None, False)


# Full project creation


def test_two_channel_project_unchanged(tmp_path):
    cfg, parent = create(tmp_path, channels=(0, 1))
    assert not cfg.is_single_channel
    assert cfg.config['red_fname'] == str(parent / f'{DATASET_NAME}_Ch0')
    assert cfg.config['green_fname'] == str(parent / f'{DATASET_NAME}_Ch1')
    assert cfg.config['dataset_params']['single_channel'] is False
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


def test_single_channel_requested_with_both_channels_uses_ch0(tmp_path):
    cfg, parent = create(tmp_path, channels=(0, 1), single_channel=True)
    expected = str(parent / f'{DATASET_NAME}_Ch0')
    assert cfg.is_single_channel
    assert cfg.config['red_fname'] == expected
    assert cfg.config['green_fname'] == expected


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


# Choosing the channel by name: dataset_params.single_channel is a string


@pytest.mark.parametrize('value, expected', [
    (False, (False, None)), (True, (True, None)), (None, (False, None)), (0, (False, None)), (1, (True, None)),
    ('', (False, None)), ('false', (False, None)), ('False', (False, None)), ('True', (True, None)),
    ('Ch1', (True, 'Ch1')), (' Ch0 ', (True, 'Ch0')), ('worm1_Ch1', (True, 'worm1_Ch1')),
])
def test_parse_single_channel_setting(value, expected):
    assert parse_single_channel_setting(value) == expected


def add_behavior_folder(parent, ndtiff=True):
    """Behavior folder like the real ones (..._Ch0-BH), which must never be chosen as a fluorescence channel"""
    bh = parent / f'{DATASET_NAME}_Ch0-BH'
    bh.mkdir()
    if ndtiff:
        (bh / 'NDTiff.index').write_bytes(b'')
    else:
        (bh / f'{bh.name}bigtiff.btf').write_bytes(b'')
    return bh


def make_btf_raw_folder(tmp_path, channels=(0, 1), underscore=False, behavior=True):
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
    (parent / 'config.yaml').write_text(
        "num_z_planes: 24\nflyback_saved: True\nnum_flyback_planes_discarded: 2\nz_step_size: 1.5\nexposure_time: 12\n")
    return parent


def create_from_parent(parent, tmp_path, single_channel):
    config = make_config(parent, tmp_path, single_channel=single_channel)
    return ModularProjectConfig(str(build_project_structure_from_config(config)))


def preprocessing_class(cfg):
    p = PreprocessingSettings.load_from_yaml(cfg.get_preprocessing_config_filename())
    p.cfg_preprocessing = cfg.get_preprocessing_config()
    p.cfg_project = cfg
    return p


@pytest.mark.parametrize('channel', [0, 1])
def test_string_selects_channel_ndtiff(tmp_path, channel):
    parent = make_raw_folder(tmp_path, channels=(0, 1))
    add_behavior_folder(parent)
    cfg = create_from_parent(parent, tmp_path, f'Ch{channel}')
    expected = str(parent / f'{DATASET_NAME}_Ch{channel}')
    assert cfg.is_single_channel is True
    assert cfg.config['red_fname'] == expected
    assert cfg.config['green_fname'] == expected
    # The choice is kept in the project config, also on disk
    assert cfg.config['dataset_params']['single_channel'] == f'Ch{channel}'
    assert load_config(cfg.absolute_self_path)['dataset_params']['single_channel'] == f'Ch{channel}'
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
    assert cfg.config['dataset_params']['single_channel'] == f'Ch{channel}'
    assert cfg.get_raw_data_fname(red_not_green=True) == (Path(expected), True)
    assert cfg.get_folder_for_all_channels() == parent
    assert preprocessing_class(cfg)._single_channel_raw_index() == channel


def test_string_any_distinguishing_substring(tmp_path):
    parent = make_raw_folder(tmp_path, channels=(0, 1))
    cfg = create_from_parent(parent, tmp_path, 'worm1_Ch1')
    assert cfg.config['red_fname'] == str(parent / f'{DATASET_NAME}_Ch1')
    assert cfg.config['dataset_params']['single_channel'] == 'worm1_Ch1'


def test_string_selects_folder_without_channel_suffix(tmp_path, caplog):
    """Any NDTiff folder can be chosen; the background lookup then can't infer Ch0 / Ch1, which is logged"""
    parent = make_raw_folder(tmp_path, channels=(0, 1))
    other = parent / f'{DATASET_NAME}_GCaMP'
    other.mkdir()
    (other / 'NDTiff.index').write_bytes(b'')
    with caplog.at_level('WARNING'):
        cfg = create_from_parent(parent, tmp_path, 'GCaMP')
    assert cfg.config['red_fname'] == str(other)
    assert 'does not end in _Ch0 or _Ch1' in caplog.text
    assert preprocessing_class(cfg)._single_channel_raw_index() == 0


def test_string_behavior_folder_excluded(tmp_path):
    """'Ch0' is also in the behavior folder name (..._Ch0-BH), which is not a candidate"""
    parent = make_raw_folder(tmp_path, channels=(0, 1))
    add_behavior_folder(parent)
    cfg = create_from_parent(parent, tmp_path, 'Ch0')
    assert cfg.config['red_fname'] == str(parent / f'{DATASET_NAME}_Ch0')
    # Even a string only in the behavior folder name never selects it
    with pytest.raises(ValueError, match='matches none'):
        create_from_parent(parent, tmp_path, 'BH')


def test_string_no_match(tmp_path):
    parent = make_raw_folder(tmp_path, channels=(0, 1))
    with pytest.raises(ValueError, match='matches none') as e:
        create_from_parent(parent, tmp_path, 'Ch2')
    # The candidates are listed
    assert f'{DATASET_NAME}_Ch0' in str(e.value) and f'{DATASET_NAME}_Ch1' in str(e.value)
    # No project was created
    assert list((tmp_path / 'projects').iterdir()) == []


def test_string_multiple_matches(tmp_path):
    parent = make_raw_folder(tmp_path, channels=(0, 1))
    with pytest.raises(ValueError, match='more than one') as e:
        create_from_parent(parent, tmp_path, 'worm1')
    assert f'{DATASET_NAME}_Ch0' in str(e.value) and f'{DATASET_NAME}_Ch1' in str(e.value)


@pytest.mark.parametrize('btf_behavior', [False, True])
def test_string_no_channel_folders(tmp_path, btf_behavior):
    parent = make_raw_folder(tmp_path, channels=())
    add_behavior_folder(parent, ndtiff=not btf_behavior)
    with pytest.raises(FileNotFoundError, match='no raw fluorescence channel folder') as e:
        create_from_parent(parent, tmp_path, 'Ch0')
    # All subfolders are listed, to help find the problem
    assert f'{DATASET_NAME}_Ch0-BH' in str(e.value)


def test_string_with_only_one_channel_folder(tmp_path):
    parent = make_raw_folder(tmp_path, channels=(1,))
    cfg = create_from_parent(parent, tmp_path, 'Ch1')
    assert cfg.config['red_fname'] == str(parent / f'{DATASET_NAME}_Ch1')
    with pytest.raises(ValueError, match='matches none'):
        create_from_parent(parent, tmp_path, 'Ch0')


def test_string_with_direct_raw_filenames(tmp_path):
    parent = make_btf_raw_folder(tmp_path)
    btf = {c: str(parent / f'{DATASET_NAME}_Ch{c}' / f'{DATASET_NAME}_Ch{c}bigtiff.btf') for c in (0, 1)}
    assert _select_single_channel_by_name(None, 'Ch1', btf[1], btf[0]) == (btf[1], btf[1], True)
    assert _select_single_channel_by_name(None, 'Ch0', btf[1], btf[0]) == (btf[0], btf[0], True)
    with pytest.raises(ValueError, match='exactly one'):
        _select_single_channel_by_name(None, 'worm1', btf[1], btf[0])
    with pytest.raises(ValueError, match='exactly one'):
        _select_single_channel_by_name(None, 'Ch2', btf[1], btf[0])


@pytest.mark.parametrize('single_channel', [True, 'true', 'True'])
def test_true_still_uses_ch0(tmp_path, single_channel):
    parent = make_raw_folder(tmp_path, channels=(0, 1))
    add_behavior_folder(parent)
    cfg = create_from_parent(parent, tmp_path, single_channel)
    assert cfg.is_single_channel
    assert cfg.config['red_fname'] == str(parent / f'{DATASET_NAME}_Ch0')
    assert cfg.config['green_fname'] == str(parent / f'{DATASET_NAME}_Ch0')
    assert cfg.config['dataset_params']['single_channel'] is True


@pytest.mark.parametrize('single_channel', [False, 'false', ''])
def test_false_still_two_channels(tmp_path, single_channel):
    parent = make_raw_folder(tmp_path, channels=(0, 1))
    add_behavior_folder(parent)
    cfg = create_from_parent(parent, tmp_path, single_channel)
    assert not cfg.is_single_channel
    assert cfg.config['red_fname'] == str(parent / f'{DATASET_NAME}_Ch0')
    assert cfg.config['green_fname'] == str(parent / f'{DATASET_NAME}_Ch1')


def test_btf_true_and_false_unchanged(tmp_path):
    parent = make_btf_raw_folder(tmp_path)
    cfg = create_from_parent(parent, tmp_path, False)
    assert not cfg.is_single_channel
    assert cfg.config['red_bigtiff_fname'].endswith('_Ch0bigtiff.btf')
    assert cfg.config['green_bigtiff_fname'].endswith('_Ch1bigtiff.btf')
    cfg = create_from_parent(parent, tmp_path, True)
    assert cfg.is_single_channel
    assert cfg.config['red_bigtiff_fname'] == cfg.config['green_bigtiff_fname']
    assert cfg.config['red_bigtiff_fname'].endswith('_Ch0bigtiff.btf')


@pytest.mark.parametrize('value, expected', [(True, True), (False, False), ('Ch1', True), ('', False), (None, False)])
def test_existing_projects_load(tmp_path, value, expected):
    """Projects with a bool (or a string, or a missing value) in project_config.yaml load with a bool flag"""
    cfg, _ = create(tmp_path, channels=(0, 1))
    cfg.config['dataset_params']['single_channel'] = value
    cfg.update_self_on_disk()
    reloaded = ModularProjectConfig(str(cfg.absolute_self_path))
    assert reloaded.is_single_channel is expected
    del reloaded.config['dataset_params']['single_channel']
    assert reloaded.is_single_channel is False
