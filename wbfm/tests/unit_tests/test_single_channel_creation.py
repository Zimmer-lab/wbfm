"""
Step 0a (project creation) for single-channel recordings, using synthetic raw folder layouts in tmp_path

See docs/single_channel_design.md
"""
import copy
from pathlib import Path

import pytest

import wbfm
import wbfm.pipeline.project_initialization as project_initialization
from wbfm.pipeline.project_initialization import build_project_structure_from_config, _resolve_single_channel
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
