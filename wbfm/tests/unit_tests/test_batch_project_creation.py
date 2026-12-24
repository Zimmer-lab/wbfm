"""Batch project discovery and error reporting, without running any cluster jobs."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / 'scripts/cluster/create_multiple_projects_from_data_parent_folder.sh'
SINGLE = SCRIPT.parents[1] / '0a-create_new_project.py'


@pytest.fixture
def batch(tmp_path, monkeypatch):
    source = tmp_path / 'worms'
    source.mkdir()
    (source / 'animal_notes.txt').touch()
    (source / 'other/worm_nested').mkdir(parents=True)
    python = tmp_path / 'python'
    python.write_text('#!/bin/bash\nprintf "%s\\n" "$@" >> "$LOG"\nexit "${STATUS:-0}"\n')
    python.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    log = tmp_path / 'arguments'
    monkeypatch.setenv('LOG', str(log))
    command = ['bash', str(SCRIPT), '-t', str(source), '-p', str(tmp_path / 'new projects'), '-b', 'False']
    return source, command, log


def test_batch_dispatches_only_immediate_recording_directories(batch):
    source, command, log = batch
    for name in ('worm 1', 'animal2'):
        (source / name).mkdir()
    subprocess.run(command, check=True)
    args = log.read_text().splitlines()
    names = sorted(arg for arg in args if arg.startswith('experimenter='))
    assert names == ['experimenter=animal2', 'experimenter=worm 1']
    assert f'parent_data_folder={source / "worm 1"}' in args
    assert args.count(f'project_dir={source.parent / "new projects"}') == 2


def test_batch_reports_no_recordings(batch):
    _, command, log = batch
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0 and 'No recording folders' in result.stderr
    assert not log.exists()


def test_foreground_batch_stops_at_first_error(batch, monkeypatch):
    source, command, log = batch
    (source / 'worm1').mkdir()
    (source / 'worm2').mkdir()
    monkeypatch.setenv('STATUS', '1')
    assert subprocess.run(command).returncode != 0
    assert log.read_text().splitlines().count('with') == 1


@pytest.mark.parametrize('batch_mode', [False, True], ids=['single', 'batch'])
def test_creation_preset(tmp_path, monkeypatch, batch_mode):
    """Run both documented commands against the same kind of synthetic recording."""
    from wbfm.tests.unit_tests.test_single_channel_creation import make_raw_folder
    from wbfm.utils.external.utils_yaml import load_config

    recording = make_raw_folder(tmp_path)
    projects = tmp_path / 'projects'
    if batch_mode:
        monkeypatch.setenv('PATH', str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH'])
        command = ['bash', str(SCRIPT), '-t', str(recording.parent), '-p', str(projects)]
    else:
        command = [sys.executable, str(SINGLE), 'with', f'parent_data_folder={recording}', f'project_dir={projects}']

    # Even the default background batch must fail before dispatching any projects.
    result = subprocess.run([*command, 'preset=typo'], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0
    assert "preset 'typo'" in result.stderr and 'Valid presets: immobilized, immobilized_reference' in result.stderr
    assert not projects.exists()

    if batch_mode:
        command.extend(['-b', 'False'])
    subprocess.run([*command, 'preset=immobilized_reference'], check=True, cwd=tmp_path)
    project, = projects.iterdir()
    expected = SINGLE.parents[1] / 'alternative_project_defaults/immobilized_reference/segment_config.yaml'
    assert (project / '1-segmentation/segment_config.yaml').read_bytes() == expected.read_bytes()
    assert 'preset' not in load_config(project / 'project_config.yaml')


def test_preset_rejects_custom_segmentation_path(tmp_path):
    from wbfm.pipeline.project_initialization import build_project_structure

    updates = dict(project_dir=str(tmp_path), preset='immobilized_reference',
                   subfolder_configs=dict(segmentation='other/segment_config.yaml'))
    with pytest.raises(ValueError, match='subfolder_configs.segmentation'):
        build_project_structure(updates)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('args, message', [
    (['preset=None'], 'Valid presets'),
    (['preset=immobilized', 'preset=immobilized_reference'], 'only one preset'),
])
def test_ambiguous_preset_on_command_line(tmp_path, args, message):
    result = subprocess.run([sys.executable, str(SINGLE), 'with', *args], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0 and message in result.stderr


def test_failed_preset_copy_keeps_project_out_of_batch(tmp_path, monkeypatch):
    from wbfm.pipeline import project_initialization as init
    copyfile = init.shutil.copyfile

    def fail_preset_copy(src, dst, **kwargs):
        if Path(src).parent.name == 'immobilized_reference':
            raise OSError('preset copy failed')
        return copyfile(src, dst, **kwargs)

    monkeypatch.setattr(init.shutil, 'copyfile', fail_preset_copy)
    with pytest.raises(OSError, match='preset copy failed'):
        init.build_project_structure(dict(project_dir=str(tmp_path), preset='immobilized_reference'))
    assert not list(tmp_path.glob('*/project_config.yaml'))
    assert list(tmp_path.glob('*/project_config.incomplete.yaml'))


def test_batch_skips_folders_of_single_channels(batch):
    source, command, log = batch
    channels = ['2026_worm3_Ch0', '2026_worm3_Ch1', '2026_worm3_Ch0-BH', '2026_worm3_BH']
    for name in channels:
        (source / name).mkdir()
    # -t is one recording and not the folder with the recordings
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 1 and not log.exists()
    assert 'looks like one recording' in result.stderr and f'-t {source.parent}\n' in result.stderr

    (source / 'worm1_Ch0_and_more').mkdir()
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    assert all(name in result.stderr for name in channels)
    names = [arg for arg in log.read_text().splitlines() if arg.startswith('experimenter=')]
    assert names == ['experimenter=worm1_Ch0_and_more']
