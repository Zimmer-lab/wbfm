"""Batch project discovery and error reporting, without running any cluster jobs."""
import os
from pathlib import Path
import subprocess

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / 'scripts/cluster/create_multiple_projects_from_data_parent_folder.sh'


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
