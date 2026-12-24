"""The script that checks if everything is ready to run the pipeline, with stand-ins for SLURM and the GPU"""
import os
from pathlib import Path

import pytest

pytest.importorskip('snakemake')
from wbfm.scripts import check_installation
from wbfm.utils.external.utils_yaml import load_config
from wbfm.utils.general import utils_hardcoded

DEFAULTS = Path(utils_hardcoded.__file__).parents[2] / 'new_project_defaults/snakemake/cluster_config.yaml'


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    """All networks exist, and sbatch rejects jobs whose options contain a text in the file "reject" """
    networks = tmp_path / 'networks'
    (networks / 'Students_and_Lukas_3d_zarr').mkdir(parents=True)
    for name in ('global.ckpt', 'adjacent.ckpt', 'Students_and_Lukas_3d_zarr/config.json'):
        (networks / name).write_text('network')
    config = tmp_path / 'config.yaml'
    config.write_text(f'''
segmentation_paths: {{model_parent_folder: "{networks}", model_name: students_and_lukas_3d_zarr}}
tracking_paths: {{model_parent_folder: "{networks}", global_tracking_model_name: global.ckpt,
                 tracklet_model_name: adjacent.ckpt}}
''')
    monkeypatch.setenv('WBFM_CONFIG_PATH', str(config))
    for name in ('WBFM_NEW_PROJECT_DEFAULTS', 'SBATCH_PARTITION', 'SBATCH_ACCOUNT', 'SBATCH_TIMELIMIT'):
        monkeypatch.delenv(name, raising=False)
    commands = tmp_path / 'commands'
    commands.mkdir()
    (commands / 'sbatch').write_text(f'''#!/bin/bash
echo "$@" >> "{tmp_path}/sbatch.log"
if [ -f "{tmp_path}/reject" ] && [[ "$*" == *"$(cat "{tmp_path}/reject")"* ]]; then
    echo "sbatch: error: invalid option" >&2; exit 1
fi
''')
    (commands / 'sacct').write_text('#!/bin/bash\n')
    for command in commands.iterdir():
        command.chmod(0o755)
    monkeypatch.setenv('PATH', str(commands) + os.pathsep + os.environ['PATH'])
    return tmp_path


def test_everything_is_ready(cluster, capsys, monkeypatch):
    assert check_installation.main([]) == 0
    output = capsys.readouterr().out
    assert 'PROBLEM' not in output and 'No problems found' in output
    for rule in check_installation.RULES_FOR_TRACES:
        assert f'accepts the step {rule}\n' in output
    assert 'dlc_analyze_videos' not in output and 'barlow_embedding' not in output
    # No job is started, and equal settings are only checked once
    jobs = (cluster / 'sbatch.log').read_text().splitlines()
    assert len(jobs) == len(set(jobs)) < len(check_installation.RULES_FOR_TRACES)
    assert all('--test-only' in job for job in jobs)
    # The next step
    assert "srun --job-name=wbfm_check --time=0-0:10:00 --cpus-per-task=2 --mem=16G --gres=gpu:1 " \
           "'--constraint=l40s|a30|t4|l4' python -m wbfm.scripts.check_installation --gpu" in output

    monkeypatch.setattr(check_installation, 'SCRIPTS_FOR_BARLOW', ())  # Need a package that may not be installed
    assert check_installation.main(['--barlow', '--behavior']) == 0
    output = capsys.readouterr().out
    # All rules that have settings
    assert all(f'accepts the step {rule}\n' in output for rule in load_config(DEFAULTS) if rule != '__default__')
    assert 'gpu_steps' not in output


def test_step_that_slurm_does_not_accept(cluster, capsys):
    (cluster / 'reject').write_text('localtmp')
    assert check_installation.main([]) == 1
    output = capsys.readouterr().out
    assert 'does not accept the step segmentation: sbatch: error: invalid option (' in output
    assert '--gres=localtmp:100' in output and 'accepts the step tracking\n' in output


def test_settings_of_the_site_or_of_a_project(cluster, capsys, monkeypatch):
    for folder, partition in [('site', 'site_partition'), ('project', 'project_partition')]:
        (cluster / folder / 'snakemake').mkdir(parents=True)
        (cluster / folder / 'snakemake/cluster_config.yaml').write_text(
            f'__default__:\n    slurm_partition: {partition}\n    time: 0-1:00:00\n    gres: ""\n')
    monkeypatch.setenv('WBFM_NEW_PROJECT_DEFAULTS', str(cluster / 'site'))
    assert check_installation.main([]) == 0
    assert '--partition=site_partition' in (cluster / 'sbatch.log').read_text()
    assert check_installation.main(['--project', str(cluster / 'project')]) == 0
    assert '--partition=project_partition' in (cluster / 'sbatch.log').read_text()
    # sbatch uses these variables, but srun does not
    capsys.readouterr()
    monkeypatch.setenv('SBATCH_PARTITION', 'not_used')
    monkeypatch.setenv('SBATCH_ACCOUNT', 'lab')
    check_installation.main([])
    assert 'srun' in capsys.readouterr().out.split('--partition=site_partition --account=lab python')[0]


def test_missing_networks_and_wrong_version(cluster, capsys, monkeypatch):
    (cluster / 'networks/adjacent.ckpt').unlink()
    versions = {'snakemake': '8.1.0', 'pulp': '2.7.0'}
    monkeypatch.setattr(check_installation.metadata, 'version', versions.get)
    assert check_installation.main([]) == 1
    output = capsys.readouterr().out
    assert '2 problem(s) found' in output
    assert 'snakemake: 8.1.0 is installed, but the pipeline needs 7.32' in output
    assert 'adjacent.ckpt' in output and str(cluster / 'config.yaml') in output


def test_slurm_problems_that_are_not_about_a_step(cluster, capsys, monkeypatch):
    # No accounting: the pipeline would think that all jobs failed
    (cluster / 'commands/sacct').write_text('#!/bin/bash\necho "Slurm accounting storage is disabled" >&2; exit 1\n')
    # The job that controls the pipeline
    (cluster / 'reject').write_text('--time 3-00:00:00')
    assert check_installation.main([]) == 1
    output = capsys.readouterr().out
    assert '2 problem(s) found' in output and 'accounting storage is disabled' in output
    assert 'does not accept the job that controls the pipeline' in output and 'SBATCH_TIMELIMIT' in output
    monkeypatch.setenv('SBATCH_TIMELIMIT', '1-00:00:00')
    check_installation.main([])
    assert '1 problem(s) found' in capsys.readouterr().out

    # Old or wrong project
    (cluster / 'project/snakemake').mkdir(parents=True)
    (cluster / 'project/snakemake/cluster_config.yaml').write_text('__default__:\n    partition: gpu\n')
    assert check_installation.main(['--project', str(cluster / 'project')]) == 1
    assert 'no setting gres' in capsys.readouterr().out
    assert check_installation.main(['--project', str(cluster / 'typo'), '--behavior']) == 1
    assert 'typo/snakemake/cluster_config.yaml not found' in capsys.readouterr().out


def test_missing_package(cluster, capsys, monkeypatch):
    real_import = check_installation.importlib.import_module

    def without_stardist(name):
        if name.startswith('stardist'):
            raise ImportError("No module named 'stardist'")
        return real_import(name)
    monkeypatch.setattr(check_installation.importlib, 'import_module', without_stardist)
    assert check_installation.main([]) == 1
    output = capsys.readouterr().out
    assert "Can't import stardist.models: ImportError: No module named 'stardist'" in output
    assert 'accepts the step tracking' in output  # The other checks still run


def test_no_config_file_yet(cluster, capsys, monkeypatch):
    monkeypatch.delenv('WBFM_CONFIG_PATH')
    monkeypatch.setattr(Path, 'home', lambda: cluster / 'home')
    monkeypatch.setattr(utils_hardcoded, 'is_zimmer_lab', lambda: False)
    assert check_installation.main([]) == 1
    assert f"Created {cluster / 'home/.wbfm/config.yaml'}" in capsys.readouterr().out


def test_without_slurm(cluster, capsys, monkeypatch):
    monkeypatch.setattr(check_installation.shutil, 'which', lambda name: None)
    assert check_installation.main([]) == 0
    output = capsys.readouterr().out
    assert 'RUNME.sh -c' in output and 'Everything is ready' in output and 'srun' not in output


@pytest.mark.parametrize('available', [True, False])
def test_gpu(capsys, monkeypatch, available):
    import torch
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: available)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda i: 'A100')
    monkeypatch.setattr(torch, 'rand', lambda *size, device: _FakeTensor())
    assert check_installation.main(['--gpu']) == int(not available)
    output = capsys.readouterr().out
    assert ('can use A100' in output) == available and ('nvidia-smi' in output) != available


class _FakeTensor:
    def __matmul__(self, other):
        return self

    def sum(self):
        return 1.
