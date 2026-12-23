"""Running the pipeline on the SLURM cluster of another lab. Uses stand-ins for sbatch and sacct, i.e. runs no real jobs"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import wbfm
from wbfm.scripts.cluster.submit_snakemake_job import get_sbatch_command

WBFM = Path(wbfm.__file__).parent if wbfm.__file__ else Path(__file__).parents[2]
CLUSTER_SCRIPTS = WBFM / 'scripts/cluster'
DEFAULTS = WBFM / 'new_project_defaults/snakemake'
OTHER_CLUSTER = WBFM / 'alternative_project_defaults/other_cluster'


def _write_script(path, text):
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def slurm(tmp_path, monkeypatch):
    """sbatch writes its arguments to a file and runs the job directly. Returns a function that reads the arguments"""
    commands = tmp_path / 'commands'
    commands.mkdir()
    log = tmp_path / 'sbatch.log'
    _write_script(commands / 'sbatch', f'''#!/bin/bash
printf "%s\\n" "$@" "---" >> "{log}"
if [ -n "$SBATCH_ERROR" ]; then echo "$SBATCH_ERROR" >&2; exit 1; fi
if [ -f "${{@: -1}}" ]; then bash "${{@: -1}}" > /dev/null 2>&1 || exit 1; fi
echo 123
''')
    _write_script(commands / 'sacct', '#!/bin/bash\nif [ "$2" = 123 ]; then echo COMPLETED; else echo FAILED; fi\n')
    monkeypatch.setenv('PATH', os.pathsep.join([str(commands), str(Path(sys.executable).parent), os.environ['PATH']]))
    monkeypatch.setenv('PYTHONPATH', str(WBFM.parent))
    return lambda: [job.strip().split('\n') for job in log.read_text().split('---\n') if job.strip()]


def _load_cluster_config(path):
    snakemake_io = pytest.importorskip('snakemake.io')
    return snakemake_io.load_configfile(str(path))


def _settings(config, rule):
    return {**config['__default__'], **config.get(rule, {})}


@pytest.mark.parametrize('rule', ['segmentation', 'tracking'])
def test_zimmer_lab_jobs_get_the_same_options_as_before(rule):
    settings = _settings(_load_cluster_config(DEFAULTS / 'cluster_config.yaml'), rule)
    command = get_sbatch_command(settings, rule)
    assert command[:2] == ['sbatch', '--parsable']
    assert set(command[2:]) == {
        f'--job-name={rule}', f"--time={settings['time']}", f"--cpus-per-task={settings['cpus_per_task']}",
        f"--mem={settings['mem']}", '--output=log_snakemake_step-%j.out', f"--gres={settings['gres']}",
        f"--constraint={settings['constraint']}"}


def test_empty_settings_are_not_given_to_sbatch():
    settings = dict(time='0-1:00:00', gres='', constraint=None, slurm_partition='general pool', slurm_account=' ',
                    slurm_extra='--qos=long --comment="two words"', cpus_per_task=2,
                    partition='himem', mail_type='FAIL')  # In old projects, but never used
    assert get_sbatch_command(settings, 'tracking') == [
        'sbatch', '--parsable', '--job-name=tracking', '--time=0-1:00:00', '--cpus-per-task=2',
        '--partition=general pool', '--qos=long', '--comment=two words']


def test_old_project_does_not_silently_lose_the_gpu():
    """Before 2025, the GPU was requested with other settings"""
    with pytest.raises(ValueError, match='no setting gres for the step tracking'):
        get_sbatch_command(dict(time='0-1:00:00', partition='gpu', gpus_per_node=1), 'tracking')


def test_template_has_the_same_resources_and_nothing_from_vienna():
    ours, template = [_load_cluster_config(f / 'cluster_config.yaml') for f in (DEFAULTS, OTHER_CLUSTER / 'snakemake')]
    assert set(template) - set(ours) == {'gpu_steps'} and set(ours) <= set(template)
    for rule in ours:
        expected, settings = _settings(ours, rule), _settings(template, rule)
        for resource in ('time', 'cpus_per_task', 'mem', 'output'):
            assert settings[resource] == expected[resource]
        assert settings['gres'] == ('gpu:1' if 'gpu' in expected['gres'] else '')
        assert not settings['constraint']


def test_runme_submits_jobs_with_the_settings_of_the_site(tmp_path, slurm, monkeypatch):
    """The real RUNME.sh and snakemake, with a small pipeline"""
    pytest.importorskip('snakemake')
    folder = tmp_path / 'project/snakemake'
    folder.mkdir(parents=True)
    shutil.copy(DEFAULTS / 'RUNME.sh', folder)
    config = (OTHER_CLUSTER / 'snakemake/cluster_config.yaml').read_text()
    config = config.replace('slurm_account: ""', 'slurm_account: "lab|users"')
    config = config.replace('# slurm_partition: gpu ', 'slurm_partition: gpu ')
    (folder / 'cluster_config.yaml').write_text(config)
    (folder / 'pipeline.smk').write_text('''
rule traces:
    input: "tracks"
    output: "traces"
    threads: 56
    shell: "cp {input} {output}"

rule tracking:
    output: "tracks"
    shell: "echo 1 > {output}"
''')
    subprocess.run(['bash', 'RUNME.sh', '-s', 'traces'], cwd=folder, check=True, timeout=120)
    assert (folder / 'traces').read_text() == '1\n'
    tracking, traces = slurm()
    assert {'--job-name=tracking', '--partition=gpu', '--gres=gpu:1', '--account=lab|users'} <= set(tracking)
    assert '--job-name=traces' in traces and '--account=lab|users' in traces
    assert not [option for option in traces if option.startswith(('--gres', '--constraint', '--partition'))]

    # The message of sbatch is shown, and the pipeline stops
    (folder / 'traces').unlink()
    monkeypatch.setenv('SBATCH_ERROR', 'invalid partition specified')
    result = subprocess.run(['bash', 'RUNME.sh', '-s', 'traces'], cwd=folder, capture_output=True, text=True, timeout=120)
    assert result.returncode != 0
    assert 'invalid partition specified' in result.stderr


@pytest.fixture
def projects(tmp_path, monkeypatch):
    folder = tmp_path / 'projects'
    (folder / 'worm1/snakemake').mkdir(parents=True)
    (folder / 'worm1/project_config.yaml').touch()
    for name in ('WBFM_CONDA_SETUP', 'CONDA_PREFIX'):
        monkeypatch.delenv(name, raising=False)
    # Same behavior in the Zimmer lab
    script = (CLUSTER_SCRIPTS / 'run_all_projects_in_parent_folder.sh').read_text()
    assert script.count('ZIMMER_LAB_ENV="/lisc') == 1
    script = script.replace('ZIMMER_LAB_ENV="/lisc', f'ZIMMER_LAB_ENV="{tmp_path}/lisc')
    (tmp_path / 'run_all.sh').write_text(script)
    return lambda *args: subprocess.run(['bash', str(tmp_path / 'run_all.sh'), '-t', str(folder), *args],
                                        capture_output=True, text=True)


def _wrapped_command(job):
    command, = [option for option in job if option.startswith('--wrap=')]
    return command[len('--wrap='):]


def test_conda_environment_of_the_batch_jobs(tmp_path, slurm, projects, monkeypatch):
    # Without an environment: clear message, no job. But a dry run works
    result = projects()
    assert result.returncode == 1 and 'WBFM_CONDA_SETUP' in result.stderr
    assert not (tmp_path / 'sbatch.log').exists()
    assert projects('-n').returncode == 0

    # The active environment
    conda_root = tmp_path / 'my conda'
    _write_script(tmp_path / 'commands/conda', f'#!/bin/bash\necho "{conda_root}"\n')
    monkeypatch.setenv('CONDA_PREFIX', '/envs/my wbfm')
    assert projects('-s', 'traces').returncode == 0
    runme = tmp_path / 'projects/worm1/snakemake/RUNME.sh'
    assert _wrapped_command(slurm()[-1]) == \
        f". '{conda_root}/etc/profile.d/conda.sh' && conda activate '/envs/my wbfm'; bash {runme} -s traces "
    # It also works in the simplest shell, which some systems use for the jobs
    (conda_root / 'etc/profile.d').mkdir(parents=True)
    (conda_root / 'etc/profile.d/conda.sh').write_text('conda() { echo "environment: $2"; }\n')
    runme.write_text('echo "arguments: $@"\n')
    result = subprocess.run([shutil.which('dash') or 'sh', '-c', _wrapped_command(slurm()[-1])], capture_output=True,
                            text=True)
    assert result.stdout == 'environment: /envs/my wbfm\narguments: -s traces\n'

    # In the Zimmer lab: always the shared environment, as before
    env = tmp_path / 'lisc/data/scratch/neurobiology/zimmer/.conda/envs/wbfm/'
    env.mkdir(parents=True)
    projects('-s', 'traces')
    assert _wrapped_command(slurm()[-1]) == f'conda activate {env}/; bash {runme} -s traces '

    monkeypatch.setenv('WBFM_CONDA_SETUP', 'module load conda && conda activate wbfm')
    projects('-s', 'traces')
    assert _wrapped_command(slurm()[-1]).startswith('module load conda && conda activate wbfm; bash ')

    # Partitions with a shorter limit, and jobs that are not accepted
    assert '3-00:00:00' in slurm()[-1]
    monkeypatch.setenv('SBATCH_TIMELIMIT', '1-00:00:00')
    assert projects('-s', 'traces').returncode == 0
    assert '1-00:00:00' in slurm()[-1] and '3-00:00:00' not in slurm()[-1]
    monkeypatch.setenv('SBATCH_ERROR', 'invalid partition specified')
    result = projects('-s', 'traces')
    assert result.returncode == 1 and '1 projects were not started' in result.stderr


@pytest.mark.parametrize('dispatcher', ['single_step_dispatcher.sbatch', 'gpu_step_dispatcher.sbatch'])
def test_single_steps_use_the_installed_code(tmp_path, slurm, dispatcher):
    script = (CLUSTER_SCRIPTS / dispatcher).read_text()
    assert script.count('CMD_DIR="/lisc') == 1
    (tmp_path / 'step.sh').write_text(script.replace('CMD_DIR="/lisc', 'CMD_DIR="/does/not/exist'))
    result = subprocess.run(['bash', str(tmp_path / 'step.sh'), '-n', 'True', '-s', '2a', '-t', 'config.yaml'],
                            capture_output=True, text=True, check=True)
    assert f"{WBFM / 'scripts/2a-build_frame_objects.py'} with project_path=config.yaml" in result.stdout


def test_refresh_keeps_the_settings_of_the_site(tmp_path, monkeypatch):
    """Projects with the template also get new rules from it"""
    from wbfm.utils.projects.utils_project import refresh_snakemake_folder
    monkeypatch.setenv('WBFM_NEW_PROJECT_DEFAULTS', str(OTHER_CLUSTER))
    folder = tmp_path / 'snakemake'
    folder.mkdir()
    (tmp_path / 'project_config.yaml').write_text('project_dir: .\n')
    config = (OTHER_CLUSTER / 'snakemake/cluster_config.yaml').read_text()
    config = config.replace('gres: gpu:1', 'gres: gpu:A100:1').split('\nlying_side:')[0] + '\n'
    (folder / 'cluster_config.yaml').write_text(config)
    refresh_snakemake_folder(tmp_path, verbose=0)
    refreshed = _load_cluster_config(folder / 'cluster_config.yaml')
    assert refreshed['tracking']['gres'] == 'gpu:A100:1'
    assert refreshed['lying_side'] == {'time': '0-1:00:00', 'cpus_per_task': 2}
