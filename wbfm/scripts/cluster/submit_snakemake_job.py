"""
Submits one job of the pipeline to SLURM. Used by RUNME.sh, i.e. not by hand

Snakemake writes the settings of the job from cluster_config.yaml into the job script. Only settings that have a value
are given to sbatch, because which ones are needed or allowed differs between clusters (e.g. partition, account, gres).

The names slurm_partition, slurm_account and slurm_extra are the same as in newer versions of snakemake. The key
"partition" is not used on purpose: old projects still have partitions there that don't exist anymore.
"""
import shlex
import subprocess
import sys

from snakemake.utils import read_job_properties

# Key in cluster_config.yaml -> option of sbatch
SBATCH_OPTIONS = {
    'time': '--time',
    'cpus_per_task': '--cpus-per-task',
    'mem': '--mem',
    'output': '--output',
    'gres': '--gres',
    'constraint': '--constraint',
    'slurm_partition': '--partition',
    'slurm_account': '--account',
}


def get_sbatch_command(settings: dict, job_name: str) -> list:
    """
    Parameters
    ----------
    settings: from cluster_config.yaml, for one rule. Empty values are left out
        slurm_extra can have any other options of sbatch, e.g. "--qos=long --exclude=node1"
    """
    if 'gres' not in settings:
        # Old projects requested the GPU with other settings. Without it, the tracking would silently use the CPU
        raise ValueError(f"cluster_config.yaml has no setting gres for the step {job_name}. The file is probably from an "
                         f"old project: replace it with the current one (new_project_defaults/snakemake), or add gres, "
                         f"e.g. gpu:1. If no step needs a GPU, add an empty value to __default__")
    command = ['sbatch', '--parsable', f'--job-name={job_name}']
    for key, option in SBATCH_OPTIONS.items():
        value = settings.get(key)
        if value is not None and str(value).strip() != '':
            command.append(f'{option}={value}')
    return command + shlex.split(str(settings.get('slurm_extra') or ''))


if __name__ == '__main__':
    jobscript = sys.argv[-1]
    properties = read_job_properties(jobscript)
    try:
        command = get_sbatch_command(properties['cluster'], properties['rule'])
    except ValueError as e:
        sys.exit(f"Error: {e}")
    sys.exit(subprocess.run(command + [jobscript]).returncode)
