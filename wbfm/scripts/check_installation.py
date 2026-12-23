"""
Checks if everything is ready to run the pipeline, and says what to change if not. Does not start any jobs

Usage, with the conda environment activated:
    python -m wbfm.scripts.check_installation          # On the computer where you start the pipeline
    python -m wbfm.scripts.check_installation --gpu    # On a node with a GPU, e.g. using srun

See docs/other_clusters.md
"""
import argparse
import importlib
import os
import shlex
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

OK, PROBLEM, NOTE = 'ok', 'PROBLEM', 'note'
# All other rules in cluster_config.yaml are only used to analyze behavior
RULES_FOR_TRACES = ('preprocessing', 'segmentation', 'alt_segmentation', 'build_frame_objects',
                    'alt_build_frame_objects', 'match_frame_pairs', 'postprocess_matches_to_tracklets', 'tracking',
                    'combine_tracking_and_tracklets', 'extract_full_traces', 'lying_side')
RULES_FOR_BARLOW = ('barlow_embedding', 'alt_barlow_embedding', 'barlow_tracking')
SCRIPTS_FOR_TRACES = ('0a-create_new_project', '0b-preprocess_working_copy_of_data', '1-segment_video',
                      '2a-build_frame_objects', '2b-match_adjacent_volumes', '2c-postprocess_matches_to_tracklets',
                      '3a-track_time_independent', '3b-match_tracklets_and_tracks_using_neuron_initialization',
                      '4-make_final_traces', 'postprocessing.1+find_lying_side')
# Only imported while the steps are running
OTHER_PACKAGES = ('stardist.models', 'ndstorage', 'ndtiff', 'openpyxl', 'ppca', 'torchio', 'hdbscan')
SCRIPTS_FOR_BARLOW = ('pipeline_alternate.3-embed_using_barlow', 'pipeline_alternate.3-track_using_barlow')


class Report:
    def __init__(self):
        self.num_problems = 0

    def add(self, status, name, message=''):
        self.num_problems += status == PROBLEM
        print(f"[{status:^7}] {name}{': ' if message else ''}{message}", flush=True)


def check_code(report, scripts, packages=OTHER_PACKAGES):
    import wbfm
    code = Path(list(wbfm.__path__)[0])
    report.add(OK, "Code of wbfm", f"{code} (is this the copy that you want to use?)")
    template = code / 'new_project_defaults' / 'snakemake'
    missing = [f for f in ('pipeline.smk', 'RUNME.sh') if not (template / f).exists()]
    if missing:
        report.add(PROBLEM, "Files for new projects", f"{', '.join(missing)} not found in {template}. Install the "
                                                      f"newest version of wbfm")
    # The error is often the same for many steps, so it is only shown once
    errors = {}
    for module in [f'wbfm.scripts.{script}' for script in scripts] + list(packages):
        try:
            importlib.import_module(module)
        except Exception as e:
            errors.setdefault(f"{type(e).__name__}: {e}", module)
    for error, module in errors.items():
        report.add(PROBLEM, f"Can't import {module}", error)
    if not errors:
        report.add(OK, "All needed packages can be imported")


def check_versions(report):
    for package, works, expected in [('snakemake', lambda v: v.startswith('7.32'), '7.32'),
                                     ('pulp', lambda v: tuple(map(int, v.split('.')[:2])) < (2, 8), 'older than 2.8')]:
        try:
            version = metadata.version(package)
        except metadata.PackageNotFoundError:
            report.add(PROBLEM, package, "not installed")
            continue
        report.add(OK if works(version) else PROBLEM, package,
                   version if works(version) else f"{version} is installed, but the pipeline needs {expected}")


def check_networks(report):
    from wbfm.utils.external.custom_errors import IncompleteConfigFileError
    from wbfm.utils.general.utils_hardcoded import find_wbfm_config_file, get_tracking_network_path, \
        load_hardcoded_neural_network_paths
    try:
        paths = load_hardcoded_neural_network_paths()
    except IncompleteConfigFileError as e:
        report.add(PROBLEM, "Paths of the neural networks", str(e))
        return
    report.add(OK, "Paths of the neural networks", f"from {find_wbfm_config_file()}")

    def get_segmentation_network():
        from wbfm.utils.segmentation.util.utils_model import get_stardist_folder
        return get_stardist_folder(paths['segmentation_paths']['model_name'])

    for name, get_path in [('Network for segmentation', get_segmentation_network),
                           ('Network for tracking', get_tracking_network_path),
                           ('Network for tracking adjacent volumes',
                            lambda: get_tracking_network_path('tracklet_model_name'))]:
        try:
            report.add(OK, name, get_path())
        except FileNotFoundError as e:
            report.add(PROBLEM, name, str(e))
        except (KeyError, TypeError) as e:
            report.add(PROBLEM, name, f"{find_wbfm_config_file()} has no valid value for {e}")
        except ImportError:
            pass  # Already reported


def get_cluster_config(project_dir=None) -> Path:
    from wbfm.utils.general.utils_filenames import get_project_template_file
    if project_dir is not None:
        return Path(project_dir) / 'snakemake' / 'cluster_config.yaml'
    return get_project_template_file('snakemake/cluster_config.yaml')


def check_slurm(report, config_path: Path, rules):
    """Asks SLURM for each step if it would accept the job, without starting it"""
    from snakemake.io import load_configfile
    from wbfm.scripts.cluster.submit_snakemake_job import get_sbatch_command
    if shutil.which('sbatch') is None:
        report.add(NOTE, "SLURM", "sbatch not found. You can only run the pipeline on this computer (RUNME.sh -c)")
        return None
    if not config_path.is_file():
        report.add(PROBLEM, "SLURM settings", f"{config_path} not found")
        return None
    report.add(OK, "SLURM settings", f"from {config_path}")
    config = load_configfile(str(config_path))

    sacct = subprocess.run('sacct --noheader --format State | head -1; exit ${PIPESTATUS[0]}', shell=True,
                           executable='/bin/bash', capture_output=True, text=True)
    if sacct.returncode != 0:
        report.add(PROBLEM, "sacct does not work", f"{sacct.stderr.strip()}. The pipeline needs it to see if a job is "
                                                   f"finished. Ask your cluster support if it can be turned on")

    # The job that submits all others, in run_all_projects_in_parent_folder.sh
    command = ['sbatch', '--time', os.environ.get('SBATCH_TIMELIMIT', '3-00:00:00'), '--cpus-per-task', '1', '--mem',
               '24G', '--test-only', '--wrap=hostname']
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode == 0:
        report.add(OK, "SLURM accepts the job that controls the pipeline")
    else:
        report.add(PROBLEM, "SLURM does not accept the job that controls the pipeline",
                   f"{result.stderr.strip()} ({' '.join(command[1:-2])}). Its settings are the variables "
                   f"SBATCH_PARTITION, SBATCH_ACCOUNT and SBATCH_TIMELIMIT")
    results = {}  # Many steps have the same settings
    for rule in rules:
        settings = {**config.get('__default__', {}), **config.get(rule, {})}
        try:
            command = get_sbatch_command(settings, rule)
        except ValueError as e:
            report.add(PROBLEM, "SLURM settings", str(e))
            return None
        command = [option for option in command if not option.startswith('--job-name')] + \
            ['--test-only', '--wrap=hostname']
        if tuple(command) not in results:
            results[tuple(command)] = subprocess.run(command, capture_output=True, text=True)
        result = results[tuple(command)]
        if result.returncode == 0:
            report.add(OK, f"SLURM accepts the step {rule}")
        else:
            options = ' '.join(option for option in command[2:-2] if not option.startswith('--output'))
            report.add(PROBLEM, f"SLURM does not accept the step {rule}", f"{result.stderr.strip()} ({options})")
    gpu_settings = {**config.get('__default__', {}), **config.get('tracking', {}), 'time': '0-0:10:00', 'mem': '16G',
                    'cpus_per_task': 2, 'output': ''}
    for setting, variable in [('slurm_partition', 'SBATCH_PARTITION'), ('slurm_account', 'SBATCH_ACCOUNT')]:
        gpu_settings[setting] = gpu_settings.get(setting) or os.environ.get(variable)  # srun does not use the variables
    return ['srun'] + get_sbatch_command(gpu_settings, 'wbfm_check')[2:]


def check_gpu(report):
    try:
        import torch
    except ImportError as e:
        report.add(PROBLEM, "pytorch", str(e))
        return
    if not torch.cuda.is_available():
        report.add(PROBLEM, "GPU", f"pytorch {torch.__version__} can't use a GPU. Are you on a node with a GPU? Then "
                                   f"compare the 'CUDA Version' of nvidia-smi with {torch.version.cuda}, for which "
                                   f"pytorch was built: it must not be older")
        return
    try:
        x = torch.rand(100, 100, device='cuda')
        float((x @ x).sum())
        report.add(OK, "GPU", f"pytorch {torch.__version__} can use {torch.cuda.get_device_name(0)}")
    except RuntimeError as e:
        report.add(PROBLEM, "GPU", f"found by pytorch {torch.__version__}, but does not work: {e}")


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gpu', action='store_true', help="only check if pytorch can use the GPU")
    parser.add_argument('--project', help="folder of a project, to check its cluster_config.yaml. "
                                          "Default: the settings of new projects")
    parser.add_argument('--barlow', action='store_true', help="also check the steps of the Barlow tracker")
    parser.add_argument('--behavior', action='store_true', help="also check the steps that analyze behavior")
    args = parser.parse_args(arguments)

    report = Report()
    gpu_command = None
    if args.gpu:
        check_gpu(report)
    else:
        check_code(report, SCRIPTS_FOR_TRACES + (SCRIPTS_FOR_BARLOW if args.barlow else ()))
        check_versions(report)
        check_networks(report)
        config_path = get_cluster_config(args.project)
        rules = list(RULES_FOR_TRACES) + (list(RULES_FOR_BARLOW) if args.barlow else [])
        if args.behavior and config_path.is_file():
            from snakemake.io import load_configfile
            not_behavior = {'__default__', 'gpu_steps', *RULES_FOR_TRACES, *RULES_FOR_BARLOW}
            rules += [rule for rule in load_configfile(str(config_path)) if rule not in not_behavior]
        gpu_command = check_slurm(report, config_path, rules)

    print()
    if report.num_problems > 0:
        print(f"{report.num_problems} problem(s) found")
    else:
        print("Everything is ready" if args.gpu or gpu_command is None else "No problems found")
    if gpu_command is not None:
        print("Now check the GPU, using a short job:\n  "
              + ' '.join(map(shlex.quote, gpu_command + ['python', '-m', 'wbfm.scripts.check_installation', '--gpu'])))
    return int(report.num_problems > 0)


if __name__ == '__main__':
    sys.exit(main())
