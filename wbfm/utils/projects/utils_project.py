import glob
import logging
import os
import os.path as osp
import pathlib
import shutil
import typing
from contextlib import contextmanager
from datetime import datetime
from os import path as osp
from pathlib import Path
from dataclasses import dataclass
import dask.array as da

from wbfm.utils.external.utils_yaml import edit_config, load_config
from wbfm.utils.general.utils_filenames import get_location_of_new_project_defaults


#####################
# Filename utils
#####################


def get_relative_project_name(basename=None, experimenter='', task='') -> str:
    # Use current time
    if basename is None:
        project_name = datetime.now().strftime("%Y_%m_%d")
    else:
        project_name = basename
    if task is not None and task != '':
        project_name = f"{task}-" + project_name
    if experimenter is not None and experimenter != '':
        project_name = f"{experimenter}-" + project_name

    return project_name


def iter_project_configs(target: typing.Union[str, Path], max_depth: int = 1,
                         errors: list = None) -> typing.Iterator[Path]:
    """
    Yields the (absolute) project_config.yaml of every project in target, which can be:
        a project_config.yaml, a project folder, or a folder with projects up to max_depth folder levels below it
        (1 = direct subfolders only)

    Project folders themselves are not searched further, and neither are zarr or hidden folders
    Folders that can't be searched (e.g. no permission) are appended to errors as (folder, message), if passed
    """
    # Absolute, because project configs can't be loaded using relative paths
    # Note: symlinks are kept (only resolved to find duplicates), so that a symlinked project_config.yaml gives the same
    # project folder as its containing folder
    target = Path(os.path.abspath(target))
    if not target.exists():
        raise FileNotFoundError(f"Target not found: {target}")
    if target.is_file():
        if target.name != "project_config.yaml":
            raise ValueError(f"Target must be a project_config.yaml or a folder, but got the file {target}")
        yield target
        return
    already_found = set()

    def _search(folder: Path, depth: int):
        fname = folder / "project_config.yaml"
        try:
            is_project = fname.is_file()
            if not is_project and depth < max_depth:
                subfolders = sorted(sub for sub in folder.iterdir() if sub.is_dir())
        except OSError as e:
            # E.g. no permission for a folder of another user
            logging.warning(f"Could not search {folder}: {e}")
            if errors is not None:
                errors.append((folder, f"{type(e).__name__}: {e}"))
            return
        if is_project:
            # Symlinks could make the same project show up twice
            if fname.resolve() not in already_found:
                already_found.add(fname.resolve())
                yield fname
            return
        if depth >= max_depth:
            return
        for sub in subfolders:
            if sub.name.startswith('.') or '.zarr' in sub.name:
                continue
            yield from _search(sub, depth + 1)

    yield from _search(target, 0)


#####################
# Synchronizing config files
#####################


def get_subfolder(project_path, subfolder):
    project_cfg = load_config(project_path)
    return Path(project_cfg['subfolder_configs'][subfolder]).parent


def get_project_of_substep(subfolder_path):
    return Path(Path(subfolder_path).parent).parent


@contextmanager
def safe_cd(newdir: typing.Union[str, pathlib.Path]) -> None:
    """
    Safe change directory that switches back

    @param newdir:
    """
    # https://stackoverflow.com/questions/431684/equivalent-of-shell-cd-command-to-change-the-working-directory/24176022#24176022
    prevdir = os.getcwd()
    os.chdir(os.path.expanduser(newdir))
    try:
        yield
    finally:
        os.chdir(prevdir)


def delete_all_analysis_files(project_path: str, dryrun=False, verbose=2):
    """Deletes all files produced by analysis, reverting a project to only the files present in a raw default project"""

    assert project_path.endswith('.yaml'), "Must pass a valid config file"

    project_dir = Path(project_path).parent
    if verbose >= 1:
        print(f"Cleaning project {project_dir}")

    # Get a list of all files that should be present, relative to the project directory
    src = get_location_of_new_project_defaults()
    initial_fnames = list(Path(src).rglob('**/*'))
    if len(initial_fnames) == 0:
        raise FileNotFoundError(f"Found no initial files in {src}, probably running this from the wrong directory")

    # Convert them to relative
    initial_fnames = {str(fname.relative_to(src)) for fname in initial_fnames}
    if verbose >= 3:
        print(f"Found initial files: {initial_fnames}")

    # Also get the filenames of the target folder
    target_fnames = list(Path(project_dir).rglob('**/*'))
    if verbose >= 3:
        print(f"Found target files: {target_fnames}")

    # Check each target fname, and if it is not in the initial set, delete it
    if dryrun:
        print("DRYRUN (nothing actually deleted)")
    for fname in target_fnames:
        if fname.is_dir():
            continue
        if str(fname.relative_to(project_dir)) in initial_fnames:
            if verbose >= 1:
                print(f"Keeping {fname.relative_to(project_dir)}")
        elif verbose >= 2:
            print(f"Deleting {fname.relative_to(project_dir)}")
            if not dryrun:
                os.remove(fname)

    # Also remove the created directories, which are .zarr
    for fname in target_fnames:
        if fname.is_dir() and str(fname).endswith('.zarr'):
            shutil.rmtree(fname)

    if dryrun:
        print("DRYRUN (nothing actually deleted)")
        print("If you want to really delete things, then use 'dryrun=False' in the command line")


def update_project_config_path(abs_dir_name, project_config_updates=None, no_new_entries=True):
    """
    Update the project_config.yaml file to have the correct absolute path to itself, and any other updates

    By default, does not add new entries to the config file, only updates existing ones
    """
    dest_fname = 'project_config.yaml'
    project_fname = osp.join(abs_dir_name, dest_fname)
    project_fname = Path(project_fname).resolve()
    if project_config_updates is None:
        project_config_updates = dict(project_path=str(project_fname))
    elif no_new_entries:
        # Remove any new entries
        current_config = load_config(project_fname)
        for k, v in project_config_updates.items():
            if k not in current_config:
                print(f"Warning: not adding new entry {k} to project config")
            # Only keep entries that are already present
            else:
                project_config_updates[k] = v
        # Always update the project path
        project_config_updates['project_path'] = str(project_fname)
    edit_config(str(project_fname), project_config_updates)
    return project_fname


def update_snakemake_config_path(abs_dir_name):
    snakemake_fname = osp.join(abs_dir_name, 'snakemake', 'snakemake_config.yaml')
    snakemake_updates = {'project_dir': str(abs_dir_name)}
    edit_config(snakemake_fname, snakemake_updates)


# The stage positions that these behavior rules read from the raw data folder (as the scripts glob them)
STAGE_POSITION_FILES = {'calculate_parameters': '*TablePosRecord.txt', 'make_behaviour_figure': '*-TablePosRecord.txt'}


def check_behavior_raw_data(raw_data_dir, scheduled_jobs):
    """
    Raise in onstart, before Snakemake removes any outputs, if a scheduled job needs stage positions that are not there

    The raw data folder may be missing (e.g. deleted after the project was finished), or exist without the stage
    positions. The jobs are not pruned with a missing input instead, because that would also prune the jobs before them,
    so that e.g. a change of the ventral side would re-make only part of the behavior outputs; a dry run shows the full
    plan
    """
    blocked = {}
    for job in scheduled_jobs:
        pattern = STAGE_POSITION_FILES.get(job.rule.name)
        if pattern and not glob.glob(os.path.join(str(raw_data_dir), pattern)):
            blocked.update({str(path): pattern for path in job.output})
    if blocked:
        details = ', '.join(f"{path} (needs {pattern})" for path, pattern in sorted(blocked.items()))
        raise ValueError(f"Cannot refresh {details}: the stage positions were not found in the raw behavior data "
                         f"folder {raw_data_dir}. Restore the raw data or undo the change that triggered the rerun. "
                         f"No jobs were started.")


def check_signed_curvature_ventral(project_dir, signed_fname, ventral, rebuild_inputs, raw_data_available):
    """
    Error message if the finished signed curvature was made with another ventral side than the current (valid) one, but
    can't be re-made: without the raw data, and without the inputs to re-make it from (rebuild_inputs: any one complete
    group of files is enough). Then Snakemake would silently keep it, because its producer can't run. Otherwise None

    Snakemake records the params of the signed curvature as the sorted reprs, i.e. ["'left'"]
    """
    from wbfm.utils.projects.utils_snakemake_records import get_recorded_params
    if ventral not in ('left', 'right') or raw_data_available or not os.path.exists(signed_fname):
        return None
    recorded = get_recorded_params(project_dir, signed_fname)
    if recorded is None or recorded == [repr(ventral)]:
        return None
    if any(all(os.path.exists(f) for f in group) for group in rebuild_inputs):
        return None
    return (f"The signed curvature {signed_fname} was made with the params {recorded}, but the ventral side is now "
            f"'{ventral}'. It can't be re-made: the raw behavior data and the curvature to re-make it from "
            f"({' or '.join(str(group) for group in rebuild_inputs)}) are missing. Restore the raw data, or the "
            f"ventral setting in the raw data config")


def _get_backup_filename(fname: Path) -> Path:
    """fname.bak, or fname.bak1, fname.bak2, ... so that earlier backups are never overwritten"""
    bak = fname.with_name(fname.name + '.bak')
    i = 1
    while bak.exists():
        bak = fname.with_name(f"{fname.name}.bak{i}")
        i += 1
    return bak


def _get_snakemake_config_keys_with_system_defaults() -> set:
    """
    Keys that the pipeline takes from wbfm_config.yaml (behavior_paths) unless the project's snakemake_config.yaml
    sets them. They must not be added to an old project's snakemake_config.yaml, which would change their values
    """
    from wbfm.utils.general.utils_hardcoded import load_hardcoded_neural_network_paths, is_zimmer_lab
    wbfm_config = None
    # The config that the pipeline uses (e.g. ~/.wbfm/config.yaml). If there is none, loading it would create one
    if Path.home().joinpath('.wbfm', 'config.yaml').exists() or 'WBFM_CONFIG_PATH' in os.environ or is_zimmer_lab():
        try:
            wbfm_config = load_hardcoded_neural_network_paths()
        except Exception as e:
            logging.warning(f"Could not load the wbfm config; using the package defaults instead: {e}")
    if wbfm_config is None:
        wbfm_config = load_config(Path(__file__).parent / 'wbfm_config.yaml') or {}
    return set((wbfm_config.get('behavior_paths') or {}).keys())


def refresh_snakemake_folder(project_dir_or_config, backup=True, verbose=1, alternative_pipeline: str = None):
    """Refresh an old project's snakemake/ folder from the installed template.

    Old projects copy pipeline.smk/RUNME.sh at creation time, so they go stale
    when the template changes (e.g. get_folders_for_behavior_pipeline() started
    returning 6 values instead of 2, causing
    "ValueError: too many values to unpack (expected 2)").

    pipeline.smk and RUNME.sh are replaced. snakemake_config.yaml and cluster_config.yaml are kept (e.g. the longer
    time limits of long videos), but keys that are missing are added from the template; existing values are not
    changed. A missing alt_segmentation allocation inherits the project's segmentation mapping. Keys that the pipeline
    otherwise takes from wbfm_config.yaml (e.g. pca_model) are not added.

    If the workflow produces the raw segmentation, it must be converted to masks.zarr.zip (including Snakemake's
    records) by wbfm/scripts/hardcoded_protocols/fix_old_projects/zip_raw_segmentation.py before refresh.
    Otherwise the new pipeline can rerun segmentation and delete the masks.

    Parameters
    ----------
    project_dir_or_config : str or Path
        Either the project directory, or the path to project_config.yaml
    backup : bool
        If True, save each changed file as *.bak (or *.bak1, *.bak2, ... if that exists) before changing it
    alternative_pipeline : str, optional
        Name of a folder in wbfm/alternative_project_defaults with a pipeline.smk (e.g. 'barlow_tracklets' or
        'non_equidistant_kymograph') to take pipeline.smk from, for projects that use an alternative pipeline.
        Default: the default pipeline
    """
    from wbfm.utils.general.utils_filenames import get_location_of_new_project_defaults, \
        get_location_of_alternative_project_defaults

    p = Path(str(project_dir_or_config))
    if p.suffix == '.yaml' or p.name == 'project_config.yaml':
        project_dir = p.parent
    else:
        project_dir = p
    project_dir = project_dir.resolve()
    if not (project_dir / 'project_config.yaml').is_file():
        # E.g. the snakemake folder itself was passed
        raise FileNotFoundError(f"Not a project folder (no project_config.yaml): {project_dir}")
    from wbfm.utils.projects.utils_snakemake_compatibility import get_unfinished_zip_conversion
    unfinished_conversion = get_unfinished_zip_conversion(str(project_dir), alternative_pipeline)
    if unfinished_conversion is not None:
        # The new pipeline would re-run segmentation (deleting the masks) e.g. if project_config.yaml was touched
        raise RuntimeError(f"Can't refresh the snakefile of {project_dir}: {unfinished_conversion}")
    target = project_dir / 'snakemake'
    src = Path(get_location_of_new_project_defaults()) / 'snakemake'
    src_files = {fname: src / fname for fname in ['pipeline.smk', 'RUNME.sh']}
    if alternative_pipeline is not None:
        src_files['pipeline.smk'] = Path(get_location_of_alternative_project_defaults()) / alternative_pipeline / \
                                    'pipeline.smk'
        if not src_files['pipeline.smk'].exists():
            raise FileNotFoundError(f"Alternative pipeline not found: {src_files['pipeline.smk']}. Note that some "
                                    f"alternative project defaults (e.g. 'barlow') only change config files, and use "
                                    f"the default pipeline")
    target.mkdir(exist_ok=True)

    def _backup(dst_file):
        if dst_file.exists() and backup:
            bak = _get_backup_filename(dst_file)
            shutil.copy2(dst_file, bak)
            if verbose >= 1:
                print(f"Backed up {dst_file} -> {bak}")

    for fname, src_file in src_files.items():
        dst_file = target / fname
        if not src_file.exists():
            if verbose >= 1:
                print(f"Skipping {fname}: not in template {src}")
            continue
        if dst_file.exists() and dst_file.read_bytes() == src_file.read_bytes():
            continue
        _backup(dst_file)
        shutil.copy2(src_file, dst_file)
        if verbose >= 1:
            print(f"Refreshed {dst_file} from {src_file}")
    # Keep executable bit on RUNME.sh
    runme = target / 'RUNME.sh'
    if runme.exists():
        runme.chmod(runme.stat().st_mode | 0o111)

    # The new pipeline may need config keys (or cluster settings of rules) that did not exist when the project was
    # created
    keys_with_system_defaults = _get_snakemake_config_keys_with_system_defaults()
    for fname, keys_to_skip in [('snakemake_config.yaml', keys_with_system_defaults), ('cluster_config.yaml', set())]:
        dst_file, template_file = target / fname, src / fname
        if not template_file.exists():
            continue
        template_config = load_config(template_file) or {}
        project_config = load_config(dst_file) if dst_file.exists() else None
        missing = {k: v for k, v in template_config.items()
                   if (project_config is None or k not in project_config) and k not in keys_to_skip}
        if fname == 'cluster_config.yaml' and 'alt_segmentation' in missing:
            segmentation = (project_config or {}).get('segmentation')
            if isinstance(segmentation, dict):
                # The two rules use the same resources, including site overrides and inherited defaults.
                missing['alt_segmentation'] = dict(segmentation)
        if missing:
            _backup(dst_file)
            edit_config(str(dst_file), missing, allow_empty_file=project_config is None)
            if verbose >= 1:
                print(f"Added missing keys to {dst_file} from the template: {list(missing)}")
    # Re-point the snakemake config at this project dir (preserves other keys)
    try:
        update_snakemake_config_path(str(project_dir))
    except Exception as e:
        if verbose >= 1:
            print(f"Warning: could not update snakemake_config.yaml project_dir: {e}")
    return str(target)


def update_nwb_config_path(abs_dir_name, nwb_filename):
    nwb_fname = osp.join(abs_dir_name, 'nwb', 'nwb_config.yaml')
    nwb_updates = {'nwb_filename': str(nwb_filename)}
    edit_config(nwb_fname, nwb_updates)


@dataclass
class RawFluorescenceData:

    # If loading from a non-traditional structure (e.g. NWB file), then the raw data is directly loaded to this class
    _raw_red_data: da.Array = None
    _raw_green_data: da.Array = None
