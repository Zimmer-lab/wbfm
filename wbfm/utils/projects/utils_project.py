import csv
import glob
import logging
import os
import os.path as osp
import pathlib
import shutil
import typing
from contextlib import contextmanager
from datetime import datetime
from functools import cached_property
from os import path as osp
from pathlib import Path
from tempfile import TemporaryDirectory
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


# Both external scripts take the first glob match in their -r directory.
STAGE_POSITION_FILES = {'calculate_parameters': '*TablePosRecord.txt', 'make_behaviour_figure': '*-TablePosRecord.txt'}


def _stage_position_files(folder, pattern):
    matches = glob.glob(osp.join(folder, pattern))
    return matches, [f for f in matches if osp.isfile(f) and os.access(f, os.R_OK)]


class StagePositionDirectory:
    """The -r argument shared by the speed and figure scripts, independent of raw video availability."""

    def __init__(self, project_config, behavior_dir):
        self.project_config = project_config
        self.behavior_dir = behavior_dir

    def _folders(self):
        yield self.behavior_dir
        # Older projects may have only the recording copy, even after the video folders were deleted.
        recording = self.project_config.get_folder_for_all_channels()
        if recording is None:
            recording = self.project_config.resolve_mounted_path_in_current_os('parent_data_folder')
        if recording:
            yield recording

    @cached_property
    def path(self):
        """Resolve only for scheduled consumers, including in Snakemake subprocesses that skip onstart."""
        searched = []
        for folder in self._folders():
            searched.append(str(folder))
            escaped = glob.escape(str(folder))
            matches, usable = _stage_position_files(escaped, '*TablePosRecord.txt')
            if not usable:
                continue
            if len(usable) != 1:
                raise ValueError(f"Multiple readable stage-position files in {folder}: {sorted(usable)}")
            self.source = usable[0]

            # The figure requires a dash and ignores its -stage argument.
            # Isolate the chosen file if another entry could be picked or the name needs the dash.
            if len(matches) == 1 and self.source.endswith('-TablePosRecord.txt') and escaped == str(folder):
                return str(folder)
            self._temporary = TemporaryDirectory()
            shutil.copyfile(self.source, osp.join(self._temporary.name, 'stage-TablePosRecord.txt'))
            return self._temporary.name
        raise ValueError(f"No readable *TablePosRecord.txt in the project or raw behavior data. Searched {searched}")

    def __str__(self):
        # Keep str(raw_data_dir) in the run blocks. Changing their code reruns already finished projects.
        return self.path


def _validate_stage_positions(fname, rule):
    """Match calculate_parameters.worm_speed and make_figure_2's plot_tracks."""
    import numpy as np
    import pandas as pd

    speed = rule == 'calculate_parameters'
    # Check the original header before pandas silently renames duplicate columns.
    with open(fname, encoding='utf-8-sig', newline='') as stream:
        columns = next((row for row in csv.reader(stream) if row), [])
        if not columns:
            raise ValueError("Empty stage-position file")
        # Only plot_tracks accepts old lowercase coordinates and doesn't use timestamps.
        aliases = {} if speed else {'x': 'X', 'y': 'Y'}
        columns = [aliases.get(name, name) for name in columns]
        required = ('X', 'Y', 'time') if speed else ('X', 'Y')
        for name in required:
            if columns.count(name) != 1:
                raise ValueError(f"Expected exactly one {name} column")
        stream.seek(0)
        try:
            data = pd.read_csv(stream, index_col='time' if speed else None).rename(columns=aliases)
        except KeyError as error:
            raise ValueError(f"Cannot read column {error} with this CSV header") from error
    if data.empty:
        raise ValueError("No stage samples")
    for axis in ('X', 'Y'):
        values = data[axis]
        if values.dtype.kind not in 'iuf' or not np.isfinite(values).all():
            raise ValueError(f"Expected finite numeric {axis} coordinates in every row")
    if speed:
        # np.gradient needs two positions. Speed is divided by the mean time interval.
        if len(data) < 2:
            raise ValueError("Speed requires at least two stage samples")
        times = pd.DatetimeIndex(data.index)
        if times.hasnans or pd.Series(times).diff().mean().total_seconds() <= 0:
            raise ValueError("Speed requires valid timestamps with a positive mean interval")


def check_behavior_raw_data(raw_data_dir, scheduled_jobs):
    """Validate the stage file each scheduled script will read before Snakemake removes outputs."""
    required = {str(f): job.rule.name for job in scheduled_jobs if job.rule.name in STAGE_POSITION_FILES
                for f in job.output}
    if not required:
        return
    try:
        directory = str(raw_data_dir)
        blocked = []
        for output, rule in required.items():
            pattern = STAGE_POSITION_FILES[rule]
            _, usable = _stage_position_files(directory, pattern)
            if len(usable) != 1:
                blocked.append(f"{output} (needs one readable {pattern})")
                continue
            try:
                _validate_stage_positions(usable[0], rule)
            except (csv.Error, OSError, ValueError, TypeError, OverflowError) as error:
                source = raw_data_dir.source if isinstance(raw_data_dir, StagePositionDirectory) else usable[0]
                blocked.append(f"{output} (invalid {source}: {error})")
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot refresh {', '.join(sorted(required))}. {error}. No jobs were started.") from error
    if blocked:
        raise ValueError(f"Cannot refresh {', '.join(sorted(blocked))} in {directory}. No jobs were started.")


def signed_curvature_check(workflow, project_dir, signed_fname, ventral):
    """Check scheduled and retained signed results, even for a deleted curvature file."""
    # Keep project_dir for existing template copies. Snakemake creates the active persistence
    # store after parsing the Snakefile, relative to the working directory of this invocation.
    # Check once during dry-run input expansion or in onstart for a real run.
    # Older template copies use check directly as a groupid input.
    checked = False

    def check(wildcards=None, groupid=None):
        nonlocal checked
        if not checked or wildcards is None:
            check_signed_curvature_ventral(workflow.persistence.dag, signed_fname, ventral)
            checked = True
        return []

    return check


def deferred_ventral_inputs(check):
    """Dry runs skip onstart, so check their plan on the second input expansion."""
    from snakemake.logging import logger

    # Snakemake 7.32 sets logger.dryrun before parsing the Snakefile. In real runs a
    # groupid input marks the job as updated and drops --allowed-rules from its subprocess.
    if not check or not logger.dryrun:
        return []
    expanded = False

    def validate(wildcards):
        nonlocal expanded
        if expanded:
            check(wildcards)
        expanded = True
        return []

    # In 7.32 a groupid input requests a second pass after job selection. Ungrouped cluster jobs
    # never get a groupid, but Snakemake still re-evaluates the ordinary input on that pass.
    return [validate, lambda wildcards, groupid: []]


def _check_retained_signed_outputs(persistence, retained, live_inputs, signed_fname):
    """Compare records along retained signed branches, including intermediates deleted since the run."""
    from snakemake.io import IOFile

    records = {f: persistence.metadata(f) for rule in retained for f in rule.output}
    # A template switch can change the signed CSV name without changing any of its
    # consumers' output names. Follow the actual inputs even after the CSV was deleted.
    inputs = {f: record.get('input', []) for f, record in records.items()}
    curvatures = {signed_fname}
    for rule in retained:
        if signed_fname not in rule.input:
            continue
        for path in {p for f in rule.output for p in inputs[f]} - curvatures:
            if Path(path).match('skeleton_spline_K*_signed.csv'):
                curvatures.add(path)
                records[IOFile(path, rule=rule)] = persistence.metadata(path)

    for source, record in records.items():
        # E.g. the figure and Hilbert files must agree on signed curvature, while
        # signed speed depends on the annotation, not directly on curvature.
        consumers = {f for f in inputs if source in inputs[f]}
        checksums = {f: records[f]['input_checksums'][source] for f in consumers
                     if source in records[f].get('input_checksums', {})}
        if len(set(checksums.values())) > 1:
            raise ValueError(f"Conflicting checksums for {source} in the records of {', '.join(sorted(checksums))}. "
                             "Check ventral and rebuild the affected outputs. No jobs were started.")

        # A run from another working directory can replace a file without updating this
        # store's completion time. Check what the scheduled job will actually read.
        finished = record.get('endtime')
        reading = source in live_inputs
        if reading:
            if not osp.isfile(source):
                raise ValueError(f"Cannot verify signed input {source}. Expected a regular file. No jobs were started.")
            mtime = osp.getmtime(source)
            # Snakemake 7.32 records the output mtime as endtime. A newer input
            # can invalidate consumers even if its producer's record is missing.
            finished = mtime if finished is None else max(finished, mtime)
        older = {f for f in consumers if finished is not None and records[f].get('endtime') is not None
                 and records[f]['endtime'] < finished}
        if not older and not reading:
            continue
        # A replacement can exceed Snakemake's automatic checksum size limit.
        current = source.checksum(force=True) if checksums and osp.isfile(source) else None
        if reading and checksums and current not in checksums.values():
            raise ValueError(f"Checksum of {source} disagrees with the records of {', '.join(sorted(checksums))}. "
                             "Check ventral and rebuild the affected outputs. No jobs were started.")

        # Snakemake 7.32 omits checksums for inputs >= 100 kB. Use recorded completion
        # times, but allow a rerun with demonstrably identical input.
        if older and current is None:
            # A later consumer's record can still identify a deleted input.
            current = next((v for f, v in checksums.items() if records[f].get('endtime', 0) >= finished), None)
        stale = sorted(f for f in older if current is None or checksums.get(f) != current)
        if stale:
            raise ValueError(f"Cannot verify ventral consistency for {', '.join(stale)}. These outputs predate "
                             f"their input {source}. Restore the inputs and rebuild the affected outputs. "
                             "No jobs were started.")
    return curvatures


def _check_inversion_file(persistence, signed, required):
    """Only trust a replaced CSV if an earlier consumer confirms it is byte-identical."""
    finished = persistence.metadata(signed).get('endtime')
    mtime = osp.getmtime(signed)
    if finished is None or mtime == finished:
        return
    # Even when every consumer will rerun, its old checksum can identify the
    # inversion made by this run directory, before the file was replaced.
    records = (persistence.metadata(f) for rule in required if signed in rule.input for f in rule.output)
    previous = {r['input_checksums'][signed] for r in records if signed in r.get('input_checksums', {})
                and finished <= r.get('endtime', 0) < mtime}
    if not previous or previous != {signed.checksum(force=True)}:
        raise ValueError(f"Cannot verify ventral side for {signed}. Its modification time differs from the "
                         "invert_curvature_sign record. Rerun invert_curvature_sign and its dependents. "
                         "No jobs were started.")


def check_signed_curvature_ventral(dag, signed_fname, ventral):
    """Reject partial curvature refreshes and stale outputs made with a different side."""
    import networkx as nx

    # The behavior rules have fixed filenames. Use their declarations because missing inputs
    # and --allowed-rules can remove whole branches from the DAG, even for a requested target.
    graph = nx.DiGraph()
    graph.add_nodes_from(dag.workflow.rules)
    for rule in dag.workflow.rules:
        if rule.name == 'calculate_parameters':
            # Raw speed reads only stage positions. Keep its historical input in the Snakefile.
            continue
        inputs = set(rule.input)
        graph.add_edges_from((producer, rule) for producer in dag.workflow.rules
                             if not inputs.isdisjoint(producer.output))

    inversion = dag.workflow.get_rule('invert_curvature_sign')
    signed = nx.descendants(graph, inversion) | {inversion}
    targets = signed.intersection(job.rule for job in dag.targetjobs)
    if not targets:
        return
    required = targets.copy()
    for target in targets:
        required.update(signed & nx.ancestors(graph, target))
    scheduled = {job.rule for job in dag.needrun_jobs()}
    upstream = nx.ancestors(graph, inversion)
    relevant = upstream | required
    restarted = scheduled & relevant
    if restarted:
        names = ', '.join(sorted(rule.name for rule in restarted))
        if ventral not in ('left', 'right') and restarted & (upstream | {inversion}):
            raise ValueError(f"Cannot refresh behavior with {names} without invert_curvature_sign. "
                             "Set ventral to left or right in raw_data_config.yaml. No jobs were started.")
        # -R can schedule independent targets. Require every affected path, including
        # annotation -> signed speed -> figure when inversion itself is retained.
        affected_rules = restarted.copy()
        for rule in restarted:
            affected_rules.update(relevant & nx.descendants(graph, rule))
        planned = {(parent.rule, job.rule) for job in dag.needrun_jobs()
                   for parent in dag.dependencies[job] if parent.rule in scheduled}
        missing_edges = set(graph.subgraph(affected_rules).edges) - planned
        if missing_edges:
            dependencies = ', '.join(sorted(f"{a.name} -> {b.name}" for a, b in missing_edges))
            files = sorted({f for a, b in missing_edges for f in a.output if f in b.input})
            raise ValueError(f"Cannot restart {names} with ventral {ventral!r}. "
                             f"Missing scheduled dependencies: {dependencies}. Affected inputs: {', '.join(files)}. "
                             "Restore the missing inputs and allow all required rules. "
                             "No jobs were started.")

    retained = {rule for rule in required - scheduled if rule.output}
    if not retained:
        return
    persistence = dag.workflow.persistence
    live_inputs = {f for rule in required & scheduled for f in rule.input}
    if inversion in targets:
        live_inputs.add(signed_fname)
    curvatures = _check_retained_signed_outputs(persistence, retained, live_inputs, signed_fname)
    if signed_fname in live_inputs:
        _check_inversion_file(persistence, inversion.output[0], required)
    if ventral in ('left', 'right'):
        for path in sorted(curvatures):
            _check_recorded_ventral(persistence, path, ventral, retained, targets)


def _check_recorded_ventral(persistence, signed_fname, ventral, retained, targets):
    from wbfm.utils.projects.utils_snakemake_records import get_recorded_params

    recorded = get_recorded_params(persistence, signed_fname)
    if recorded is None or recorded == [repr(ventral)]:
        return
    if not any(param in ("'left'", "'right'") for param in recorded):
        # Legacy inversion rules recorded output_path alone. It says nothing about the side.
        logging.warning("Cannot verify ventral side for %s from legacy inversion parameters %r",
                        signed_fname, recorded)
        return
    if len(recorded) != 1:
        raise ValueError(f"Ambiguous ventral parameters for {signed_fname}: {recorded}. "
                         "Check the record for invert_curvature_sign. No jobs were started.")

    names = ', '.join(sorted(rule.name for rule in retained))
    affected = sorted(f for rule in retained | targets for f in rule.output)
    raise ValueError(f"Signed curvature {signed_fname} was recorded with ventral {recorded[0]}, now {ventral!r}. "
                     f"Snakemake did not schedule {names}. Affected outputs: {', '.join(affected)}. "
                     "Restore the inputs and allow all required rules or correct the ventral setting. "
                     "No jobs were started.")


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
