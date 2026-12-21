"""
Checks that a project's own copy of the snakemake pipeline (<project>/snakemake/pipeline.smk) works with this version
of wbfm

Each project keeps its own copy of the pipeline (and of RUNME.sh), so changes to the pipeline templates do not reach
already existing projects. These checks instead live in the installed wbfm code, which every version of pipeline.smk
imports and runs while snakemake parses it.
"""
import os
import shlex
import sys
from contextvars import ContextVar
from typing import List, Optional, Tuple

from wbfm.utils.external.utils_yaml import load_config
from wbfm.utils.segmentation.util.utils_paths import (
    owns_segmentation_outputs, owns_trace_outputs, segmentation_output_paths)

# The segmentation masks that old pipelines declare as an (unzipped) folder; new pipelines use masks.zarr.zip
_RAW_MASKS_FOLDER_IN_SNAKEFILE = '1-segmentation/masks.zarr'
_RAW_MASKS_ZIP_IN_SNAKEFILE = '1-segmentation/masks.zarr.zip'
# Pipelines from before 2024-02 instead read the path of the masks from this key of snakemake_config.yaml
_RAW_MASKS_KEY_IN_SNAKEMAKE_CONFIG = 'output_1_dir'

# Set on the snakemake workflow once it was checked, so that it is checked (and warns) only once
_CHECKED_ATTRIBUTE = '_wbfm_checked_raw_masks_compatibility'

# Step 3b only plans and touches the completed extraction. Old Snakefiles are
# checked during parsing, even for these calls with Snakemake hooks disabled.
recording_curated_traces = ContextVar('recording_curated_traces', default=None)


class OutdatedSnakefileError(RuntimeError):
    pass


def _fixed_mask_paths(project_dir: str) -> Tuple[str, str]:
    return (os.path.join(project_dir, _RAW_MASKS_FOLDER_IN_SNAKEFILE),
            os.path.join(project_dir, '1-segmentation', 'metadata.pickle'))


def _project_mask_paths(project_dir: str) -> Tuple[str, str, bool]:
    """Configured mask folder, metadata and whether step 1 may write them."""
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    config_file = os.path.join(project_dir, 'project_config.yaml')
    cfg = ModularProjectConfig(config_file) if os.path.isfile(config_file) else None
    if cfg is not None and (cfg.config.get('subfolder_configs') or {}).get('segmentation'):
        segment = cfg.get_segmentation_config()
        folder, _, metadata = segmentation_output_paths(segment)
        return folder, metadata, owns_segmentation_outputs(project_dir, segment)
    # Older project configs do not always specify the segmentation subconfig.
    return (*_fixed_mask_paths(project_dir), True)


def get_raw_masks_folders_expected_by_snakefile(snakefile: str, snakemake_config: Optional[dict] = None) -> List[str]:
    """
    The (unzipped) raw segmentation folders that the snakefile declares, relative to the project folder

    Empty for current snakefiles, which declare masks.zarr.zip. Very old snakefiles read the path from their
    snakemake_config.yaml; pass snakemake_config to use that instead of the file next to the snakefile
    """
    with open(snakefile) as f:
        content = f.read()
    expected_folders = []
    if _RAW_MASKS_FOLDER_IN_SNAKEFILE in content and _RAW_MASKS_ZIP_IN_SNAKEFILE not in content:
        expected_folders.append(_RAW_MASKS_FOLDER_IN_SNAKEFILE)
    if 'masks=directory(mask_output)' in content:
        project_dir = os.path.dirname(os.path.dirname(os.path.abspath(snakefile)))
        folder, _, _ = _project_mask_paths(project_dir)
        expected_folders.append(os.path.relpath(folder, project_dir))
    if _RAW_MASKS_KEY_IN_SNAKEMAKE_CONFIG in content:
        if snakemake_config is None:
            snakemake_config_fname = os.path.join(os.path.dirname(snakefile), 'snakemake_config.yaml')
            if os.path.isfile(snakemake_config_fname):
                snakemake_config = load_config(snakemake_config_fname)
        value = (snakemake_config or {}).get(_RAW_MASKS_KEY_IN_SNAKEMAKE_CONFIG)
        values = [value] if isinstance(value, str) else list(value or [])
        for folder in values:
            if isinstance(folder, str) and not folder.endswith('.zip') and folder not in expected_folders:
                expected_folders.append(folder)
    return expected_folders


_ZIP_SCRIPT_MODULE = 'wbfm.scripts.hardcoded_protocols.fix_old_projects.zip_raw_segmentation'


def get_unfinished_zip_conversion(project_dir: str, alternative_pipeline: Optional[str] = None) -> Optional[str]:
    """
    Why the project's raw segmentation must be converted (by zip_raw_segmentation.py) before its snakefile is
    refreshed, or None if it need not be

    The current snakefiles declare 1-segmentation/masks.zarr.zip as an output of segmentation. If snakemake has no
    record of it (the script copies the record of the masks.zarr folder), snakemake re-runs segmentation whenever e.g.
    project_config.yaml was touched, deleting the masks; if the later steps record the folder as their input, they are
    re-run. This is the case for a finished but unzipped segmentation, and for a zip whose records were not updated
    (e.g. zipped via another project that uses this segmentation, or an interrupted conversion)
    """
    from wbfm.utils.projects.utils_snakemake_records import (
        segmentation_records_need_zip_conversion, update_snakemake_input_records)
    folder, metadata, owned = _project_mask_paths(project_dir)
    uses_fixed_outputs = alternative_pipeline in ('barlow_tracklets', 'non_equidistant_kymograph')
    # A custom alternative may declare the configured masks as outputs even when they are borrowed.
    is_output = owned or (alternative_pipeline is not None and not uses_fixed_outputs)
    stores = [(folder, metadata, is_output, False)]
    fixed = _fixed_mask_paths(project_dir)
    if uses_fixed_outputs and (fixed != (folder, metadata) or not owned):
        # The alternative rules remove their fixed outputs before step 1 reads its configured outputs.
        stores.insert(0, (*fixed, True, True))
    for mask_dir, metadata_fname, is_output, fixed_outputs in stores:
        mask_zip = mask_dir + '.zip'
        if os.path.isfile(mask_zip):
            try:
                if is_output:
                    stale = segmentation_records_need_zip_conversion(project_dir, mask_dir)
                else:
                    # Only the downstream input records belong to the borrower.
                    stale = update_snakemake_input_records(project_dir, mask_dir, dryrun=True)
            except OSError as e:
                return f"could not check snakemake's records for {mask_zip} ({e})"
            if not stale:
                continue
            reason = f"snakemake's records were not updated for {mask_zip}"
        elif is_output and os.path.isdir(mask_dir) and os.path.isfile(metadata_fname):
            reason = f"the refreshed workflow could delete the unzipped segmentation at {mask_dir}"
        else:
            continue
        return f"{reason}. {how_to_zip_segmentation(project_dir, fixed_outputs)}"
    return None


def how_to_zip_segmentation(project_dir: str, fixed_outputs: bool = False) -> str:
    flag = ' --fixed-outputs' if fixed_outputs else ''
    return f"Finish the migration using: python -m {_ZIP_SCRIPT_MODULE} --target {shlex.quote(str(project_dir))}{flag}"


def _how_to_refresh_snakefile(project_dir: str, snakefile: str) -> str:
    try:
        with open(snakefile) as f:
            # Only used by the barlow_tracklets pipeline (all versions); there is no such marker for the others
            is_barlow_tracklets = 'df_tracks_embedding.h5' in f.read()
    except OSError:
        is_barlow_tracklets = False
    refresh = _how_to_refresh_snakefile_only(project_dir, is_barlow_tracklets)
    reason = get_unfinished_zip_conversion(project_dir, 'barlow_tracklets' if is_barlow_tracklets else None)
    if reason is not None:
        return f"{reason}. Then: {refresh}"
    return refresh


def _how_to_refresh_snakefile_only(project_dir: str, is_barlow_tracklets: bool) -> str:
    if is_barlow_tracklets:
        return (f"This looks like the barlow_tracklets pipeline; refresh it using: "
                f"from wbfm.utils.projects.utils_project import refresh_snakemake_folder; "
                f"refresh_snakemake_folder('{project_dir}', alternative_pipeline='barlow_tracklets')")
    return (f"Refresh it, e.g. using: from wbfm.utils.projects.utils_project import refresh_snakemake_folder; "
            f"refresh_snakemake_folder('{project_dir}'). Note that this copies the default pipeline; if this project "
            f"uses an alternative pipeline, pass e.g. alternative_pipeline='non_equidistant_kymograph' (a folder in "
            f"wbfm/alternative_project_defaults)")


def raise_if_project_snakefile_is_outdated(project_dir: str) -> None:
    """
    Raises if the project's snakefile declares the unzipped masks.zarr folder as the output of segmentation

    Such a snakefile would fail after segmentation finished, because segmentation now produces masks.zarr.zip
    Checks the snakefile that snakemake is running for this project, or <project>/snakemake/pipeline.smk if none
    """
    snakefile, snakemake_config = None, None
    workflow = _get_running_snakemake_workflow()
    if workflow is not None and _is_project_of_workflow(project_dir, workflow):
        snakefile, snakemake_config = _get_snakefile_and_config(workflow)
    if snakefile is None:
        snakefile = os.path.join(project_dir, 'snakemake', 'pipeline.smk')
    if os.path.isfile(snakefile) and get_raw_masks_folders_expected_by_snakefile(snakefile, snakemake_config):
        raise OutdatedSnakefileError(
            f"The snakefile {snakefile} is outdated: it expects segmentation to produce an unzipped masks.zarr "
            f"folder, but segmentation now produces masks.zarr.zip. {_how_to_refresh_snakefile(project_dir, snakefile)}")


def _get_running_snakemake_workflow():
    """The snakemake workflow that is being parsed or run in this process, if any"""
    # Only look at an already imported snakemake; never import it here
    snakemake_workflow_module = sys.modules.get('snakemake.workflow')
    if snakemake_workflow_module is None:
        return None
    # Set by snakemake (7.32) when the workflow is created, before the snakefile is parsed. Note that it stays set after
    # snakemake returns, if it was run within python
    return getattr(snakemake_workflow_module, 'workflow', None)


def _get_snakefile_and_config(workflow):
    """The main snakefile of the workflow, and the config that snakemake loaded (including e.g. --config overrides)"""
    snakefile = getattr(workflow, 'main_snakefile', None)
    snakemake_config = getattr(workflow, 'config', None)
    return (str(snakefile) if snakefile is not None else None,
            snakemake_config if isinstance(snakemake_config, dict) else None)


def _is_same_folder(folder_a: str, folder_b: str) -> bool:
    try:
        # Also handles e.g. the same storage mounted at two paths
        return os.path.samefile(folder_a, folder_b)
    except OSError:
        return os.path.realpath(folder_a) == os.path.realpath(folder_b)


def _is_project_of_workflow(project_dir: str, workflow) -> bool:
    """
    The project folder in pipeline.smk is the parent of the folder containing the snakefile, except in snakefiles
    from 2024-01-23..29, which read it from their snakemake_config.yaml
    """
    possible_project_dirs = []
    basedir = getattr(workflow, 'basedir', None)
    if basedir is not None:
        possible_project_dirs.append(os.path.dirname(str(basedir)))
    _, snakemake_config = _get_snakefile_and_config(workflow)
    if snakemake_config is not None and isinstance(snakemake_config.get('project_dir'), str):
        possible_project_dirs.append(os.path.abspath(snakemake_config['project_dir']))
    return any(_is_same_folder(str(project_dir), d) for d in possible_project_dirs)


def _is_called_while_parsing(workflow) -> bool:
    """
    True if called from within snakemake parsing the snakefile, i.e. Workflow.include (snakemake 7.32)

    Not e.g. in the rules that the snakefile runs, or after snakemake returned (if it was run within python)
    """
    include_code = getattr(getattr(type(workflow), 'include', None), '__code__', None)
    if include_code is None:
        return False
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_code is include_code:
            return True
        frame = frame.f_back
    return False


def _check_old_trace_rule(project_cfg, snakefile):
    """Older workflows lack the onstart check. Step 4 itself runs after Snakemake deletes the original tables."""
    with open(snakefile) as f:
        source = f.read()
    if 'rule extract_full_traces:' not in source or 'check_trace_mode(' in source:
        return
    configs = project_cfg.config.get('subfolder_configs') or {}
    if not configs.get('traces') or not configs.get('segmentation'):
        return
    segment = project_cfg.get_segmentation_config().config
    if segment.get('segmentation_type') == 'reference_propagation':
        from wbfm.pipeline.seed_traces import check_trace_mode
        traces = project_cfg.get_traces_config()
        if owns_trace_outputs(project_cfg.project_dir, traces):
            recording = recording_curated_traces.get() == os.path.realpath(project_cfg.project_dir)
            check_trace_mode(traces, segment, after_curation=recording)


def check_running_snakefile_is_compatible(project_dir_being_loaded: Optional[str], project_cfg=None) -> None:
    """
    If called while snakemake parses a project's pipeline.smk, crashes snakemake if that snakefile is too old for this
    version of wbfm

    Old snakefiles declare the raw segmentation as the 1-segmentation/masks.zarr folder (in the snakefile itself, or in
    its snakemake_config.yaml for snakefiles from before 2024-02). Always crashes for these: whenever snakemake decides
    to re-run segmentation (e.g. the folder was zipped to masks.zarr.zip, segmentation is unfinished, or simply
    project_config.yaml was changed), it deletes the old segmentation, and segmentation then refuses to run with this
    snakefile.

    Called when a ModularProjectConfig is created, which every version of pipeline.smk since 2024-01-23 does while it is
    parsed. Snakefiles from before that are not checked, and can still delete the segmentation. Only checks in the main
    snakemake process while it parses the snakefile, and only if project_dir_being_loaded is the project of the
    snakefile (e.g. not for a snakefile that is not a project pipeline).
    """
    if project_dir_being_loaded is None:
        return
    workflow = _get_running_snakemake_workflow()
    if workflow is None or getattr(workflow, _CHECKED_ATTRIBUTE, False):
        return
    # Each job runs snakemake again (mode 1: subprocess, 2: cluster), which parses the snakefile again. The main
    # process (mode 0) already checked, and may have already removed the outputs of the job
    if getattr(workflow, 'mode', 0) != 0:
        return
    if not _is_called_while_parsing(workflow):
        return
    project_dir = str(project_dir_being_loaded)
    if not _is_project_of_workflow(project_dir, workflow):
        return
    # Mark the workflow first, so that it is checked only once
    setattr(workflow, _CHECKED_ATTRIBUTE, True)
    snakefile, snakemake_config = _get_snakefile_and_config(workflow)
    if snakefile is None or not os.path.isfile(snakefile):
        return
    expected_folders = get_raw_masks_folders_expected_by_snakefile(snakefile, snakemake_config)
    if not expected_folders:
        if project_cfg is not None:
            _check_old_trace_rule(project_cfg, snakefile)
        return

    # Any run of an old snakefile may delete the segmentation: snakemake re-runs segmentation (deleting its outputs) not
    # only when asked to, but also e.g. after project_config.yaml was changed. Segmentation then refuses to run
    raw_masks_folder = os.path.join(project_dir, expected_folders[0])
    _, metadata_fname, _ = _project_mask_paths(project_dir)
    if os.path.isfile(raw_masks_folder + '.zip'):
        status = f"the segmentation was zipped to {raw_masks_folder}.zip"
    elif not os.path.isdir(raw_masks_folder):
        status = "segmentation did not run yet"
    elif not os.path.isfile(metadata_fname):
        status = f"segmentation is unfinished: {metadata_fname} does not exist"
    else:
        status = f"the segmentation in {raw_masks_folder} could be deleted"
    raise OutdatedSnakefileError(
        f"The snakefile {snakefile} is outdated and cannot be run with this version of wbfm ({status}). It expects "
        f"segmentation to produce an unzipped masks.zarr folder, but segmentation now produces masks.zarr.zip. "
        f"Whenever snakemake decides to re-run segmentation (e.g. after project_config.yaml was changed), it would "
        f"delete the old segmentation, and segmentation would then fail. Nothing was changed. "
        f"{_how_to_refresh_snakefile(project_dir, snakefile)}")
