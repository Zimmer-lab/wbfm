"""Zip the raw segmentation (1-segmentation/masks.zarr folder) of already existing projects into masks.zarr.zip

New projects produce masks.zarr.zip directly; this converts older projects to the same format, which is one file
instead of very many. For each project:
  1. zips the folder that output_masks (in 1-segmentation/segment_config.yaml) points to
  2. checks that the zip contains everything in the folder
  3. updates the segmentation config (output_masks) to point to the zip, and checks that it was saved
  4. so that snakemake (with a refreshed snakefile) does not re-run segmentation or the later steps (e.g. tracking),
     which now use the zip instead of the folder: gives the zip the modification time of the folder, and updates
     snakemake's records (snakemake/.snakemake/metadata): the folder is replaced by the zip in the input files of the
     later steps, and the record of segmentation is copied from the folder to the zip
  5. deletes the folder
With --fixed-outputs, convert the local 1-segmentation/masks.zarr used by the alternative Snakefiles even if the
project selects another store. That selection is preserved. For an already zipped borrowed store, only the borrowing
project's Snakemake input records are updated.
If the folder was already zipped but the config still points to the folder, only the config is updated. If this
crashed partway through, running it again finishes the conversion.

Projects that are already zipped, or that have no finished segmentation (no metadata), are skipped. Projects whose
unzipped masks are outside the project folder (e.g. a copied project pointing to the original's masks) are skipped,
because zipping them would break the project that owns them; copies outside of --target are not detected.
A segmentation config that points to another project (remote segmentation) is converted by whichever project that
uses it is processed first; this also changes the other project, even if it is outside of --target. Snakemake's
records of the other project are only updated when it is processed itself (also if it is already zipped).

NOTE: after this, the project needs a version of wbfm that reads the raw segmentation read-only (older versions open
it in 'r+' mode, which fails for a zip).
NOTE: the projects' own snakemake/pipeline.smk is not changed. Old copies declare masks.zarr as the output of
segmentation; for an already finished project this is only a problem if snakemake is re-run on it. To prevent
snakemake from then deleting 1-segmentation/metadata.pickle and trying to re-run segmentation, wbfm crashes snakemake
while it reads such an outdated snakefile (see wbfm.utils.projects.utils_snakemake_compatibility). Refresh the
snakefile (wbfm.utils.projects.utils_project.refresh_snakemake_folder) if you need to re-run snakemake on a project,
but only after zipping: with a refreshed snakefile and no records written by this script, snakemake re-runs segmentation
(e.g. after project_config.yaml was touched) and deletes the masks. refresh_snakemake_folder refuses such projects.
Snakefiles from before 2024-01-23 are not detected, and can still delete the segmentation.

Projects are searched for up to --max-depth folder levels below --target (default 2, e.g. target/group/project).

Example:
    python -m wbfm.scripts.hardcoded_protocols.fix_old_projects.zip_raw_segmentation \
        --target /lisc/data/scratch/neurobiology/zimmer/wbfm/test_projects --dryrun
    python -m wbfm.scripts.hardcoded_protocols.fix_old_projects.zip_raw_segmentation \
        --target /path/to/single/project/project_config.yaml
"""

import argparse
import os
import re
import shutil
from typing import List, Optional

from wbfm.utils.external.utils_zarr import (get_zipped_zarr_path, get_unzipped_zarr_path, is_zarr_folder,
                                           zip_raw_data_zarr)
from wbfm.utils.general.utils_filenames import is_absolute_in_any_os
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.utils.projects.utils_project import iter_project_configs
from wbfm.utils.projects.utils_snakemake_compatibility import _fixed_mask_paths
from wbfm.utils.projects.utils_snakemake_records import _get_snakemake_mtime, _set_mtime, _get_record_fname, \
    update_snakemake_input_records, copy_snakemake_output_record, _check_snakemake_records, \
    _get_snakemake_lock_files, _is_same_path
from wbfm.utils.segmentation.util.utils_paths import project_owns_path
from wbfm.utils.segmentation.util.utils_pipeline import zip_mask_folder_and_update_config, \
    update_output_masks_in_config


def _update_snakemake_state(project_dir: str, mask_dir: str, mask_zip: str, zip_mtime: Optional[float],
                            dryrun: bool) -> List[str]:
    """
    So that snakemake (with a refreshed snakefile) does not re-run the later steps, which now use the zip instead of
    the folder: sets the time of the zip, and updates snakemake's records. Returns a description of what was (or, if
    dryrun, would be) changed
    """
    changes = []
    if zip_mtime is not None and os.stat(mask_zip).st_mtime != zip_mtime:
        changes.append("time of the zip")
        if not dryrun:
            _set_mtime(mask_zip, zip_mtime)
    num_copied = len(copy_snakemake_output_record(project_dir, mask_dir, dryrun=dryrun))
    if num_copied:
        changes.append(f"snakemake output records: {num_copied}")
    num_updated = len(update_snakemake_input_records(project_dir, mask_dir, dryrun=dryrun))
    if num_updated:
        changes.append(f"snakemake input records: {num_updated}")
    return changes


def _finish_converted_project(project_dir: str, mask_dir: str, mask_zip: str, metadata_fname: Optional[str],
                              dryrun: bool, interrupted: bool) -> List[str]:
    """
    For a project whose masks are already zipped: finishes the conversion if it was interrupted (e.g. a leftover
    folder), or if snakemake's records were not updated. Finished conversions, and projects segmented by the new
    pipeline, are not changed. Note: projects without snakemake records that were zipped in another way can't be
    detected; their zip may look newer than the later steps to snakemake
    """
    needs_records = copy_snakemake_output_record(project_dir, mask_dir, dryrun=True) or \
        update_snakemake_input_records(project_dir, mask_dir, dryrun=True)
    if not interrupted and not needs_records:
        return []
    _check_snakemake_records(project_dir, mask_dir)
    # The zip must not look newer than the outputs of the later steps. The folder (if it is complete), and
    # metadata.pickle (an input of all later steps that use the masks) are safe; never make the zip newer
    candidate_mtimes = [os.stat(mask_zip).st_mtime]
    if os.path.isdir(mask_dir):
        candidate_mtimes.append(_get_snakemake_mtime(mask_dir))
    elif metadata_fname is not None and os.path.isfile(metadata_fname):
        candidate_mtimes.append(os.stat(metadata_fname).st_mtime)
    return _update_snakemake_state(project_dir, mask_dir, mask_zip, min(candidate_mtimes), dryrun)


def _describe(changes: List[str], dryrun: bool) -> str:
    if not changes:
        return ""
    return f" ({'would change' if dryrun else 'changed'}: {', '.join(changes)})"


def _configured_entries(segment_cfg, configured: str) -> List[str]:
    """
    For a relative output_masks, the configured entry joined to the project without following a symlink at its last
    component, in the native spelling and with Windows separators converted (resolve_relative_path follows symlinks
    for relative paths, so the resolved path alone may already be the link's target).
    Absolute paths give []: their mount translation does not follow symlinks, so the resolved path is checked.
    Raises ValueError for '.' or '..' components, which wbfm never writes.
    """
    if is_absolute_in_any_os(configured):
        return []
    if any(p in ('.', '..') for p in re.split(r'[\\/]+', configured)):
        raise ValueError(f"output_masks contains '.' or '..' ({configured}); set it to the folder's direct path")
    project_dir = str(segment_cfg.project_dir)
    native = os.path.join(project_dir, configured.rstrip(os.sep + (os.altsep or '')))
    # A leading separator of a Windows-style relative spelling stays below the project, as for the resolver
    converted = os.path.join(project_dir, configured.replace('\\', '/').strip('/'))
    return [native, converted]


def zip_raw_segmentation_of_project(project_config_fname, dryrun=False, fixed_outputs=False) -> str:
    """Returns a short status string"""
    cfg = ModularProjectConfig(str(project_config_fname))
    # The project that runs snakemake, and so has the snakemake records
    project_dir = os.path.dirname(os.path.abspath(str(project_config_fname)))
    segment_cfg = cfg.get_segmentation_config()
    mask_fname = segment_cfg.resolve_relative_path_from_config('output_masks')
    metadata_fname = segment_cfg.resolve_relative_path_from_config('output_metadata')

    if fixed_outputs:
        fixed_dir, metadata_fname = _fixed_mask_paths(project_dir)
        if (os.path.realpath(segment_cfg.project_dir) != os.path.realpath(project_dir) or
                mask_fname is None or not _is_same_path(get_unzipped_zarr_path(mask_fname), fixed_dir)):
            # There is no config to update for an unselected original segmentation.
            segment_cfg = None
            mask_fname = fixed_dir + '.zip' if os.path.isfile(fixed_dir + '.zip') else fixed_dir
    if mask_fname is None:
        return "skipped: no output_masks in segmentation config"
    # E.g. a trailing slash would make the symlink check below follow the link; also configs written on Windows
    mask_fname = os.path.normpath(mask_fname.replace('\\', '/'))
    # resolve_relative_path follows a symlink at the last component, so the unresolved entry is also checked below
    try:
        configured_entries = (_configured_entries(segment_cfg, str(segment_cfg.config['output_masks']))
                              if segment_cfg else [])
        entry_problem = None
    except ValueError as e:
        configured_entries, entry_problem = [], str(e)
    mask_dir, mask_zip = get_unzipped_zarr_path(mask_fname), get_zipped_zarr_path(mask_fname)

    # Note: for remote segmentation (config in another project), the masks belong to the other project
    owner_dir = os.path.realpath(segment_cfg.project_dir if segment_cfg else project_dir)
    # Also check the project that owns the masks: its jobs may be reading the masks folder
    for locked_dir in dict.fromkeys([project_dir, owner_dir]):
        lock_files = _get_snakemake_lock_files(locked_dir)
        if lock_files:
            return f"skipped, PROBLEM: snakemake may be running on {locked_dir} (locks: {lock_files}); if it is " \
                   f"not, remove the locks using snakemake --unlock"
    borrowed_zip = os.path.realpath(project_dir) != owner_dir or not project_owns_path(project_dir, mask_zip)
    if borrowed_zip and os.path.isfile(mask_zip):
        # The owner already published the archive. Its timestamp and config are shared by other projects.
        _check_snakemake_records(project_dir, mask_dir, inputs_only=True)
        changed = update_snakemake_input_records(project_dir, mask_dir, dryrun=dryrun)
        if changed:
            return f"{'DRYRUN: would finish' if dryrun else 'finished'} conversion: {mask_zip}" \
                   f"{_describe([f'snakemake input records: {len(changed)}'], dryrun)}"
        return f"skipped: already zipped ({mask_zip})"
    if os.path.realpath(project_dir) != owner_dir:
        owner_note = f". NOTE: these masks belong to {owner_dir}; also run this with --target '{owner_dir}' (also if it " \
                     f"is already zipped), which updates its snakemake records, before running snakemake there"
    else:
        owner_note = ""
    # The masks must belong to the project of the segmentation config
    if os.path.commonpath([os.path.realpath(mask_fname), owner_dir]) != owner_dir:
        return f"skipped, PROBLEM: masks are outside of the project ({os.path.realpath(mask_fname)} is not in " \
               f"{owner_dir}); zip them via the project that owns them"

    if mask_fname.endswith('.zip'):
        if not os.path.isfile(mask_fname):
            return f"skipped, PROBLEM: config points to a zip that does not exist ({mask_fname})"
        has_leftover_folder = os.path.exists(mask_dir)
        changes = _describe(_finish_converted_project(project_dir, mask_dir, mask_zip, metadata_fname, dryrun,
                                                      interrupted=has_leftover_folder), dryrun)
        if has_leftover_folder:
            return f"skipped, PROBLEM: already zipped, but a leftover folder exists and can be deleted " \
                   f"({mask_dir}){changes}"
        if changes:
            return f"{'DRYRUN: would finish' if dryrun else 'finished'} conversion: {mask_fname}{changes}"
        return f"skipped: already zipped ({mask_fname})"

    if not os.path.isdir(mask_fname):
        if os.path.isfile(mask_zip):
            # Already zipped, but the config was not updated. Check the records before changing it
            _check_snakemake_records(project_dir, mask_dir)
            if not dryrun:
                update_output_masks_in_config(segment_cfg, mask_zip)
            changes = _describe(_finish_converted_project(project_dir, mask_dir, mask_zip, metadata_fname, dryrun,
                                                          interrupted=True), dryrun)
            return f"{'DRYRUN: would update' if dryrun else 'updated'} config: {mask_zip} (the folder no longer " \
                   f"exists){changes}{owner_note}"
        return f"skipped: no segmentation found ({mask_fname})"
    if entry_problem is not None:
        return f"skipped, PROBLEM: {entry_problem}"
    linked = [path for path in [mask_fname] + configured_entries if os.path.islink(path)]
    if linked:
        return f"skipped, PROBLEM: masks folder is a symlink ({linked[0]} -> {os.path.realpath(mask_fname)})"
    if not is_zarr_folder(mask_fname):
        return f"skipped, PROBLEM: not a zarr folder ({mask_fname})"
    if metadata_fname is None or not os.path.exists(metadata_fname):
        return f"skipped: segmentation may be unfinished (no metadata at {metadata_fname})"

    # Before changing anything
    _check_snakemake_records(project_dir, mask_dir)
    if dryrun:
        changes = _update_snakemake_state(project_dir, mask_dir, mask_zip, None, dryrun=True)
        return f"DRYRUN: would zip {mask_fname} -> {mask_zip}{_describe(changes, True)}{owner_note}"
    folder_mtime = _get_snakemake_mtime(mask_fname)
    all_changes = []

    def _before_deleting_folder(zip_fname):
        # Before deleting the folder, so that running this again after a crash finishes it
        # Readable by the same users as the rest of the project
        shutil.copymode(metadata_fname, zip_fname)
        all_changes.extend(_update_snakemake_state(project_dir, mask_dir, zip_fname, folder_mtime, dryrun=False))
    if segment_cfg is None:
        zip_raw_data_zarr(mask_dir, delete_original=False)
        _before_deleting_folder(mask_zip)
        shutil.rmtree(mask_dir)
    else:
        zip_mask_folder_and_update_config(segment_cfg, mask_fname, before_deleting_folder=_before_deleting_folder)
    return f"zipped: {mask_zip}{_describe(all_changes, False)}{owner_note}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--target', required=True,
                        help="project_config.yaml, a project folder, or a folder containing project folders")
    parser.add_argument('--max-depth', type=int, default=2,
                        help="How many folder levels below target to search for projects (default: 2)")
    parser.add_argument('--dryrun', action='store_true', help="Only print what would be done")
    parser.add_argument('--fixed-outputs', action='store_true',
                        help="Convert the alternative workflow's fixed local masks.zarr and preserve any other selection")
    args = parser.parse_args()

    all_status = {}
    search_errors = []
    for project_config_fname in iter_project_configs(args.target, max_depth=args.max_depth, errors=search_errors):
        project_dir = project_config_fname.parent
        print(f"Processing {project_dir}")
        try:
            status = zip_raw_segmentation_of_project(project_config_fname, dryrun=args.dryrun,
                                                     fixed_outputs=args.fixed_outputs)
        except Exception as e:
            # E.g. permission errors; the zip -> config -> delete order means a crash leaves a readable project
            status = f"FAILED: {type(e).__name__}: {e}"
        print(f"    {status}")
        all_status[project_dir] = status
    num_projects = len(all_status)
    for folder, error in search_errors:
        all_status[folder] = f"FAILED: could not search folder ({error})"
    if len(all_status) == 0:
        print(f"WARNING: no projects found in {args.target} (searched {args.max_depth} folder levels; "
              f"see --max-depth)")

    print(f"\nSummary ({num_projects} projects, {len(search_errors)} folders that could not be searched):")
    for prefix in ['zipped', 'finished conversion', 'updated config', 'DRYRUN', 'skipped:', 'skipped, PROBLEM',
                   'FAILED']:
        n = sum(s.startswith(prefix) for s in all_status.values())
        if n > 0:
            print(f"    {prefix.rstrip(':')}: {n}")
    for project_dir, status in all_status.items():
        if status.startswith(('FAILED', 'skipped, PROBLEM')):
            print(f"    {project_dir}: {status}")


if __name__ == '__main__':
    main()
