"""
Snakemake's (7.32) records of a project (<project>/snakemake/.snakemake/metadata), for converting the raw segmentation of
old projects from the masks.zarr folder to masks.zarr.zip without snakemake re-running segmentation or the later steps

Used by wbfm/scripts/hardcoded_protocols/fix_old_projects/zip_raw_segmentation.py, and to check that a project was
converted before its snakefile is refreshed
"""
import json
import os
import shutil
from base64 import urlsafe_b64decode, urlsafe_b64encode
from typing import List, Optional


class ConflictingMaskRecord(OSError):
    """The workflow tracked a different raw mask store from the one configured now."""


def _snakemake_path(path: str) -> str:
    return os.path.normpath(path).replace(os.sep, '/')


def _get_snakemake_mtime(fname: str) -> float:
    """The modification time that snakemake (7.32) uses for a file, or for a directory() output folder"""
    timestamp_fname = os.path.join(fname, '.snakemake_timestamp')
    if os.path.isdir(fname) and os.path.isfile(timestamp_fname):
        return os.stat(timestamp_fname).st_mtime
    return os.stat(fname).st_mtime


def _set_mtime(fname: str, mtime: float) -> None:
    os.utime(fname, (os.stat(fname).st_atime, mtime))


def _is_same_path(path_a: str, path_b: str) -> bool:
    # The folder may not exist anymore, so compare the (resolved) parent folders
    return os.path.basename(os.path.normpath(path_a)) == os.path.basename(os.path.normpath(path_b)) and \
        os.path.realpath(os.path.dirname(os.path.normpath(path_a))) == \
        os.path.realpath(os.path.dirname(os.path.normpath(path_b)))


def _get_snakemake_metadata_dir(project_dir: str) -> str:
    return os.path.join(project_dir, 'snakemake', '.snakemake', 'metadata')


def _iter_snakemake_record_files(project_dir: str):
    """Snakemake (7.32) stores the record of an output in <project>/snakemake/.snakemake/metadata, in subfolders if the
    (encoded) path of the output is too long for one file name. Raises if a folder can't be listed, because records in it
    would be missed (snakemake itself may still read them, by name)"""
    metadata_dir = _get_snakemake_metadata_dir(project_dir)

    def _raise(e: OSError):
        raise IOError(f"Could not list the snakemake records in {e.filename}: {e}") from e
    try:
        os.lstat(metadata_dir)
    except FileNotFoundError:
        # E.g. snakemake was never run. Note: not e.g. a parent folder that can't be searched, or a link to storage
        # that is not mounted
        snakemake_dir = os.path.join(str(project_dir), 'snakemake')
        for folder in [snakemake_dir, os.path.join(snakemake_dir, '.snakemake'), metadata_dir]:
            if os.path.islink(folder) and not os.path.exists(folder):
                _raise(FileNotFoundError(2, "Link to a folder that does not exist (e.g. storage that is not mounted)",
                                         folder))
        return
    except OSError as e:
        _raise(e)
    for folder, _, fnames in os.walk(metadata_dir, onerror=_raise):
        for fname in sorted(fnames):
            # Record names are urlsafe base64, which has no '.'; others are temporary files (of snakemake, or .partial)
            if '.' not in fname:
                yield os.path.join(folder, fname)


def _get_record_output(project_dir: str, record_fname: str) -> Optional[str]:
    """The output (path) that a snakemake record file is for, as in snakemake.persistence.Persistence._record_path"""
    parts = os.path.relpath(record_fname, _get_snakemake_metadata_dir(project_dir)).split(os.sep)
    try:
        return urlsafe_b64decode(''.join(p[1:] if p.startswith('@') else p for p in parts)).decode()
    except (ValueError, UnicodeDecodeError):
        return None


def _get_record_fname(project_dir: str, output_fname: str) -> str:
    """Inverse of _get_record_output"""
    metadata_dir = _get_snakemake_metadata_dir(project_dir)
    max_len = os.pathconf(metadata_dir, 'PC_NAME_MAX') if os.name == 'posix' else 255
    if max_len == 0:
        max_len = 255
    b64_id = urlsafe_b64encode(str(output_fname).encode()).decode()
    chunks = [b64_id[i: i + max_len - 1] for i in range(0, len(b64_id), max_len - 1)]
    return os.path.join(metadata_dir, *['@' + c for c in chunks[:-1]], chunks[-1])


def _write_atomically(fname: str, write_func, like_fname: str) -> None:
    """Writes fname via a temporary file, with the permissions (and, if it exists, the time) of like_fname"""
    tmp_fname = fname + '.partial'
    write_func(tmp_fname)
    shutil.copymode(like_fname, tmp_fname)
    if os.path.exists(fname):
        old_stat = os.stat(fname)
        os.utime(tmp_fname, (old_stat.st_atime, old_stat.st_mtime))
    os.replace(tmp_fname, fname)


def update_snakemake_input_records(project_dir: str, mask_dir: str, dryrun: bool = False,
                                   metadata_fname: Optional[str] = None) -> List[str]:
    """
    Replaces folder inputs with the ZIP and fills in mask inputs previously represented by metadata alone.

    Snakemake (7.32, default --rerun-triggers) re-runs a job if its input files differ from the recorded ones, e.g.
    tracking after its input changed from masks.zarr to masks.zarr.zip.
    Returns the record files that were (or, if dryrun, would be) changed. Raises if a record can't be read, because
    snakemake would then re-run the later steps
    """
    changed = []
    for record_fname in _iter_snakemake_record_files(project_dir):
        try:
            with open(record_fname) as f:
                record = json.load(f)
        except (OSError, ValueError) as e:
            raise IOError(f"Could not read the snakemake record {record_fname}: {e}. If it is corrupt (e.g. empty after "
                          f"a crash), delete it; snakemake does the same") from e
        if not isinstance(record, dict):
            continue
        inputs = record.get('input')
        # Older templates hardcoded the pre-postprocessing masks as an output and/or input.
        rule = record.get('rule')
        if rule in ('segmentation', 'alt_segmentation'):
            mask_paths = [_get_record_output(project_dir, record_fname)]
        elif rule in ('build_frame_objects', 'match_frame_pairs') and isinstance(inputs, list):
            mask_paths = inputs
        else:
            mask_paths = []
        for path in mask_paths:
            if isinstance(path, str) and os.path.normpath(path).endswith(('.zarr', '.zarr.zip')):
                if not (_is_same_path(path, mask_dir) or _is_same_path(path, mask_dir + '.zip')):
                    raise ConflictingMaskRecord(f"{rule} recorded {path}, but the configured masks are {mask_dir}")
        if not isinstance(inputs, list):
            continue
        new_inputs = [_snakemake_path(x) + '.zip' if isinstance(x, str) and _is_same_path(x, mask_dir) else x
                      for x in inputs]
        # A finished local folder could be represented by metadata alone. Only the frame and
        # match rules that consume that metadata acquire the ZIP as an additional input.
        if (metadata_fname and record.get('rule') in ('build_frame_objects', 'match_frame_pairs')
                and not any(isinstance(x, str) and _is_same_path(x, mask_dir + '.zip') for x in new_inputs)):
            for path in inputs:
                if isinstance(path, str) and _is_same_path(path, metadata_fname):
                    # Preserve the mount spelling used by this workflow's records.
                    relative_zip = os.path.relpath(mask_dir + '.zip', os.path.dirname(metadata_fname))
                    new_inputs.append(_snakemake_path(os.path.join(os.path.dirname(path), relative_zip)))
                    break
        if new_inputs == inputs:
            continue
        changed.append(record_fname)
        if dryrun:
            continue
        # Snakemake compares the record with the sorted input files of the job
        record['input'] = sorted(new_inputs)

        def _write(fname, record=record):
            with open(fname, 'w') as f:
                json.dump(record, f)
        _write_atomically(record_fname, _write, like_fname=record_fname)
    return changed


def copy_snakemake_output_record(project_dir: str, mask_dir: str, dryrun: bool = False) -> List[str]:
    """
    Copies snakemake's record of the segmentation job from the masks folder (output) to the zip

    Snakemake uses the input checksums recorded for all outputs of a job to not re-run it if an input is newer but
    unchanged (e.g. a rewritten project_config.yaml); an output without a record (the zip) disables this.
    Returns the record files that were (or, if dryrun, would be) created
    """
    created = []
    for record_fname in _iter_snakemake_record_files(project_dir):
        output_fname = _get_record_output(project_dir, record_fname)
        if output_fname is None or not _is_same_path(output_fname, mask_dir):
            continue
        # The same spelling of the path as snakemake uses
        zip_record_fname = _get_record_fname(project_dir, _snakemake_path(output_fname) + '.zip')
        if os.path.exists(zip_record_fname):
            continue
        created.append(zip_record_fname)
        if dryrun:
            continue
        os.makedirs(os.path.dirname(zip_record_fname), exist_ok=True)
        _write_atomically(zip_record_fname, lambda fname: shutil.copy2(record_fname, fname), like_fname=record_fname)
    return created


def _check_snakemake_records(project_dir: str, mask_dir: str, metadata_fname: str) -> bool:
    """Check all records before migration and return whether any need to change."""
    to_write = update_snakemake_input_records(project_dir, mask_dir, dryrun=True, metadata_fname=metadata_fname) + \
        copy_snakemake_output_record(project_dir, mask_dir, dryrun=True)
    for record_fname in to_write:
        # The first existing folder (new records may need new subfolders)
        folder = os.path.dirname(record_fname)
        while not os.path.isdir(folder):
            folder = os.path.dirname(folder)
        if not os.access(folder, os.W_OK):
            raise PermissionError(f"Can't write snakemake records in {folder} (e.g. snakemake was run by another "
                                  f"user)")
    return bool(to_write)


def _get_snakemake_lock_files(project_dir: str) -> list:
    lock_dir = os.path.join(project_dir, 'snakemake', '.snakemake', 'locks')
    return sorted(os.listdir(lock_dir)) if os.path.isdir(lock_dir) else []


def segmentation_records_need_zip_conversion(project_dir: str, mask_dir: Optional[str] = None,
                                            metadata_fname: Optional[str] = None) -> bool:
    """
    True if snakemake's records of the project still refer to the (zipped) masks folder: the zip has no record of its
    own, or later steps record the folder as their input. A refreshed snakefile would then re-run these steps, and
    segmentation (deleting the masks) e.g. after project_config.yaml was touched. Raises if a record can't be read
    """
    if mask_dir is None:
        from wbfm.utils.projects.utils_snakemake_compatibility import get_local_segmentation_paths
        paths = get_local_segmentation_paths(project_dir)
        if paths is None:
            return False
        mask_dir, _, metadata_fname = paths
    return bool(copy_snakemake_output_record(str(project_dir), mask_dir, dryrun=True) or
                update_snakemake_input_records(str(project_dir), mask_dir, dryrun=True, metadata_fname=metadata_fname))
