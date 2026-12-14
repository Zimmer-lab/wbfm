import logging
import os
import pickle
import re
from contextlib import contextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

from wbfm.utils.external.custom_errors import UnknownValueError, RawDataFormatError


@contextmanager
def atomic_output_path(destination):
    """Publish a closed file by renaming it within the destination directory."""
    destination = Path(destination)
    # A fixed name, so that the file left by a killed writer is replaced by the next attempt
    temporary = destination.with_name(f'.{destination.name}.partial')
    temporary.unlink(missing_ok=True)
    with temporary.open('xb'):
        pass
    try:
        yield temporary
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def check_exists(abs_path, allow_overwrite):
    if Path(abs_path).exists():
        if allow_overwrite:
            logging.warning(f"Overwriting existing file at {abs_path}")
        else:
            raise FileExistsError


def resolve_mounted_path_in_current_os(raw_path: str, allow_only_parent_to_exist=True, verbose: int = 0) -> str:
    """
    Removes windows-specific mounted drive names (Y:, D:, etc.) and replaces them with the networked system equivalent
    Assumes that these mounting drives correspond to specific networked locations:
    - Y: -> /groups/zimmer
    - Z: -> /scratch or /lisc/data/scratch
    - S: -> /scratch or /lisc/data/scratch

    Does nothing if the path is relative

    Parameters
    ----------
    raw_path: str
        The raw path to resolve
    allow_only_parent_to_exist: bool
        If True, then only the parent directory needs to exist for the path to be considered valid (otherwise, the file itself must exist)
    verbose: int
        Verbosity level

    Note: This is specific to the Zimmer lab, as of Nov 2023
    """
    raw_path = str(raw_path)
    if not is_absolute_in_any_os(raw_path):
        return raw_path

    if verbose >= 2:
        print(f"Checking path {raw_path} on os {os.name}...")

    machine_is_linux = "ix" in os.name.lower()
    machine_is_windows = os.name.lower() == "windows" or os.name.lower() == "nt"

    # Check for the path already working
    if os.path.exists(raw_path):
        return raw_path

    # Check for unreachable local drives
    local_drives = ['C:', 'D:']
    if machine_is_linux:
        for drive in local_drives:
            if raw_path.startswith(drive):
                raise FileNotFoundError("File mounted to local drive; network system can't find it")

    # Swap mounted drive locations
    # Last updated: Oct 2025
    mounted_drive_pairs = [
        ('Y:', "/groups/zimmer"),
        ('Z:', "/lisc/data/scratch"),
        ('Z:', "/lisc/data/scratch/neurobiology"),
        ('Z:', "/lisc/data/scratch/neurobiology/zimmer"),
        ('S:', "/lisc/data/scratch"),
        ('S:', "/lisc/data/scratch/neurobiology"),
        ('S:', "/lisc/data/scratch/neurobiology/zimmer"),
        (r'//samba.lisc.univie.ac.at/scratch', "/lisc/data/scratch"),  # Mac
        ('/lisc/scratch', "/lisc/data/scratch")
    ]

    # Loop through drive name matches, and test each one
    for win_drive, linux_drive in mounted_drive_pairs:
        path_is_windows_style = raw_path.startswith(win_drive)
        path_is_linux_style = raw_path.startswith(linux_drive)

        path = None
        try:
            if machine_is_linux:
                if path_is_windows_style:
                    path = raw_path.replace(win_drive, linux_drive)
                    path = str(Path(path).resolve())
                    if verbose >= 2:
                        print(f"Converted windows style path {raw_path} to linux style {path}")
                elif path_is_linux_style:
                    # Then we're trying to fix the cluster renaming the partitions (currently, same fixing logic as above)
                    path = raw_path.replace(win_drive, linux_drive)
                    path = str(Path(path).resolve())
                    if verbose >= 2:
                        print(f"Converted linux style path {raw_path} to linux style {path}")
                    
            elif machine_is_windows and path_is_linux_style:
                path = raw_path.replace(linux_drive, win_drive)
                path = str(Path(path).resolve())
                if verbose >= 2:
                    print(f"Converted linux style path {raw_path} to windows style {path}")
            else:
                if verbose >= 2:
                    print(f"No conversion needed for path {raw_path} on os {os.name}")

            if path and (os.path.exists(path) or (allow_only_parent_to_exist and Path(path).parent.exists())):
                if verbose >= 1:
                    print(f"Successfully resolved {raw_path} to {path}")
                break
            else:
                if path and verbose >= 2:
                    print(f"Failed to resolve {raw_path} to {path} (path didn't exist), continuing...")
        except OSError:
            # Happens when the mounted drive name doesn't exist or has another error
            pass
    else:

        path = raw_path
        if verbose >= 1:
            print(f"Did not successfully resolve path; returning raw path: {raw_path}")

    # Final checks
    assert path is not None, f"Resolving path in OS failed; this shouldn't happen (raw_path: {raw_path})"

    return path


def is_absolute_in_any_os(raw_path: str) -> bool:
    is_abs = PurePosixPath(raw_path).is_absolute() or PureWindowsPath(raw_path).is_absolute()
    return is_abs


def correct_mounted_path_prefix(path: str, old_prefix='/lisc/scratch', new_prefix='/lisc/data/scratch'):
    path = str(path)
    if path.startswith(old_prefix):
        path = path.replace(old_prefix, new_prefix)
        updated_flag = True
    else:
        updated_flag = False
    return path, updated_flag


def update_paths_in_project(project_data, to_save=True, verbose=0, **kwargs):
    for k, v in project_data.project_config.config.items():
        is_updated = False
        v_new = None
        if isinstance(v, str):
            v_new, is_updated = correct_mounted_path_prefix(v, **kwargs)
        if is_updated and v_new is not None:
            project_data.project_config.config[k] = v_new
            message = f'Updated path for key {k} in project {project_data.project_dir}'
            if verbose >= 1:
                project_data.logger.warning(message)
            else:
                project_data.logger.info(message)

    if to_save:
        project_data.project_config.update_self_on_disk()


def pandas_read_any_filetype(filename, **kwargs):
    if filename is None:
        return None
    elif os.path.exists(filename):
        if filename.endswith('.h5'):
            return pd.read_hdf(filename, **kwargs)
        elif filename.endswith('.pickle'):
            return pickle_load_binary(filename, **kwargs)
        elif filename.endswith('.csv'):
            return pd.read_csv(filename, **kwargs)
        elif filename.endswith('.xlsx'):
            return pd.read_excel(filename, **kwargs)
        else:
            raise NotImplementedError
    else:
        logging.debug(f"Did not find file {filename}")
        return None


def read_if_exists(filename: str, reader=pandas_read_any_filetype, raise_warning=False, **kwargs):
    if filename is None:
        output = None
    elif os.path.exists(filename):
        try:
            output = reader(filename, **kwargs)
        except UnicodeDecodeError:
            logging.warning(f"Encountered unicode error; aborting read of {filename}")
            output = None
    else:
        output = None
    if output is None:
        msg = f"Did not find file {filename}"
        if raise_warning:
            logging.warning(msg)
            print(msg)
        else:
            logging.debug(msg)
    return output


def pickle_load_binary(fname, verbose=0):
    with open(fname, 'rb') as f:
        try:
            dat = pickle.load(f)
        except (ValueError, AttributeError):
            # Pickle saved in 3.8 has a new protocol
            import pickle5
            dat = pickle5.load(f)
        except ModuleNotFoundError:
            # Pandas 2.0.0 can break compatibility
            # https://stackoverflow.com/questions/75953279/modulenotfounderror-no-module-named-pandas-core-indexes-numeric-using-metaflo
            dat = pd.read_pickle(fname)
            # logging.warning(f"Using pandas to read pickle file {fname}; "
            #                 f"May have unknown format changes due to pandas version")

    if verbose >= 1:
        logging.info(f"Read from pickle file: {fname}")
    return dat


def lexigraphically_sort(strs_with_numbers):
    # From: https://stackoverflow.com/questions/35728760/python-sorting-string-numbers-not-lexicographically
    # Note: works with strings like 'neuron0' 'neuron10' etc.
    return sorted(sorted(strs_with_numbers), key=len)


def load_file_according_to_precedence(fname_precedence: list,
                                      possible_fnames: Dict[str, str],
                                      reader_func: callable = read_if_exists, recover_from_errors=True, dryrun=False, **kwargs):
    """
    Load a file according to a dict of possible filenames, ordered by fname_precedence

    Parameters
    ----------
    fname_precedence
    possible_fnames
    reader_func
    dryrun
    kwargs

    Returns
    -------

    """
    most_recent_modified_key = get_most_recently_modified(possible_fnames)

    for i, key in enumerate(fname_precedence):
        if key in possible_fnames:
            fname = possible_fnames[key]
        elif key == 'newest':
            fname = possible_fnames[most_recent_modified_key]
        else:
            raise UnknownValueError(key)

        if fname is not None and Path(fname).exists():
            logging.debug(f"File for mode {key} exists at precendence: {i + 1}/{len(possible_fnames)}")
            if dryrun:
                data = None
                logging.debug(f"Dryrun: would have read data from: {fname}")
            else:
                try:
                    data = reader_func(fname, **kwargs)
                except Exception as e:
                    logging.error(f"Error reading file {fname} with reader {reader_func}; continuing. Full error: {e}")
                    if recover_from_errors:
                        continue
                    else:
                        raise e
                logging.debug(f"Read data from: {fname}")

            if key != most_recent_modified_key:
                logging.debug(f"Not using most recently modified file (mode {most_recent_modified_key})")
            else:
                logging.debug(f"Using most recently modified file")
            break
    else:
        logging.debug(f"Found no files of possibilities: {possible_fnames}")
        data = None
        fname = None
    return data, fname


def get_most_recently_modified(possible_fnames: Dict[str, str]) -> str:
    all_mtimes, all_keys = [], []
    for k, f in possible_fnames.items():
        if f is not None and os.path.exists(f):
            all_mtimes.append(os.path.getmtime(f))
        else:
            all_mtimes.append(0.0)
        all_keys.append(k)
    most_recent_modified = np.argmax(all_mtimes)
    most_recent_modified_key = all_keys[most_recent_modified]
    return most_recent_modified_key


def get_sequential_filename(fname: str, verbose=1, exists=Path.exists) -> str:
    """
    Check if the file or dir exists, and if so, append an integer

    Also check if this function has been used before, and remove the suffix.
    The optional exists predicate can reserve alternate representations of a path.

    Example if the files test.h5 and test-1.h5 exist:
        get_sequential_filename('test.h5') -> 'test-2.h5'
    """
    i = 1
    fpath = Path(fname)
    if exists(fpath):
        if verbose >= 1:
            print(f"Original fname {fpath} exists, so will be suffixed")
        base_fname, suffix_filetype = fpath.stem, fpath.suffix
        # Check for previous application of this function, e.g. test-1.h5 -> test
        # Only strip the trailing -<int> if the stripped basename also exists as
        # a file; otherwise the suffix is part of the original name (e.g. dates
        # like ZIM2319_GFP_worm5-2022-12-10.nwb, where -10 must be kept).
        regex = r"-\d+$"
        matches = list(re.finditer(regex, base_fname))
        if len(matches) > 0:
            stripped_base = base_fname[:matches[0].start()]
            if exists(fpath.parent / (stripped_base + suffix_filetype)):
                base_fname = stripped_base.strip('-')
                if verbose >= 1:
                    print(f"Removed suffix {matches[0].group()}, so the basename is taken as: {base_fname}")
            elif verbose >= 1:
                print(f"Keeping suffix {matches[0].group()} as part of basename (no {stripped_base}{suffix_filetype} found), "
                      f"so the basename is taken as: {base_fname}")

        candidate_fname = fpath.with_name(f"{base_fname}-{i}{suffix_filetype}")
        while exists(candidate_fname):
            i += 1
            candidate_fname = fpath.with_name(f"{base_fname}-{i}{suffix_filetype}")
            if verbose >= 2:
                print(f"Trying {candidate_fname}...")
    else:
        candidate_fname = fname
    return str(candidate_fname)


def get_absname(project_path, fname):
    # Builds the absolute filepath using a project config filepath
    project_dir = Path(project_path).parent
    fname = Path(project_dir).joinpath(fname)
    return str(fname)


def add_name_suffix(path: str, suffix='-1'):
    """
    Add a suffix to a filename, before the filetype

    Example:
        add_name_suffix('test.h5', suffix='-1') -> 'test-1.h5'

    Parameters
    ----------
    path
    suffix

    Returns
    -------

    """
    fpath = Path(path)
    base_fname, suffix_fname = fpath.stem, fpath.suffix
    new_base_fname = str(base_fname) + f"{suffix}"
    candidate_fname = fpath.with_name(new_base_fname + str(suffix_fname))

    # Check for existence?
    return candidate_fname


def generate_output_data_names(cfg):
    """
    Location of preprocessed data

    Update: should be within the project folder itself!

    Parameters
    ----------
    cfg

    Returns
    -------

    """
    red_fname, is_btf = cfg.get_raw_data_fname(red_not_green=True)
    green_fname, is_btf = cfg.get_raw_data_fname(red_not_green=False)
    if red_fname is None:
        # Then there is no raw data directly found, but it may be in a nwb file, so use that as the stem
        try:
            nwb_cfg = cfg.get_nwb_config()
            nwb_filename = nwb_cfg.config['nwb_filename']
            if nwb_filename is None:
                raise FileNotFoundError(nwb_filename)
            else:
                red_fname = Path(add_name_suffix(nwb_filename, '_red'))
                green_fname = Path(add_name_suffix(nwb_filename, '_green'))
        except FileNotFoundError as e:
            raise RawDataFormatError(f"Could not find either raw data files or nwb file; original error: {e}")
    out_fname_red = str(cfg.resolve_relative_path(os.path.join("dat", f"{red_fname.stem}_preprocessed.zarr")))
    if cfg.is_single_channel:
        # Only one channel is preprocessed, and both names refer to it
        out_fname_green = out_fname_red
    else:
        out_fname_green = str(cfg.resolve_relative_path(os.path.join("dat", f"{green_fname.stem}_preprocessed.zarr")))
    return out_fname_red, out_fname_green


def get_location_of_installed_project():
    """
    Folder that contains the wbfm package that is actually running (the repo root for an editable install).

    Uses this file's location rather than pip's record of the install, so that running another checkout via
    PYTHONPATH (e.g. a branch clone on the cluster) also uses that checkout's project defaults.
    """
    return str(Path(__file__).resolve().parents[3])


def get_location_of_new_project_defaults():
    parent_folder = Path(get_location_of_installed_project())
    target_folder = parent_folder.joinpath('wbfm').joinpath('new_project_defaults').resolve()
    return str(target_folder)


def get_location_of_alternative_project_defaults():
    parent_folder = Path(get_location_of_installed_project())
    target_folder = parent_folder.joinpath('wbfm').joinpath('alternative_project_defaults').resolve()
    return str(target_folder)


def get_bigtiff_fname_from_folder(folder_fname, channel_to_check=0):
    fname = None
    str_pattern = f'_Ch{channel_to_check}bigtiff.btf'
    alt_str_pattern = f'_Ch{channel_to_check}_bigtiff.btf'
    for item in Path(folder_fname).iterdir():
        if str(item).endswith(str_pattern) or str(item).endswith(alt_str_pattern):
            fname = str(item)
            break
    else:
        logging.warning(f"Did not find pattern {str_pattern} or {alt_str_pattern} in folder {folder_fname}")
    return fname


def get_both_bigtiff_fnames_from_parent_folder(parent_data_folder):
    green_bigtiff_fname, red_bigtiff_fname = None, None
    for subfolder in Path(parent_data_folder).iterdir():
        if subfolder.is_file():
            continue
        if subfolder.name.endswith('_Ch0'):
            red_bigtiff_fname = get_bigtiff_fname_from_folder(subfolder, channel_to_check=0)
        if subfolder.name.endswith('_Ch1'):
            green_bigtiff_fname = get_bigtiff_fname_from_folder(subfolder, channel_to_check=1)

    if green_bigtiff_fname is None or red_bigtiff_fname is None:
        logging.error(f"Did not find one of: {(green_bigtiff_fname, red_bigtiff_fname)} in {parent_data_folder}")

    return green_bigtiff_fname, red_bigtiff_fname


def get_ndtiff_fnames_from_parent_folder(parent_data_folder):
    """Like get_both_bigtiff_fnames_from_parent_folder, but for ndtiffs, which reference the full folder"""
    green_ndtiff_fname, red_ndtiff_fname = None, None
    for subfolder in Path(parent_data_folder).iterdir():
        if subfolder.is_file():
            continue
        if is_folder_ndtiff_format(subfolder):
            if subfolder.name.endswith('_Ch0'):
                red_ndtiff_fname = str(subfolder)
            elif subfolder.name.endswith('_Ch1'):
                green_ndtiff_fname = str(subfolder)

    if green_ndtiff_fname is None or red_ndtiff_fname is None:
        logging.warning(f"Did not find at least one of the ndtiff files: {(green_ndtiff_fname, red_ndtiff_fname)} in "
                        f"{parent_data_folder}")

    return green_ndtiff_fname, red_ndtiff_fname


def parse_single_channel_setting(value) -> Tuple[bool, Optional[str]]:
    """
    Interpret dataset_params.single_channel, which is either a bool or a string naming the raw channel to use

    - False / None / '' / 'false': two-channel project
    - True / 'true': single-channel project; the raw channel is chosen automatically (see _resolve_single_channel)
    - any other string, e.g. 'Ch1': single-channel project using the one raw channel folder whose name contains it

    Returns
    -------
    is_single_channel, channel_name_pattern (None unless a string pattern was given)

    See docs/single_channel_design.md
    """
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lower() in ('', 'false', 'none', 'null'):
            return False, None
        if stripped.lower() == 'true':
            return True, None
        return True, stripped
    return bool(value), None


def _raw_channel_folder_candidates(parent_data_folder) -> Tuple[Dict[str, str], bool]:
    """
    Fluorescence channel folders directly inside parent_data_folder, as {folder name: raw data filename}

    The raw data filename is the folder itself for NDTiff, or the '<folder name>bigtiff.btf' (or
    '<folder name>_bigtiff.btf') file inside it for bigtiffs. Behavior folders (with 'BH' in the name) are never
    candidates. NDTiff folders are preferred; bigtiff folders are only used if there are no NDTiff folders.

    Returns
    -------
    candidates, is_btf
    """
    ndtiff, btf = {}, {}
    for subfolder in sorted(Path(parent_data_folder).iterdir()):
        if not subfolder.is_dir() or 'BH' in subfolder.name:
            continue
        if is_folder_ndtiff_format(subfolder):
            ndtiff[subfolder.name] = str(subfolder)
            continue
        for suffix in ('bigtiff.btf', '_bigtiff.btf'):
            btf_fname = subfolder / f'{subfolder.name}{suffix}'
            if btf_fname.is_file():
                btf[subfolder.name] = str(btf_fname)
                break
    if ndtiff:
        return ndtiff, False
    return btf, True


def get_raw_channel_fname_matching_name(parent_data_folder, channel_name_pattern: str) -> Tuple[str, bool]:
    """
    The one raw fluorescence channel in parent_data_folder whose folder name contains channel_name_pattern

    Used for single-channel projects with dataset_params.single_channel set to a string, e.g. 'Ch1'.
    Behavior folders ('BH' in the name) are excluded. Works for NDTiff (returns the channel folder) and bigtiff
    (returns the btf file inside the channel folder) layouts.

    Raises
    ------
    FileNotFoundError: no raw channel folder at all
    ValueError: no channel folder, or more than one, matches the pattern

    Returns
    -------
    raw data filename, is_btf
    """
    parent_data_folder = Path(parent_data_folder)
    candidates, is_btf = _raw_channel_folder_candidates(parent_data_folder)
    if not candidates:
        all_subfolders = sorted(p.name for p in parent_data_folder.iterdir() if p.is_dir())
        raise FileNotFoundError(f"dataset_params.single_channel='{channel_name_pattern}', but no raw fluorescence "
                                f"channel folder (NDTiff, or containing '<folder name>bigtiff.btf'; behavior 'BH' "
                                f"folders excluded) was found in {parent_data_folder}. Subfolders: {all_subfolders}")
    matches = [name for name in candidates if channel_name_pattern in name]
    if len(matches) == 0:
        raise ValueError(f"dataset_params.single_channel='{channel_name_pattern}' matches none of the raw channel "
                         f"folders in {parent_data_folder}: {list(candidates)}")
    if len(matches) > 1:
        raise ValueError(f"dataset_params.single_channel='{channel_name_pattern}' matches more than one raw channel "
                         f"folder in {parent_data_folder}: {matches} (candidates: {list(candidates)}); use a "
                         f"string that is only in the wanted folder name")
    return candidates[matches[0]], is_btf


def is_folder_ndtiff_format(folder):
    if 'NDTiff.index' in [f.name for f in Path(folder).iterdir()]:
        return True
    else:
        return False


def error_if_dot_in_name(filename: Union[str, Path]):
    """
    Check if there is a period in the filename

    Note that if there is a relative path with a ., this will give an error
    """
    if '.' in os.path.splitext(str(filename))[0]:
        raise ValueError(f"Filename {filename} contains a period, which is not allowed")
