import logging
import os
import pickle
import re
import shutil
from contextlib import contextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from wbfm.utils.external.custom_errors import UnknownValueError, RawDataFormatError, BackgroundSubtractionError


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


class _OldPandasUnpickler(pickle.Unpickler):
    """
    Also reads pickles from before pandas 2.0, which removed the numeric index classes

    Same replacement as pandas.read_pickle, which however needs three passes and an unpickler in pure python
    """
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except ModuleNotFoundError:
            if module == 'pandas.core.indexes.numeric':
                return pd.Index
            raise


def pickle_load_binary(fname, verbose=0):
    with open(fname, 'rb') as f:
        try:
            dat = _OldPandasUnpickler(f).load()
        except (ValueError, AttributeError):
            # Pickle saved in 3.8 has a new protocol
            import pickle5
            dat = pickle5.load(f)
        except (ModuleNotFoundError, TypeError):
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


def load_newest_readable_file(fnames: Sequence[Union[str, Path]], reader_func: Callable = read_if_exists, **kwargs) \
        -> Tuple[Any, Optional[str]]:
    """
    Loads the most recently modified file. If it can't be read, e.g. because it is empty, uses the next one

    Returns
    -------
    data and name of the file; None, None if there is no readable file
    """
    fnames = [str(f) for f in fnames if f is not None and os.path.exists(f)]
    for fname in sorted(fnames, key=os.path.getmtime, reverse=True):
        try:
            data = reader_func(fname, **kwargs)
        except Exception as e:
            logging.error(f"Could not read {fname}; trying other versions of this file. Full error: {e}")
            continue
        if data is not None:
            return data, fname
    return None, None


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
    """Folder that is copied to make every new project. Site overrides: see get_site_project_defaults"""
    parent_folder = Path(get_location_of_installed_project())
    target_folder = parent_folder.joinpath('wbfm').joinpath('new_project_defaults').resolve()
    return str(target_folder)


def get_site_project_defaults() -> Optional[Path]:
    """
    Folder of site-specific template files, from the environment variable WBFM_NEW_PROJECT_DEFAULTS, or None.

    It holds only the files that differ at this site, e.g. snakemake/cluster_config.yaml and snakemake/RUNME.sh of
    another cluster, at the same relative paths as in new_project_defaults. They are copied over the repo template
    when a project is created or its snakemake folder is refreshed; all other files still come from the repo, so
    they stay up to date.
    """
    folder = os.environ.get('WBFM_NEW_PROJECT_DEFAULTS')
    if not folder:
        return None
    folder = Path(folder).resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"WBFM_NEW_PROJECT_DEFAULTS is set, but is not a folder: {folder}")
    return folder


def get_project_template_file(relative_path) -> Path:
    """A file of the new project template: the site's copy (see get_site_project_defaults) if it has one"""
    site_folder = get_site_project_defaults()
    if site_folder is not None and (site_folder / relative_path).is_file():
        return site_folder / relative_path
    return Path(get_location_of_new_project_defaults()) / relative_path


def copy_site_project_defaults(project_dir):
    """Copy the site's template files (see get_site_project_defaults) over those of a newly created project"""
    site_folder = get_site_project_defaults()
    if site_folder is None:
        return
    for src_file in site_folder.rglob('*'):
        if src_file.is_file():
            dst_file = Path(project_dir) / src_file.relative_to(site_folder)
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)


def get_location_of_alternative_project_defaults():
    parent_folder = Path(get_location_of_installed_project())
    target_folder = parent_folder.joinpath('wbfm').joinpath('alternative_project_defaults').resolve()
    return str(target_folder)


def _bigtiff_suffixes(channel):
    return f'_Ch{channel}bigtiff.btf', f'_Ch{channel}_bigtiff.btf'


def get_bigtiff_fname_from_folder(folder_fname, channel_to_check=0):
    fname = None
    str_pattern, alt_str_pattern = _bigtiff_suffixes(channel_to_check)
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
    channels = {}
    for subfolder in Path(parent_data_folder).iterdir():
        if not subfolder.name.endswith(('_Ch0', '_Ch1')) or not subfolder.is_dir():
            continue
        if is_folder_ndtiff_format(subfolder):
            channel = subfolder.name[-3:]
            if channel in channels:
                raise RawDataFormatError(f"Multiple {channel} recordings in {parent_data_folder}. "
                                         "Use a separate parent folder for each recording.")
            channels[channel] = str(subfolder)

    # Either channel alone is a valid acquisition. The caller handles missing or legacy input.
    return channels.get('Ch1'), channels.get('Ch0')


# dataset_params keys for single-channel projects; see docs/single_channel_design.md
SINGLE_CHANNEL_FOLDER_KEY = 'single_channel_folder'
# Old projects (before 2026-12) only have a bool under this key; it is still read, but not accepted at creation
LEGACY_SINGLE_CHANNEL_KEY = 'single_channel'

SINGLE_CHANNEL_FOLDER_HELP = (f"dataset_params.{SINGLE_CHANNEL_FOLDER_KEY} must be null (two fluorescence channels) or "
                              f"a non-empty string contained in the name of exactly one raw channel folder, e.g. 'Ch1'")


def parse_single_channel_folder(value) -> Optional[str]:
    """
    Check the value of dataset_params.single_channel_folder: None (two channels) or a non-empty string, which is
    contained in the name of the one raw channel folder used by a single-channel project (e.g. 'Ch1')

    Raises TypeError for any other type (including bools), and ValueError for an empty string
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{SINGLE_CHANNEL_FOLDER_HELP}; got {value!r} (type {type(value).__name__})")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{SINGLE_CHANNEL_FOLDER_HELP}; got the empty string {value!r}")
    return stripped


def is_single_channel_from_dataset_params(dataset_params: Optional[dict]) -> bool:
    """
    Whether dataset_params describe a single-channel project (see ModularProjectConfig.is_single_channel)

    - single_channel_folder: a string means single channel, null / absent means two channels
    - old projects: the bool single_channel (also written for projects created from an NWB file, which have no raw
      channel folder)

    Wrong types raise TypeError, and contradicting keys (a folder, but single_channel: false) raise ValueError
    """
    dataset_params = dataset_params or {}
    folder = parse_single_channel_folder(dataset_params.get(SINGLE_CHANNEL_FOLDER_KEY, None))
    legacy = dataset_params.get(LEGACY_SINGLE_CHANNEL_KEY, None)
    if legacy is not None and not isinstance(legacy, (bool, np.bool_)):
        raise TypeError(f"dataset_params.{LEGACY_SINGLE_CHANNEL_KEY} (old projects) must be true or false; got "
                        f"{legacy!r} (type {type(legacy).__name__}). To choose the raw channel, use "
                        f"dataset_params.{SINGLE_CHANNEL_FOLDER_KEY} instead")
    if folder is not None:
        if legacy is not None and not legacy:
            raise ValueError(f"Contradicting dataset_params: {SINGLE_CHANNEL_FOLDER_KEY}={folder!r} (single channel) "
                             f"but {LEGACY_SINGLE_CHANNEL_KEY}=false; remove {LEGACY_SINGLE_CHANNEL_KEY}")
        return True
    return bool(legacy)


def raw_channel_index_from_fname(fname, is_btf: bool) -> Optional[int]:
    """
    The raw channel index i of a raw data name ending in _Ch<i>: the NDTiff channel folder, or for bigtiffs the
    channel folder or the '<...>_Ch<i>bigtiff.btf' / '<...>_Ch<i>_bigtiff.btf' file. None if there is no such suffix
    """
    fname = Path(fname)
    names = [fname.name, fname.parent.name] if is_btf else [fname.name]
    indices = set()
    for n in names:
        match = re.search(r'_Ch(\d+)(_?bigtiff\.btf)?$', n)
        if match:
            indices.add(int(match.group(1)))
    if len(indices) == 1:
        return indices.pop()
    return None


def find_background_for_channel(folder_for_background, channel_index: int) -> Optional[str]:
    """
    The background recording of raw channel Ch<channel_index> in the day's background folder: a .btf file with
    'background' in its name, or the NDTiff folder itself, inside a (non-behavior) subfolder whose name contains
    'background' and _Ch<i> or background-channel-<i>, e.g. 2025-06-18_16-06_background_Ch0. Ch2 never matches Ch20.

    Returns None if there is no such recording; raises BackgroundSubtractionError if there are several
    """
    folder_for_background = Path(folder_for_background)
    if not folder_for_background.is_dir():
        return None
    pattern = re.compile(rf'(?:_Ch|background-channel-){channel_index}(?!\d)')
    found = []
    for folder in sorted(folder_for_background.iterdir()):
        name = folder.name
        if not folder.is_dir() or is_behavior_folder_name(name) or 'background' not in name or not pattern.search(name):
            continue
        found.extend(str(f) for f in sorted(folder.iterdir())
                     if f.is_file() and 'background' in f.name and f.name.endswith('.btf'))
        if is_folder_ndtiff_format(folder):
            found.append(str(folder))
    if len(found) > 1:
        raise BackgroundSubtractionError(f"several Ch{channel_index} backgrounds in {folder_for_background}: {found}; "
                                         f"choose one with background_fname_red / background_fname_green")
    return found[0] if found else None


def is_behavior_folder_name(name: str) -> bool:
    """
    Raw behavior recording folders, which are never fluorescence channels: 'BH' in the name (e.g. ..._Ch0-BH), or a
    name ending in 'behaviour' / 'behavior' (see ModularProjectConfig.get_behavior_raw_parent_folder_from_red_fname)
    """
    return 'BH' in name or name.lower().endswith(('behaviour', 'behavior'))


def _raw_channel_folder_candidates(parent_data_folder) -> Dict[str, Tuple[List[Path], bool]]:
    """
    Fluorescence channel folders directly inside parent_data_folder, as {folder name: (raw data paths, is_btf)}

    Keep the folder itself for NDTiff, or all matching bigtiffs until the user has selected a folder.
    Behavior folders (is_behavior_folder_name) are never candidates. Paths are absolute.
    """
    candidates = {}
    for subfolder in sorted(Path(parent_data_folder).absolute().iterdir()):
        if not subfolder.is_dir() or is_behavior_folder_name(subfolder.name):
            continue
        if is_folder_ndtiff_format(subfolder):
            candidates[subfolder.name] = ([subfolder], False)
            continue
        channel = re.search(r'_Ch(\d+)$', subfolder.name)
        if channel:
            # As in automatic discovery, only the channel suffix has to match (e.g. raw_Ch1bigtiff.btf).
            suffixes = _bigtiff_suffixes(channel.group(1))
            btf_fnames = [f for f in sorted(subfolder.iterdir()) if f.name.endswith(suffixes)]
        else:
            btf_fnames = [subfolder / f'{subfolder.name}{suffix}' for suffix in ('bigtiff.btf', '_bigtiff.btf')]
        btf_fnames = [f for f in btf_fnames if f.is_file()]
        if btf_fnames:
            candidates[subfolder.name] = (btf_fnames, True)
    return candidates


def get_raw_channel_fname_matching_name(parent_data_folder, channel_name_pattern: str) -> Tuple[str, bool]:
    """
    The one raw fluorescence channel in parent_data_folder whose folder name contains channel_name_pattern

    Used for single-channel projects (dataset_params.single_channel_folder, e.g. 'Ch1'). Behavior folders ('BH' in
    the name, or ending in 'behaviour') are excluded. Works for NDTiff (returns the channel folder) and bigtiff (returns the btf file inside the
    channel folder) layouts.

    Raises
    ------
    FileNotFoundError: no raw channel folder at all
    ValueError: no unique matching channel folder, or more than one bigtiff in the selected folder

    Returns
    -------
    raw data filename, is_btf
    """
    parent_data_folder = Path(parent_data_folder).absolute()
    key = f"dataset_params.{SINGLE_CHANNEL_FOLDER_KEY}={channel_name_pattern!r}"
    candidates = _raw_channel_folder_candidates(parent_data_folder)
    if not candidates:
        all_subfolders = sorted(p.name for p in parent_data_folder.iterdir() if p.is_dir())
        raise FileNotFoundError(f"{key}, but no raw fluorescence channel folder (NDTiff, or containing "
                                f"a matching bigtiff.btf file; behavior folders excluded) was found in "
                                f"{parent_data_folder}. Subfolders: {all_subfolders}")
    matches = [name for name in candidates if channel_name_pattern in name]
    if len(matches) == 0:
        raise ValueError(f"{key} matches none of the raw channel folders in {parent_data_folder}: "
                         f"{list(candidates)}")
    if len(matches) > 1:
        raise ValueError(f"{key} matches more than one raw channel folder in {parent_data_folder}: {matches} "
                         f"(candidates: {list(candidates)}); use a string that is only in the wanted folder name")
    paths, is_btf = candidates[matches[0]]
    if len(paths) > 1:
        raise ValueError(f"Raw channel folder {parent_data_folder / matches[0]} contains more than one raw bigtiff: "
                         f"{[f.name for f in paths]}; remove one")
    return str(paths[0]), is_btf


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
