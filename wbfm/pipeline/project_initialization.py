import logging
import os
import shutil
import struct
from contextlib import ExitStack, closing
from os import path as osp
from pathlib import Path
from shutil import copytree
import numpy as np
import tifffile
import zarr
from PIL import Image, UnidentifiedImageError
from wbfm.utils.external.utils_zarr import zip_raw_data_zarr
from wbfm.utils.general.preprocessing.bounding_boxes import generate_legacy_bbox_fname, \
    calculate_bounding_boxes_from_cfg_and_save
from wbfm.utils.general.preprocessing.utils_preprocessing import (
    PREPROCESSED_ATTR_REMOVED_VOLUMES, PreprocessingSettings, preprocess_all_frames_using_config,
)
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.utils.general.utils_filenames import error_if_dot_in_name

from wbfm.utils.general.utils_filenames import get_sequential_filename, add_name_suffix, \
    get_location_of_new_project_defaults, get_location_of_alternative_project_defaults, copy_site_project_defaults, \
    get_both_bigtiff_fnames_from_parent_folder, \
    get_ndtiff_fnames_from_parent_folder, generate_output_data_names, parse_single_channel_folder, \
    get_raw_channel_fname_matching_name, raw_channel_index_from_fname, SINGLE_CHANNEL_FOLDER_KEY, \
    LEGACY_SINGLE_CHANNEL_KEY, SINGLE_CHANNEL_FOLDER_HELP, is_behavior_folder_name
from wbfm.utils.projects.utils_project import get_relative_project_name, safe_cd, update_project_config_path, \
    update_snakemake_config_path, update_nwb_config_path
from wbfm.utils.external.custom_errors import IncompleteConfigFileError, RawDataFormatError
from wbfm.utils.external.utils_yaml import load_config
from wbfm.utils.projects.physical_units import discarded_flyback_planes


def _validate_new_project_config(config, project_config=None, logger=None):
    """
    Check that everything needed to create a new project is present, and return the raw data config filename
    (only possible once the project exists, i.e. if project_config is passed).

    If exposure_time is not given in the config, it is read from the raw data config file, which is the
    source of truth for microscope settings; see _fill_exposure_time_from_raw_data_config
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    raw_data_config_fname = None
    if project_config is not None:
        try:
            raw_data_config_fname = project_config.get_remote_raw_data_config_filename()
        except FileNotFoundError as error:
            raise IncompleteConfigFileError("No raw data config found in the source data folder; "
                                            "cannot create a complete project.") from error
        _fill_exposure_time_from_raw_data_config(config, raw_data_config_fname, project_config, logger)

    exposure_time = config.get('physical_units', {}).get('exposure_time')
    if exposure_time is None or exposure_time == '':
        raise IncompleteConfigFileError(f"exposure_time not found in physical_units or the raw data config file; "
                                        f"this must be specified when creating a project ({config.get('project_dir', '')})")

    return raw_data_config_fname


def _fill_exposure_time_from_raw_data_config(config, raw_data_config_fname, project_config, logger):
    """Copy exposure_time from the raw data config file into the config, if it isn't already specified"""
    exposure_time = config.get('physical_units', {}).get('exposure_time')
    if exposure_time is not None and exposure_time != '':
        return
    raw_config = load_config(raw_data_config_fname)
    if not isinstance(raw_config, dict):
        return
    exposure_time = raw_config.get('exposure_time', None)
    if exposure_time is None or exposure_time == '':
        return
    logger.info(f"Using exposure_time={exposure_time} from raw data config file {raw_data_config_fname}")

    physical_units = dict(config.get('physical_units', {}))
    physical_units['exposure_time'] = exposure_time
    config['physical_units'] = physical_units

    # The new project config file was just written with a null value, so update it as well
    project_physical_units = dict(project_config.config.get('physical_units', {}))
    project_physical_units['exposure_time'] = exposure_time
    project_config.config['physical_units'] = project_physical_units
    project_config.update_self_on_disk()


def _ndtiff_saved_planes(folder, index, logger):
    """Count the z coordinates stacked by ndstorage, even if acquisition stopped partway through a volume."""
    planes, last_planes = set(), set()
    last_time = None
    for coordinates in index:
        axes = dict(coordinates)
        # A time series of single planes can omit the z axis altogether.
        z, t = axes.get('z', 0), axes.get('time', 0)
        planes.add(z)
        if last_time is None or t > last_time:
            last_time = t
            last_planes.clear()
        if t == last_time:
            last_planes.add(z)
    if len(last_planes) < len(planes):
        logger.warning(f"The last volume in {folder} contains only {len(last_planes)} of {len(planes)} planes. "
                       "The reader pads missing planes with zeros. Check the last sample before using the traces.")
    return len(planes)


def _ndtiff_camera_frames(folder, index, planes, exposure_ms, logger):
    """Check two volume intervals using Micro-Manager counters and timestamps, without reading pixels."""
    from ndstorage.ndtiff_file import SingleNDTiffReader

    # Compare identical planes in consecutive volumes. An incomplete last volume is common.
    first = dict(next(iter(index)))
    if not isinstance(first.get('time'), int):
        return None
    entries = [index.get(frozenset(dict(first, time=first['time'] + i).items())) for i in range(3)]
    if any(entry is None for entry in entries):
        return None
    try:
        # Open only the TIFFs containing the sampled metadata, usually just the first file.
        with ExitStack() as stack:
            readers = {name: stack.enter_context(closing(SingleNDTiffReader(str(Path(folder) / name))))
                       for name in {entry.filename for entry in entries}}
            metadata = [readers[entry.filename].read_metadata(entry) for entry in entries]
        frames = np.diff([int(md['ImageNumber']) for md in metadata])
        elapsed = np.diff([float(md['ElapsedTime-ms']) for md in metadata])
    except (KeyError, TypeError, ValueError, OSError):
        # Older recordings and third-party writers may omit these optional fields.
        return None
    if frames[0] != frames[1] or frames[0] < planes:
        return None
    # Some writers renumber only the stored images. Require independent confirmation
    # within the rounding precision of the millisecond timestamps.
    if not np.allclose(elapsed, frames * float(exposure_ms), atol=1):
        logger.warning(f"NDTiff volume intervals in {folder} are {elapsed.tolist()} ms. "
                       f"Keeping exposure_time={exposure_ms} ms. Check exposure_time and flyback settings.")
        return None
    return int(frames[0])


def _set_ndtiff_planes(project_config, raw_config_fname, logger):
    """Set both historical plane-count fields from the actual acquisition, before any preprocessing."""
    from ndstorage.ndtiff_index import read_ndtiff_index

    raw = load_config(raw_config_fname)
    if not isinstance(raw, dict):
        raise IncompleteConfigFileError(f"Expected acquisition settings in {raw_config_fname}")
    cfg = project_config.config
    counts = {}
    camera_counts = set()
    for folder in dict.fromkeys(cfg[k] for k in ('red_fname', 'green_fname')):
        try:
            index = read_ndtiff_index((Path(folder) / 'NDTiff.index').read_bytes(), verbose=False)
        except (OSError, ValueError, struct.error) as error:
            logger.warning(f"Could not read the NDTiff index in {folder}: {error}")
            continue
        if index:
            counts[folder] = _ndtiff_saved_planes(folder, index, logger)
            frames = _ndtiff_camera_frames(folder, index, counts[folder], cfg['physical_units']['exposure_time'], logger)
            if frames is not None:
                camera_counts.add(frames)
    if len(set(counts.values())) > 1:
        raise RawDataFormatError(f"NDTiff channels have different numbers of z planes: {counts}")
    if len(camera_counts) > 1:
        raise RawDataFormatError(f"NDTiff channels have different camera frames per volume: {camera_counts}")

    configured = raw.get('num_z_planes')
    if counts:
        planes = next(iter(counts.values()))
        if configured is not None and str(configured) != str(planes):
            logger.warning(f"NDTiff contains {planes} planes per volume, but {raw_config_fname} lists "
                           f"num_z_planes={configured}. Using the NDTiff count. Check the acquisition settings.")
    else:
        if not str(configured).isdecimal() or int(configured) < 1:
            raise IncompleteConfigFileError(f"No z count in the NDTiff index or valid num_z_planes in {raw_config_fname}")
        planes = int(configured)
        logger.warning(f"No NDTiff z count available. Using num_z_planes={planes} from {raw_config_fname}")

    if camera_counts:
        discarded = camera_counts.pop() - planes
        configured_discarded = 0 if raw.get('flyback_saved') is True else raw.get('num_flyback_planes_discarded')
        if configured_discarded != discarded:
            logger.warning(f"Using num_flyback_planes_discarded={discarded} from NDTiff image numbers and "
                           f"timestamps. The configured count in {raw_config_fname} was {configured_discarded}.")
    else:
        discarded = discarded_flyback_planes(raw)
    logger.info(f"NDTiff per volume: {planes} saved, {discarded} discarded during flyback, "
                f"{planes + discarded} camera frames")
    cfg.setdefault('deprecated_dataset_params', {})['num_slices'] = planes
    if 'num_slices' in cfg.get('dataset_params', {}):
        cfg['dataset_params']['num_slices'] = planes
    cfg['physical_units']['num_flyback_planes_discarded'] = discarded
    preprocessing = project_config.get_preprocessing_config()
    if Path(project_config.project_dir).resolve() not in Path(preprocessing.absolute_self_path).resolve().parents:
        raise ValueError(f"Cannot change another project's preprocessing config: {preprocessing.absolute_self_path}")
    preprocessing.config['raw_number_of_planes'] = planes
    preprocessing.update_self_on_disk(raise_error_if_failed=True)
    project_config.update_self_on_disk(raise_error_if_failed=True)


def _nwb_acquisition_metadata(nwb_fname):
    """Read the physical units stored in an nwb file (the source of truth for nwb-based projects)"""
    from pynwb import NWBHDF5IO

    with NWBHDF5IO(nwb_fname, mode='r', load_namespaces=True) as io:
        nwb_obj = io.read()
        from wbfm.utils.nwb.utils_nwb_export import nwb_channel_count
        channel_count = nwb_channel_count(nwb_obj)
        series = nwb_obj.acquisition.get('CalciumImageSeries') or nwb_obj.acquisition.get('RawCalciumImageSeries')
        if series is None:
            raise IncompleteConfigFileError(f"NWB file has no CalciumImageSeries or RawCalciumImageSeries, so "
                                            f"volumes_per_second cannot be determined ({nwb_fname})")
        rate = series.rate
        units = dict(volumes_per_second=float(rate) if rate is not None else None)

        # Same values as used when loading the nwb file directly, see ProjectData.load_final_project_data_from_nwb
        imaging_volume = getattr(series, 'imaging_volume', None)
        grid_spacing = getattr(imaging_volume, 'grid_spacing', None)
        if grid_spacing is not None and len(grid_spacing) == 3:
            units['zimmer_fluroscence_um_per_pixel_xy'] = float(grid_spacing[0])
            units['zimmer_um_per_pixel_z'] = float(grid_spacing[-1])

    if units['volumes_per_second'] is None:
        raise IncompleteConfigFileError(f"exposure/rate not found for acquisition['CalciumImageSeries'], so "
                                        f"volumes_per_second cannot be determined ({nwb_fname})")
    return units, channel_count


def _nwb_physical_units_from_file(nwb_fname):
    units, _ = _nwb_acquisition_metadata(nwb_fname)
    return units


def _fill_physical_units_from_nwb_file(project_config, nwb_fname, logger=None):
    """Copy physical units from the nwb file into the project config; there is no raw data config file to use"""
    if logger is None:
        logger = logging.getLogger(__name__)

    new_units, channel_count = _nwb_acquisition_metadata(nwb_fname)
    if channel_count is not None:
        # There is no raw channel folder to name (single_channel_folder), so the channel count is recorded with the
        # bool key that old projects use; ModularProjectConfig.is_single_channel reads both
        project_config.config.setdefault('dataset_params', {})[LEGACY_SINGLE_CHANNEL_KEY] = channel_count == 1
    logger.info(f"Using physical units {new_units} from nwb file {nwb_fname}")

    physical_units = dict(project_config.config.get('physical_units', {}))
    physical_units.update(new_units)
    project_config.config['physical_units'] = physical_units
    project_config.update_self_on_disk()


def build_project_structure_from_config(config: dict, logger: logging.Logger = None) -> Path:
    """
    Builds a project from passed user data, which determines:
        The location and name of the new project
        The raw data files it points to

    By default, the folder name of the project will read the date of the original data, and include that as a prefix

    Parameters
    ----------
    config: dict with the following:
        Raw data information, meaning either of the following:
            parent_data_folder - the folder containing the raw data
            green_bigtiff_fname AND red_bigtiff_fname - the individual channel bigtiff files
        Project location, i.e.:
            project_dir - the parent folder where the new project will be created
        preset - optional segmentation preset, e.g. immobilized_reference
    logger

    Returns
    -------
    Path to the new project's project_config.yaml.
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    # If the user just passed the parent raw data folder, then convert that into green and red
    parent_data_folder = config.get('parent_data_folder', None)
    raw_fname_keys = ['red_fname', 'green_fname', 'red_bigtiff_fname', 'green_bigtiff_fname']
    if parent_data_folder is not None:
        # Raw filenames passed as well would compete with the ones found in the folder (get_raw_data_fname reads the
        # bigtiff keys first), so they are not allowed
        given = {k: config[k] for k in raw_fname_keys if config.get(k, None) is not None}
        if given:
            raise ValueError(f"Pass either parent_data_folder or the raw data filenames, not both: "
                             f"parent_data_folder={parent_data_folder!r}, {given}")
        # Absolute, so that the raw data names found inside it are absolute as well
        parent_data_folder = osp.abspath(parent_data_folder)
        config['parent_data_folder'] = parent_data_folder
    green_fname, red_fname = \
        config.get('green_bigtiff_fname', None), config.get('red_bigtiff_fname', None)
    # Single-channel recordings: only one raw channel folder (see _resolve_single_channel), or the raw channel folder
    # chosen by name, e.g. dataset_params.single_channel_folder=Ch1 (see _select_single_channel_by_name)
    channel_name_pattern = _single_channel_folder_in_new_config(config)
    single_channel = False
    # First try for the new format: ndtiff
    is_btf = False
    if channel_name_pattern is not None:
        green_fname, red_fname, is_btf = _select_single_channel_by_name(parent_data_folder, channel_name_pattern,
                                                                        green_fname, red_fname, logger)
        single_channel = True
    elif parent_data_folder is not None:
        green_fname, red_fname = get_ndtiff_fnames_from_parent_folder(parent_data_folder)
        green_fname, red_fname, single_channel = _resolve_single_channel(green_fname, red_fname, logger)
        search_failed = _check_if_search_succeeded(config, green_fname, red_fname)

        if search_failed:
            green_fname, red_fname = get_both_bigtiff_fnames_from_parent_folder(parent_data_folder)
            green_fname, red_fname, single_channel = _resolve_single_channel(green_fname, red_fname, logger)
            is_btf = True
    else:
        green_fname, red_fname, single_channel = _resolve_single_channel(green_fname, red_fname, logger)
    search_failed = _check_if_search_succeeded(config, green_fname, red_fname)

    if search_failed:
        logging.warning(f"Failed to find raw files in folder {parent_data_folder}")
        raise FileNotFoundError("Must pass either a) bigtiff data file directly, or "
                                "b) proper parent folder with bigtiffs or ndtiffs in it.")
    else:
        # Convert to absolute paths if not already
        if parent_data_folder is None and not (osp.isabs(green_fname) and osp.isabs(red_fname)):
            raise ValueError(f"Raw data filenames must be absolute paths if parent_data_folder is not given: "
                             f"{red_fname}, {green_fname}")
        if not osp.isabs(green_fname):
            green_fname = osp.join(parent_data_folder, green_fname)
        if not osp.isabs(red_fname):
            red_fname = osp.join(parent_data_folder, red_fname)

        if is_btf:
            logging.warning("Found bigtiff files, which are deprecated.")
            config['green_bigtiff_fname'] = green_fname
            config['red_bigtiff_fname'] = red_fname
        else:
            config['red_fname'] = red_fname
            config['green_fname'] = green_fname

    # Check to make sure there are no '.' characters
    for key in ['red_fname', 'green_fname', 'red_bigtiff_fname', 'green_bigtiff_fname']:
        error_if_dot_in_name(config.get(key, ''))

    # Build the full project name using the date the data was taken
    basename = Path(red_fname).name.split('_')[0]
    project_config_updates = config

    project_fname, _ = build_project_structure(project_config_updates, basename)

    # Copy simple raw data files to the project: stage position and raw data config
    project_config = ModularProjectConfig(project_fname)
    if single_channel:
        # Set after creation (not via the update dict) so that the other dataset_params keys are kept
        dataset_params = dict(project_config.config.get('dataset_params', None) or {})
        # Record which raw channel folder is used: the user's string, or else the name of the only channel folder
        if channel_name_pattern is None:
            channel_name_pattern = Path(red_fname).name if Path(red_fname).is_dir() else Path(red_fname).parent.name
        dataset_params[SINGLE_CHANNEL_FOLDER_KEY] = channel_name_pattern
        dataset_params.pop(LEGACY_SINGLE_CHANNEL_KEY, None)
        project_config.config['dataset_params'] = dataset_params
        project_config.update_self_on_disk()
        assert project_config.is_single_channel
    beh_folder = project_config.get_behavior_config().absolute_subfolder
    # Note: this needs the project config (to find the raw data config file), so it can't run before creation
    try:
        raw_data_config_fname = _validate_new_project_config(config, project_config, logger)
        if parent_data_folder is not None and not is_btf:
            _set_ndtiff_planes(project_config, raw_data_config_fname, logger)
    except Exception:
        # A batch launcher discovers runnable projects by the exact name project_config.yaml.
        # Preserve this new project's files for diagnosis without publishing the template defaults.
        project_fname.rename(project_fname.with_name('project_config.incomplete.yaml'))
        raise

    from wbfm.utils.general.postures.centerline_classes import WormFullVideoPosture
    # The recording folder: the parent of the channel folder (ndtiff: the raw 'file' is the channel folder itself)
    recording_folder = parent_data_folder
    if recording_folder is None:
        recording_folder = str(Path(red_fname).parent if Path(red_fname).is_dir() else Path(red_fname).parents[1])
    stage_position_filename = WormFullVideoPosture.find_stage_position_in_folder(recording_folder)
    if stage_position_filename is not None:
        shutil.copy(stage_position_filename, osp.join(beh_folder, Path(stage_position_filename).name))
    else:
        project_config.logger.warning("No stage position file found; some behavior steps may crash.")

    # Don't treat it as a config class, because it loads a default dict by if it doesn't find the file, which is the case here since we haven't copied it yet. 
    # Just copy the file directly
    # Rename, because the original name is just "config.yaml"
    new_fname = osp.join(beh_folder, 'raw_data_config.yaml')
    shutil.copy(raw_data_config_fname, new_fname)
    # Which lasers were on is only in the raw NDTiff metadata, so keep a copy with the project
    _store_excitation_lasers_at_creation(new_fname, red_fname, is_btf, logger)

    # If there is a neuropal dataset to add, do so
    if 'neuropal_path' in config:
        neuropal_path = config['neuropal_path']
        copy_data = config.get('copy_neuropal_data', True)
        from wbfm.utils.projects.utils_neuropal import add_neuropal_to_project
        add_neuropal_to_project(project_fname, neuropal_path, copy_data=copy_data)

    return project_fname


def _store_excitation_lasers_at_creation(raw_data_config_fname, red_fname, is_btf, logger=None):
    """
    Add the excitation laser states of the raw NDTiff (see utils_laser_metadata) to the project's copy of the raw data
    config. Bigtiff raw data has no laser metadata and is skipped; a failure to read or write is only a warning, so
    that project creation does not depend on it. Returns the stored entry, or None.
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    if is_btf:
        logger.info("Raw data is bigtiff, which has no laser metadata; excitation lasers are not stored")
        return None
    from wbfm.utils.general.utils_laser_metadata import excitation_lasers, laser_states_to_config_entry, \
        write_laser_states_to_raw_data_config
    try:
        lasers = excitation_lasers(red_fname)
        entry = laser_states_to_config_entry(lasers, read_from=red_fname)
        write_laser_states_to_raw_data_config(raw_data_config_fname, entry)
    except Exception as e:
        logger.warning(f"Could not store the excitation laser states of {red_fname} in {raw_data_config_fname} "
                       f"(continuing without them): {type(e).__name__}: {e}")
        return None
    logger.info(f"Stored excitation lasers in the raw data config: {entry['lasers_on_nm']} nm on "
                f"(constant: {entry['constant']}, unknown sources on: {entry['unknown_sources_on']})")
    return entry


def get_absolute_project_name(basename, project_config_updates):
    parent_folder = project_config_updates['project_dir']
    experimenter = project_config_updates.get('experimenter', '')
    task = project_config_updates.get('task_name', '')
    rel_new_project_name = get_relative_project_name(basename, experimenter=experimenter, task=task)
    abs_new_project_name = osp.join(parent_folder, rel_new_project_name)
    abs_new_project_name = get_sequential_filename(abs_new_project_name)
    abs_new_project_name = str(Path(abs_new_project_name).resolve())
    return abs_new_project_name


def check_preset_argument(argv, preset):
    """Sacred keeps only the last repeated key and treats an explicit None like an omitted option."""
    count = sum(arg.partition('=')[0].strip() == 'preset' for arg in argv)
    if count > 1:
        raise ValueError("Supply only one preset=NAME when creating a project")
    if count:
        segmentation_preset_path(preset)


def segmentation_preset_path(preset):
    """Only folders that supply a segment_config.yaml are segmentation presets."""
    root = Path(get_location_of_alternative_project_defaults())
    presets = {path.parent.name: path for path in root.glob('*/segment_config.yaml') if path.is_file()}
    if not isinstance(preset, str) or preset not in presets:
        raise ValueError(f"Unknown segmentation preset {preset!r}. Valid presets: {', '.join(sorted(presets))}")
    path = presets[preset]
    if not path.stat().st_size:
        raise ValueError(f"Empty segmentation preset: {path}")
    return path


def build_project_structure(project_config_updates, basename=None):
    """project_config_updates must at least have project_dir as a string"""
    # A preset selects the initial file only. Do not save an instruction to reapply it on reload.
    if 'preset' in project_config_updates:
        project_config_updates = dict(project_config_updates)
    preset = project_config_updates.pop('preset', None)
    if preset is not None:
        source = segmentation_preset_path(preset)
        target = '1-segmentation/segment_config.yaml'
        if project_config_updates.get('subfolder_configs', {}).get('segmentation', target) != target:
            raise ValueError("Cannot combine a preset with a custom subfolder_configs.segmentation path")

    project_folder_abs = get_absolute_project_name(basename, project_config_updates)
    # Uses the pip installed package location
    src = get_location_of_new_project_defaults()
    copytree(src, project_folder_abs)
    copy_site_project_defaults(project_folder_abs)
    if preset is not None:
        try:
            shutil.copyfile(source, Path(project_folder_abs) / target)
        except OSError:
            # Do not let a batch launcher pick up an incomplete project with the default settings.
            project = Path(project_folder_abs)
            (project / 'project_config.yaml').rename(project / 'project_config.incomplete.yaml')
            raise
    # Update the copied project config with the new dest folder
    project_fname = update_project_config_path(project_folder_abs, project_config_updates)
    # Also update the snakemake file with the project directory
    update_snakemake_config_path(project_folder_abs)
    return project_fname, project_folder_abs


def build_project_structure_from_nwb_file(config, nwb_file, copy_nwb_file=False):
    """
    This mostly just copies the empty project structure and then copies (or moves) the nwb into it
    """
    project_fname, project_folder_abs = build_project_structure(config, basename=str(Path(nwb_file).stem))

    # Move or copy the nwb file
    target_nwb_filename_rel = os.path.join('nwb', Path(nwb_file).name)
    target_nwb_filename_abs = os.path.join(project_folder_abs, target_nwb_filename_rel)
    # For some reason shutil.move gives a later error, so just copy
    shutil.copy(nwb_file, target_nwb_filename_abs)
    if not copy_nwb_file:
        os.remove(nwb_file)

    # Update the config file
    target_nwb_filename_in_config = target_nwb_filename_rel if copy_nwb_file else target_nwb_filename_abs
    update_nwb_config_path(project_folder_abs, target_nwb_filename_in_config)

    # Physical units must come from the nwb file itself, since there is no raw data config file
    project_config = ModularProjectConfig(project_fname)
    _fill_physical_units_from_nwb_file(project_config, target_nwb_filename_abs)

    # An nwb file holds no background recording, so preprocessing its raw data (if any) can not subtract one
    preprocessing_config = project_config.get_preprocessing_config()
    preprocessing_config.config['do_background_subtraction'] = False
    preprocessing_config.update_self_on_disk()

    return project_fname


def _single_channel_folder_in_new_config(config: dict):
    """
    The raw channel folder requested for a single-channel project (a string contained in its name), e.g. 'Ch1' from:
        python 0a-create_new_project.py with ... dataset_params.single_channel_folder=Ch1
    None if not set (two channels, unless only one raw channel folder exists).

    Raises if the value has the wrong type, or if the old key dataset_params.single_channel is passed: it was a bool,
    and True silently chose Ch0 when both channels exist.

    Note: this only reads the plain dict that is used to create a project; once the project exists, use
    ModularProjectConfig.is_single_channel instead
    """
    dataset_params = config.get('dataset_params', None) or {}
    if LEGACY_SINGLE_CHANNEL_KEY in dataset_params:
        raise ValueError(f"dataset_params.{LEGACY_SINGLE_CHANNEL_KEY} (value {dataset_params[LEGACY_SINGLE_CHANNEL_KEY]!r}) "
                         f"is no longer accepted when creating a project; use dataset_params.{SINGLE_CHANNEL_FOLDER_KEY} "
                         f"instead: {SINGLE_CHANNEL_FOLDER_HELP} (behavior folders are ignored). Leave it unset for "
                         f"two channels; a raw folder with only one channel folder is detected automatically.")
    try:
        return parse_single_channel_folder(dataset_params.get(SINGLE_CHANNEL_FOLDER_KEY, None))
    except (TypeError, ValueError) as e:
        raise type(e)(f"{e}. Example: python 0a-create_new_project.py with ... "
                      f"dataset_params.{SINGLE_CHANNEL_FOLDER_KEY}=Ch1") from e


def raise_if_legacy_single_channel_argument(argv):
    """
    For the command line of 0a-create_new_project.py: the old dataset_params.single_channel=... is rejected with the
    same message as in _single_channel_folder_in_new_config (sacred would reject it as an unknown key, without saying
    which key to use)
    """
    prefix = f'dataset_params.{LEGACY_SINGLE_CHANNEL_KEY}='
    for arg in argv:
        if arg.startswith(prefix):
            _single_channel_folder_in_new_config({'dataset_params': {LEGACY_SINGLE_CHANNEL_KEY: arg[len(prefix):]}})


def _select_single_channel_by_name(parent_data_folder, channel_name_pattern: str, green_fname=None, red_fname=None,
                                   logger=None):
    """
    Single-channel project using the raw channel whose folder name contains channel_name_pattern

    With a parent data folder, the channel folders inside it are searched (NDTiff or bigtiff; behavior folders
    excluded, see is_behavior_folder_name), see get_raw_channel_fname_matching_name. Without one, the pattern is
    matched against the (non-behavior) channel folder names of the directly passed raw filenames.

    Returns
    -------
    green_fname, red_fname, is_btf: both names point to the chosen raw channel
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    if parent_data_folder is not None:
        the_channel, is_btf = get_raw_channel_fname_matching_name(parent_data_folder, channel_name_pattern)
    else:
        given = [f for f in (red_fname, green_fname) if f is not None]
        if not given:
            raise FileNotFoundError(f"dataset_params.{SINGLE_CHANNEL_FOLDER_KEY}={channel_name_pattern!r}, but neither "
                                    f"parent_data_folder nor raw data filenames were given")
        # btf files are inside their channel folder; ndtiff 'files' are the channel folder itself
        channel_folder_names = {f: (Path(f).name if Path(f).is_dir() else Path(f).parent.name) for f in given}
        channel_folder_names = {f: name for f, name in channel_folder_names.items() if not is_behavior_folder_name(name)}
        matches = sorted({f for f, name in channel_folder_names.items() if channel_name_pattern in name})
        if len(matches) != 1:
            raise ValueError(f"dataset_params.{SINGLE_CHANNEL_FOLDER_KEY}={channel_name_pattern!r} must match exactly one of the "
                             f"raw channel folders {sorted(set(channel_folder_names.values()))}, but matches "
                             f"{len(matches)}: {matches}")
        the_channel = matches[0]
        if not Path(the_channel).is_file():
            raise FileNotFoundError(f"Selected BigTIFF for dataset_params.{SINGLE_CHANNEL_FOLDER_KEY}="
                                    f"{channel_name_pattern!r} is missing or not a file: {the_channel}. "
                                    f"Candidates: {given}")
        # These came from the *_bigtiff_fname keys, which get_raw_data_fname reads first: overwrite both of them
        is_btf = True
    if raw_channel_index_from_fname(the_channel, is_btf) is None:
        logger.warning(f"The chosen raw channel {the_channel} does not end in _Ch<i>, so its background can not be "
                       f"found automatically: preprocessing with background subtraction will raise an error unless "
                       f"background_fname_red / background_fname_green are set in dat/preprocessing_config.yaml (or "
                       f"do_background_subtraction is false)")
    logger.info(f"Single channel requested by name ({SINGLE_CHANNEL_FOLDER_KEY}={channel_name_pattern!r}); "
                f"using: {the_channel}")
    return the_channel, the_channel, is_btf


def _resolve_single_channel(green_fname, red_fname, logger=None):
    """
    Decide if the raw data is a single-channel recording, and if so point both channels to the one raw channel

    Cases:
        - Both channels found: unchanged (two-channel project). To use only one of them, set
          dataset_params.single_channel_folder (see _select_single_channel_by_name)
        - Exactly one channel found (either Ch0 or Ch1): single channel, both names point to that channel
        - No channel found: unchanged (the search failed)

    See docs/single_channel_design.md

    Returns
    -------
    green_fname, red_fname, is_single_channel
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    if green_fname is None and red_fname is None:
        return green_fname, red_fname, False
    if green_fname is not None and red_fname is not None:
        return green_fname, red_fname, False
    # Exactly one channel found
    the_channel = red_fname if red_fname is not None else green_fname
    logger.info(f"Found only one raw fluorescence channel; creating a single-channel project using: {the_channel}")
    return the_channel, the_channel, True


def _check_if_search_succeeded(_config, green_fname, red_fname):
    if green_fname is None and _config.get('green_bigtiff_fname', None) is None \
            and _config.get('green_fname', None) is None:
        search_failed = True
    elif red_fname is None and _config.get('red_bigtiff_fname', None) is None \
            and _config.get('red_fname', None) is None:
        search_failed = True
    else:
        search_failed = False
    return search_failed


def calculate_number_of_volumes_from_tiff_file(num_raw_slices, red_bigtiff_fname):
    logging.warning("Detecting number of total frames in the video, may take ~30 seconds."
                    " Note: this should not be needed for ndtiff videos, only bigtiffs (deprecated).")
    try:
        full_video = Image.open(red_bigtiff_fname)
        num_2d_frames = full_video.n_frames
    except UnidentifiedImageError:
        full_video = tifffile.TiffFile(red_bigtiff_fname)
        num_2d_frames = len(full_video.pages)
    num_volumes = num_2d_frames / num_raw_slices
    # This should be an integer
    if num_volumes % 1 != 0:
        logging.warning(f"Number of frames {num_2d_frames} is not an integer multiple of num_slices "
                        f"{num_raw_slices}... this may be a problem. "
                        f"Continuing by removing the fractional volume")
    return num_volumes


def write_data_subset_using_config(cfg: ModularProjectConfig,
                                   out_fname: str = None,
                                   tiff_not_zarr: bool = False,
                                   pad_to_align_with_original: bool = False,
                                   save_fname_in_red_not_green: bool = None,
                                   use_preprocessed_data: bool = False,
                                   preprocessing_settings: PreprocessingSettings = None,
                                   which_channel: str = None,
                                   DEBUG: bool = False, *, backgrounds_prepared: bool = False) -> None:
    """
    Takes the original giant .btf file from and writes the subset of the data (or full dataset) as zarr or tiff

    Parameters
    ----------
    cfg: config class
    out_fname: output filename. Should end in .zarr for zarr
    tiff_not_zarr: flag for output format
    pad_to_align_with_original: flag for behavior if bigtiff_start_volume > 0, i.e. frames are removed at the beginning
    save_fname_in_red_not_green: where to save the out_fname in the config file
    use_preprocessed_data: flag for using already preprocessed data
    preprocessing_settings: class with preprocessing settings. Can be loaded from cfg
    which_channel: green or red
    DEBUG
    backgrounds_prepared: step 0b already checked both channels before writing either one

    Returns
    -------

    """

    out_fname, preprocessing_settings, project_dir, bigtiff_start_volume, verbose = _unpack_config_for_data_subset(
        cfg, out_fname, preprocessing_settings, save_fname_in_red_not_green, tiff_not_zarr, use_preprocessed_data)

    with safe_cd(project_dir):
        preprocessed_dat = preprocess_all_frames_using_config(cfg, preprocessing_settings, None,
                                                              which_channel, out_fname, verbose, DEBUG,
                                                              backgrounds_prepared=backgrounds_prepared)

    original_length = preprocessed_dat.shape[0]
    if not pad_to_align_with_original and bigtiff_start_volume > 0:
        # i.e. remove the unpreprocessed data, creating an offset between the bigtiff and the zarr
        preprocessed_dat = preprocessed_dat[bigtiff_start_volume:, ...]
        # Resave the video; otherwise the old data isn't actually removed
        chunks = (1, ) + preprocessed_dat.shape[1:]
        zarr.save_array(out_fname, preprocessed_dat, chunks=chunks)
        cfg.logger.info(f"Removing {bigtiff_start_volume} unprocessed volumes")
    if not tiff_not_zarr:
        # Record the actual trim, including zero for padded videos, before the store is zipped.
        removed = original_length - preprocessed_dat.shape[0]
        zarr.open(out_fname, mode='r+').attrs[PREPROCESSED_ATTR_REMOVED_VOLUMES] = int(removed)
    cfg.logger.info(f"Writing array of size: {preprocessed_dat.shape}")

    if tiff_not_zarr:
        # Have to add a color channel to make format: TZCYX
        # Imagej seems to expect this weird format
        out_dat = np.expand_dims(preprocessed_dat, 2).astype('uint16')
        tifffile.imwrite(out_fname, out_dat, imagej=True, metadata={'axes': 'TZCYX'})

    # Save this name in the config file itself
    if save_fname_in_red_not_green is not None:
        if save_fname_in_red_not_green:
            edits = {'preprocessed_red_fname': out_fname}
        else:
            edits = {'preprocessed_green_fname': out_fname}
        preprocessing_settings.cfg_preprocessing.config.update(edits)
        preprocessing_settings.cfg_preprocessing.update_self_on_disk()


def _unpack_config_for_data_subset(cfg, out_fname, preprocessing_settings, save_fname_in_red_not_green, tiff_not_zarr,
                                   use_preprocessed_data):
    verbose = cfg.config['verbose']
    project_dir = cfg.project_dir
    # preprocessing_fname = os.path.join('1-segmentation', 'preprocessing_config.yaml')
    if use_preprocessed_data:
        preprocessing_settings = None
        if verbose >= 1:
            print("Reusing already preprocessed data")
    elif preprocessing_settings is None:
        preprocessing_settings = cfg.get_preprocessing_class()
        # preprocessing_fname = cfg.config['preprocessing_config']
        # preprocessing_settings = PreprocessingSettings.load_from_yaml(preprocessing_fname)
    if out_fname is None:
        if tiff_not_zarr:
            out_fname = os.path.join(project_dir, "data_subset.tiff")
        else:
            out_fname = os.path.join(project_dir, "data_subset.zarr")
    else:
        out_fname = os.path.join(project_dir, out_fname)
    params = cfg.config.get('deprecated_dataset_params', {})
    start_volume = params.get('bigtiff_start_volume', None)
    if start_volume is None:
        start_volume = 0
        if 'deprecated_dataset_params' not in cfg.config:
            cfg.config['deprecated_dataset_params'] = {}
        cfg.config['deprecated_dataset_params']['bigtiff_start_volume'] = 0  # Will be written to disk later
    else:
        logging.warning("Found a start_volume, but this is deprecated. Attempting to continue, but may not work.")
    return out_fname, preprocessing_settings, project_dir, start_volume, verbose


def crop_zarr_using_config(cfg: ModularProjectConfig):

    preprocessing_class = cfg.get_preprocessing_class()
    # Same keys that get_path_to_preprocessed_data reads (preprocessing config)
    fields = ['preprocessed_red_fname', 'preprocessed_green_fname']
    to_crop = [preprocessing_class.get_path_to_preprocessed_data(red_not_green=True),
               preprocessing_class.get_path_to_preprocessed_data(red_not_green=False)]
    params = cfg.config.get('deprecated_dataset_params', {})
    start_volume = params.get('start_volume', 0)
    num_frames = params.get('num_frames', None)
    if num_frames is None:
        raise ValueError("Must pass number of frames to crop")
    end_volume = start_volume + num_frames

    new_fnames = []
    for i, fname in enumerate(to_crop):
        if i > 0 and fname == to_crop[0]:
            # Single-channel projects: both channels are the same file, so only crop once
            new_fnames.append(new_fnames[0])
            continue
        this_vid = zarr.open(fname)
        new_vid = this_vid[start_volume:end_volume, ...]
        new_fname = add_name_suffix(fname, f'-num_frames{num_frames}')
        new_fnames.append(new_fname)
        logging.info(f"Saving original file {fname} with new name {new_fname}")

        zarr.save_array(new_fname, new_vid, chunks=this_vid.chunks)

    # Also update config file
    cfg_preprocessing = preprocessing_class.cfg_preprocessing
    for field, name in zip(fields, new_fnames):
        cfg_preprocessing.config[field] = str(name)
    cfg_preprocessing.update_self_on_disk()
    if 'deprecated_dataset_params' not in cfg.config:
        cfg.config['deprecated_dataset_params'] = {}
    cfg.config['deprecated_dataset_params']['start_volume'] = 0
    cfg.config['deprecated_dataset_params']['bigtiff_start_volume'] = start_volume

    cfg.update_self_on_disk()


def zip_zarr_using_config(preprocessing_class: PreprocessingSettings):
    red_fname = preprocessing_class.get_path_to_preprocessed_data(red_not_green=True)
    green_fname = preprocessing_class.get_path_to_preprocessed_data(red_not_green=False)
    if red_fname == green_fname:
        # Single-channel projects: both channels are the same file, so only zip once
        preprocessing_class.cfg_preprocessing.logger.info("Zipping zarr data (single channel)")
        out_fname_red_7z = zip_raw_data_zarr(red_fname, verbose=1)
        out_fname_green_7z = out_fname_red_7z
    else:
        preprocessing_class.cfg_preprocessing.logger.info("Zipping zarr data (both channels)")
        out_fname_red_7z = zip_raw_data_zarr(red_fname, verbose=1)
        out_fname_green_7z = zip_raw_data_zarr(green_fname, verbose=1)

    cfg = preprocessing_class.cfg_preprocessing
    cfg.config['preprocessed_red_fname'] = str(cfg.unresolve_absolute_path(out_fname_red_7z))
    cfg.config['preprocessed_green_fname'] = str(cfg.unresolve_absolute_path(out_fname_green_7z))
    cfg.update_self_on_disk()


def calculate_total_number_of_frames_from_bigtiff(cfg):
    cfg.logger.warning("Deprecated function: calculate_total_number_of_frames_from_bigtiff")
    num_frames = cfg.num_frames
    if num_frames is None:
        # Check the number of total frames in the video, and update the parameter
        # Note: requires correct value of num_slices
        num_raw_slices = cfg.num_slices
        red_bigtiff_fname = cfg.config['red_bigtiff_fname']
        num_volumes = calculate_number_of_volumes_from_tiff_file(num_raw_slices, red_bigtiff_fname)
        num_frames = int(num_volumes)
        cfg.logger.debug(f"Calculated number of frames: {num_frames}")
        if 'deprecated_dataset_params' not in cfg.config:
            cfg.config['deprecated_dataset_params'] = {}
        cfg.config['deprecated_dataset_params']['num_frames'] = num_frames
        cfg.update_self_on_disk()


def _alias_green_to_red_preprocessed_data(preprocessing_settings: PreprocessingSettings, red_output_fname: str):
    """
    For single-channel projects: the green preprocessed data (and alpha) are the same as the red ones

    red_output_fname is used if the red filename is not in the config (i.e. red preprocessing was skipped because the
    output already existed)

    See docs/single_channel_design.md
    """
    cfg_preprocessing = preprocessing_settings.cfg_preprocessing
    red_fname = cfg_preprocessing.config.get('preprocessed_red_fname', None)
    if red_fname is None:
        if not Path(red_output_fname).exists():
            raise FileNotFoundError(f"Single-channel project, but no preprocessed data found: {red_output_fname}")
        red_fname = red_output_fname
        cfg_preprocessing.config['preprocessed_red_fname'] = red_fname
    cfg_preprocessing.config['preprocessed_green_fname'] = red_fname
    if preprocessing_settings.alpha_red is not None:
        preprocessing_settings.alpha_green = preprocessing_settings.alpha_red
        cfg_preprocessing.config['alpha_green'] = preprocessing_settings.alpha_red
    cfg_preprocessing.update_self_on_disk()


def preprocess_fluorescence_data(cfg, to_zip_zarr_using_7z, DEBUG=False):
    # Load the project, to make sure even if raw data is in a weird format it works
    from wbfm.utils.projects.finished_project_data import ProjectData

    if isinstance(cfg, (str, os.PathLike)):
        cfg = ModularProjectConfig(str(cfg))
    configured_single_channel = cfg.is_single_channel
    project_data = ProjectData.load_final_project_data(cfg, allow_hybrid_loading=True)
    cfg = project_data.project_config
    options = {'tiff_not_zarr': False,
               'use_preprocessed_data': False,
               'DEBUG': DEBUG}
    logger = cfg.logger
    project_dir = cfg.project_dir
    cfg.config['project_dir'] = project_dir
    preprocessing_cfg = cfg.get_preprocessing_config()
    red_output_fname, green_output_fname = generate_output_data_names(cfg)
    # Open the raw data using the config file directly
    _, is_btf = cfg.get_raw_data_fname(red_not_green=True)
    bbox_fname = preprocessing_cfg.config.get('bounding_boxes_fname', None)
    if bbox_fname is None:
        bbox_fname = generate_legacy_bbox_fname(project_dir)
    single_channel = cfg.is_single_channel
    with safe_cd(project_dir):
        preprocessing_settings = cfg.get_preprocessing_class()
        options['pad_to_align_with_original'] = preprocessing_settings.pad_to_align_with_original
        # Loading the project above cached the settings with background subtraction off (readers do not need the
        # background): use the value in the preprocessing config, and find and check the backgrounds
        preprocessing_settings.prepare_background_subtraction()
        options['backgrounds_prepared'] = True
        do_subtraction = preprocessing_settings.do_background_subtraction

        if single_channel != configured_single_channel:
            # Keep the inferred channel count for subsequent steps that load only the preprocessed files.
            cfg.update_self_on_disk()
        if is_btf:
            calculate_total_number_of_frames_from_bigtiff(cfg)

        if single_channel:
            # One channel only: no camera alignment, no mirroring, and the one channel is processed (once) as red
            logger.info("Single-channel project: preprocessing one channel, used as both red and green")
        else:
            # Very first: calculate the alignment between the red and green channels (camera misalignment)
            preprocessing_settings.calculate_warp_mat(cfg)
            green_name = Path(green_output_fname)
            fname = green_name.parent / (green_name.stem + "_camera_alignment.pickle")
            preprocessing_settings.path_to_camera_alignment_matrix = fname

        # Second: within-stack alignment using the red channel, which will be saved to disk
        options['out_fname'] = red_output_fname
        options['save_fname_in_red_not_green'] = True
        # Location: same as the preprocessed red channel (possibly not the bigtiff)
        red_name = Path(options['out_fname'])
        fname = red_name.parent / (red_name.stem + "_preprocessed.pickle")
        preprocessing_settings.path_to_previous_warp_matrices = fname

        # Reuse red only if it was saved without background subtraction and subtraction is still off; a saved red can
        # not be checked against the current background, so with background subtraction it is always redone
        reuse_red = (Path(red_output_fname).exists() and fname.exists() and not do_subtraction
                     and preprocessing_settings.background_subtraction_applied is False)
        if reuse_red:
            logger.info("Reusing preprocessed red and its saved per-volume alignment")
            if not single_channel:
                preprocessing_settings.load_all_warp_matrices()
        else:
            logger.info("Preprocessing red...")
            preprocessing_settings.do_mirroring = False
            assert preprocessing_settings.to_save_warp_matrices
            write_data_subset_using_config(cfg, preprocessing_settings=preprocessing_settings,
                                           which_channel='red', **options)

        if single_channel:
            # Point green to the same file as red; nothing is stored twice
            _alias_green_to_red_preprocessed_data(preprocessing_settings, red_output_fname)
        else:
            # Third the green channel will read the warp matrices per-volume (step 2) and between cameras (step 1)
            logger.info("Preprocessing green...")
            options['out_fname'] = green_output_fname
            options['save_fname_in_red_not_green'] = False
            preprocessing_settings.to_use_previous_warp_matrices = True
            if cfg.config['dataset_params']['red_and_green_mirrored']:
                preprocessing_settings.do_mirroring = True
            write_data_subset_using_config(cfg, preprocessing_settings=preprocessing_settings,
                                           which_channel='green', **options)

        # Save the warp matrices (camera and per-volume) to disk if needed further
        preprocessing_settings.save_all_warp_matrices(save_per_volume=not reuse_red)

        # Also saving bounding boxes for future segmentation (speeds up and dramatically reduces false positives)
        Path(bbox_fname).parent.mkdir(parents=True, exist_ok=True)
        calculate_bounding_boxes_from_cfg_and_save(cfg, bbox_fname, red_not_green=True)

        bbox_fname = preprocessing_cfg.unresolve_absolute_path(bbox_fname)
        # Note: update the config object that was used for preprocessing, not preprocessing_cfg, which was loaded
        # before preprocessing and would overwrite the new filenames and alphas on disk with stale values
        cfg_preprocessing_used = preprocessing_settings.cfg_preprocessing
        cfg_preprocessing_used.config['bounding_boxes_fname'] = bbox_fname
        # Background subtraction either ran on every volume of both channels, or was off
        cfg_preprocessing_used.config['background_subtraction_applied'] = do_subtraction
        preprocessing_settings.background_subtraction_applied = do_subtraction
        logger.info(f"The preprocessed data is {'' if do_subtraction else 'NOT '}background subtracted")
        cfg_preprocessing_used.update_self_on_disk()
    if to_zip_zarr_using_7z:
        # Reload the config file to make sure all filenames are correct
        preprocessing_settings = cfg.get_preprocessing_class()
        zip_zarr_using_config(preprocessing_settings)
    logger.info("Finished.")
