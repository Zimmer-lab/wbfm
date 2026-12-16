import logging
import os
import re
from pathlib import Path
from wbfm.utils.external.utils_neuron_names import name2int_neuron_and_tracklet
from skimage.segmentation import watershed

from dask import compute, delayed
import dask.array as da
import numpy as np
import scipy
from scipy import ndimage as ndi
# from hdmf_zarr import NWBZarrIO
from matplotlib import pyplot as plt
from pynwb import NWBFile, NWBHDF5IO, TimeSeries
from hdmf.common import DynamicTable, VectorData
from pynwb.behavior import BehavioralTimeSeries, SpatialSeries, Position
from pynwb.image import ImageSeries
from pynwb.ophys import ImageSegmentation, PlaneSegmentation, RoiResponseSeries, Fluorescence, DfOverF
from hdmf.data_utils import GenericDataChunkIterator
from dateutil import tz
import pandas as pd
from datetime import datetime
from hdmf.backends.hdf5.h5_utils import H5DataIO
# ndx_mulitchannel_volume is the novel NWB extension for multichannel optophysiology in C. elegans
from ndx_multichannel_volume import CElegansSubject, OpticalChannelReferences, OpticalChannelPlus, ImagingVolume, \
    MultiChannelVolume, MultiChannelVolumeSeries, SegmentationLabels
from skimage.measure import regionprops
from tifffile import tifffile
from tqdm.auto import tqdm
from wbfm.utils.external.utils_pandas import convert_binary_columns_to_one_hot, fill_missing_indices_with_nan

import itertools
from wbfm.utils.nwb.utils_nwb_read import iter_plane_segmentation_tables
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.external.utils_neuron_names import int2name_neuron
from wbfm.utils.projects.utils_project_status import check_all_needed_data_for_step, trace_tables_share_neuron_ids
from wbfm.utils.general.utils_filenames import get_sequential_filename
from wbfm.utils.nwb.nwb_names import UNTRACKED_SEGMENTATION_NAME, SEGMENTATION_UNIT


# Paper-trace mode exported as the dF/F (SignalDFoF) traces.
# Two channels: ratiometric dR/R50. Single channel (ModularProjectConfig.is_single_channel): dF/F50 of the one channel, because
# two-channel modes are meaningless (and raise) on such projects. Kept in one place so the name can follow the trace
# code (see docs/single_channel_design.md).
TWO_CHANNEL_DFF_TRACE_MODE = 'dr_over_r_50'
SINGLE_CHANNEL_DFF_TRACE_MODE = 'df_over_f_50'


def get_nwb_paper_trace_modes(single_channel: bool) -> dict:
    """
    Paper-trace channel_mode used for each exported trace set, keyed by export channel.

    Keys: 'red' (Reference), 'green' (Signal) and 'ratio' (SignalDFoF). Single-channel projects have no Reference:
    their one channel is exported as the Signal, with a single-channel dF/F as SignalDFoF.
    """
    if single_channel:
        return {'green': 'green', 'ratio': SINGLE_CHANNEL_DFF_TRACE_MODE}
    return {'red': 'red', 'green': 'green', 'ratio': TWO_CHANNEL_DFF_TRACE_MODE}


def get_nwb_export_fname(project_data, output_folder, include_image_data: bool) -> str:
    """
    The canonical output path that nwb_using_project_data writes to.

    Callers that want to know where a given project's export will land (for
    example, to skip projects that were already exported) should use this
    instead of re-deriving the name from project_data.shortened_name, so the
    two cannot drift apart.
    """
    return get_nwb_export_fname_from_parts(project_data.shortened_name, output_folder, include_image_data)


def get_nwb_export_fname_from_parts(shortened_name: str, output_folder, include_image_data: bool) -> str:
    """
    Same as get_nwb_export_fname, but from the name string alone.

    Useful when the project object is not (yet) loaded, e.g. to check whether
    an export already exists before submitting a job for it. shortened_name is
    the project directory name (see ProjectData.shortened_name).
    """
    output_fname = os.path.join(output_folder, shortened_name)
    if not include_image_data:
        output_fname = f'{output_fname}_no_image_data'
    return f'{output_fname}.nwb'


def create_vol_seg_centers(name, description, ImagingVolume, positions,
                           labels=None, reference_images=None) -> PlaneSegmentation:
    """
    Use this function to create volume segmentation where each ROI is coordinates
    for a single neuron center in XYZ space.

    Positions should be a 2d array of size (N,3) where N is the number of neurons and
    3 refers to the XYZ coordinates of the neuron in that order.

    Labels should be an array of cellIDs in the same order as the neuron positions.

    From: https://github.com/focolab/NWBelegans/blob/main/NWB_convert.py#L817
    """

    vs = PlaneSegmentation(
        name=name,
        description=description,
        imaging_plane=ImagingVolume,
        reference_images=reference_images
    )

    for i in range(positions.shape[0]):
        voxel_mask = []
        x = positions[i, 0]
        y = positions[i, 1]
        z = positions[i, 2]

        voxel_mask.append([np.uint(x), np.uint(y), np.uint(z), 1])  # add weight of 1 to each ROI

        vs.add_roi(voxel_mask=voxel_mask)

    if labels is None:
        labels = [''] * positions.shape[0]
    else:
        vs.add_column(
            name='ID_labels',
            description='ROI ID labels',
            data=labels.astype(str),
        )
    return vs


_ZIMMER_RECORDING_NAME = re.compile(r'^(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})_(.+)$')


def parse_zimmer_recording_name(name):
    """
    Parse a Zimmer-lab raw data name, which starts with the acquisition date and time.

    Examples: '2022-11-27_15-14_ZIM2165_worm1_GC7b_Ch0bigtiff.btf', '2023-11-21_12-39_wt_worm1_again2_Ch0',
    '2024-09-30_11-31_ZIM2165_immob_o2_worm1'. Any number of underscore-separated parts may follow the time.

    Returns
    -------
    (session_start_time, subject_id, strain), or None if the name does not start with 'YYYY-MM-DD_HH-MM_'.
    subject_id is the recording name without the channel / file suffix (e.g. '2022-11-27_15-14_ZIM2165_worm1_GC7b'),
    so it differs between recordings. strain is the 'ZIM<number>' part, or None if the name has none.
    """
    if name is None:
        return None
    match = _ZIMMER_RECORDING_NAME.match(Path(str(name)).name)
    if match is None:
        return None
    year, month, day, hour, minute, rest = match.groups()
    try:
        session_start_time = datetime(int(year), int(month), int(day), int(hour), int(minute), 0,
                                      tzinfo=tz.gettz("Europe/Vienna"))
    except ValueError:
        return None
    # Drop the channel and file suffix, e.g. '_Ch0bigtiff.btf', '_Ch0_bigtiff.btf', '_Ch0-BH'
    recording = re.sub(r'_Ch\d.*$', '', rest)
    subject_id = f"{year}-{month}-{day}_{hour}-{minute}_{recording}"
    strain_match = re.search(r'ZIM\d+', recording)
    strain = strain_match.group(0) if strain_match else None
    return session_start_time, subject_id, strain


def parse_session_start_time(text):
    """
    Parse an ISO 8601 date and time for an NWB session_start_time (e.g. '2019-05-14T13:20:00+02:00').

    Raises ValueError if it has no time zone: a naive time would silently be read as the converting machine's.
    """
    try:
        value = datetime.fromisoformat(str(text))
    except ValueError as e:
        raise ValueError(f"session_start_time must be an ISO 8601 date and time, got {text!r}") from e
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"session_start_time needs a time zone, e.g. '2019-05-14T13:20:00+02:00'; got {text!r}")
    return value


def zimmer_recording_identity(project_data, session_start_time=None, subject_id=None):
    """
    Session start time, subject id and strain of a Zimmer-lab project.

    Names are tried in order: the raw data files in the project config (red first) and their parent folders, the raw
    data folder, then the project name. The first one starting with 'YYYY-MM-DD_HH-MM_' is used (see
    parse_zimmer_recording_name). Explicit session_start_time / subject_id override the parsed values. Raises
    ValueError if either remains unknown, instead of writing a made-up value.
    """
    candidates = []
    config = getattr(getattr(project_data, 'project_config', None), 'config', None) or {}
    for key in ('red_bigtiff_fname', 'red_fname', 'green_bigtiff_fname', 'green_fname'):
        fname = config.get(key) if hasattr(config, 'get') else None
        if fname:
            candidates.extend(reversed(Path(str(fname)).parts))
    raw_dir = getattr(project_data, 'raw_data_dir', None)
    if raw_dir:
        candidates.append(Path(str(raw_dir)).name)
    candidates.append(getattr(project_data, 'shortened_name', None))

    parsed = next((p for p in map(parse_zimmer_recording_name, candidates) if p is not None), None)
    strain = None
    if parsed is not None:
        parsed_time, parsed_subject, strain = parsed
        session_start_time = session_start_time if session_start_time is not None else parsed_time
        subject_id = subject_id if subject_id is not None else parsed_subject
    if session_start_time is None or subject_id is None:
        raise ValueError(
            f"Could not determine the recording start time and subject of project "
            f"{getattr(project_data, 'shortened_name', None)}: no raw data or project name starts with "
            f"'YYYY-MM-DD_HH-MM_' (tried {[c for c in candidates if c]}). Pass session_start_time and subject_id "
            f"explicitly (for scripts/postprocessing/4+export_as_nwb.py: "
            f"with session_start_time=<ISO 8601 with time zone> subject_id=<name>).")
    return session_start_time, subject_id, strain


def nwb_using_project_data(project_data: ProjectData, include_image_data=True, output_folder=None,
                           enforce_nonoverlapping_behaviors=False, include_high_res_behavior=False, DEBUG=False,
                           session_start_time=None, subject_id=None, experimenter=None):
    """
    Convert a ProjectData class to an NWB h5 file, optionally including all raw image data.

    Following: https://github.com/focolab/NWB/blob/main/NWB_tutorial.ipynb

    Parameters
    ----------
    project_data
    include_high_res_behavior: if True, also export all behavior time series at the full behavior camera frame rate,
        in a separate 'BehaviorHighResolution' processing module (same organization as 'Behavior').
        Note: this is roughly frames_per_volume (~24x) larger than the 'Behavior' module
    session_start_time, subject_id: optional; by default parsed from the raw data names (see
        zimmer_recording_identity), which raises if they cannot be parsed
    experimenter: optional; who recorded the data, as a string or list of strings in 'Last, First' form.
        Written to NWBFile.experimenter; if None (default), no experimenter is written

    Returns
    -------

    """
    try:
        cfg_nwb = project_data.project_config.get_nwb_config()
    except PermissionError:
        logging.warning(f"You do not have permissions for project {project_data.shortened_name} to save NWB files.")
        cfg_nwb = None
    except FileNotFoundError as e:
        # Missing nwb subfolder config (e.g. old project without an nwb folder).
        # Only fatal if no explicit output_folder was given; otherwise continue
        # with the explicit folder (mirrors hybrid-loading behavior elsewhere).
        if output_folder is None and not DEBUG:
            raise e
        logging.warning(f"No nwb config for project {project_data.shortened_name} ({e}); "
                        f"continuing with explicit output_folder.")
        cfg_nwb = None

    if DEBUG:
        logging.warning("DEBUG mode; will not save final output (this is a dry run)")
        output_folder = None
    elif output_folder is None:
        if cfg_nwb is not None:
            # Save within the project_data folder
            output_folder = cfg_nwb.absolute_subfolder
        else:
            raise PermissionError(f"Either project permissions or output folder is required to save NWB files.")

    output_fname = get_nwb_export_fname(project_data, output_folder, include_image_data)

    # Recording identity: start time, subject and strain, parsed from the raw data names unless given explicitly
    session_start_time, subject_id, strain = zimmer_recording_identity(
        project_data, session_start_time=session_start_time, subject_id=subject_id)

    # Unpack metadata (no matter what the stage of the project is)
    print("Calculating metadata...")
    raw_data_cfg = project_data.project_config.get_raw_data_config()
    if strain is None and raw_data_cfg.has_valid_self_path:
        strain = raw_data_cfg.config.get('strain', 'unknown')
    physical_units_class = project_data.physical_unit_conversion
    excitation_lasers = _stored_excitation_lasers_or_none(project_data)

    flag = check_all_needed_data_for_step(project_data.project_config, 5, raise_error=False,
                                          verbose=0)
    if not flag:
        logging.info("Project data is incomplete, will save only the raw data")
        nwbfile, fname = nwb_only_raw_data(project_data, session_start_time, subject_id, strain,
                                           physical_units_class, output_folder, experimenter=experimenter,
                                           excitation_lasers=excitation_lasers)
        return nwbfile, fname

    # Full export recalculates paper traces from disk caches; out-of-date caches would
    # silently write wrong neuron names into the NWB, so fail hard here.
    project_data.data_cacher.raise_if_caches_stale()

    # Unpack traces and locations
    print("Calculating traces...")
    single_channel = project_data.is_single_channel
    # Which paper-trace mode fills each exported channel. The 'ratio' entry is the dF/F-like trace saved as
    # SignalDFoF; the other keys are the background-subtracted channel traces.
    # Single channel: red and green are the same data, so the channel is exported once, as the Signal (no Reference),
    # and the dF/F comes from the single-channel trace mode instead of the (meaningless) ratio.
    paper_trace_modes = get_nwb_paper_trace_modes(single_channel)
    # The tracking dataframes provide positions and labels; 'ratio' reuses those of the base channel
    base_channel = 'green' if single_channel else 'red'
    tracking_sources = {'red': lambda: project_data.red_traces, 'green': lambda: project_data.green_traces}
    gce_quant_dict = {}
    for key in paper_trace_modes:
        source_key = base_channel if key == 'ratio' else key
        gce_quant_dict[key] = tracking_sources[source_key]().swaplevel(i=0, j=1, axis=1).copy()
    # Rename to use manual ids, if they exist
    id_mapping = project_data.neuron_name_to_manual_id_mapping(confidence_threshold=0,
                                                               only_include_confident_labels=True)
    project_neuron_names = {id_mapping.get(name, name): name
                            for name in gce_quant_dict[base_channel].columns.get_level_values(1).unique()}
    for key in gce_quant_dict.keys():
        gce_quant_dict[key].rename(columns=id_mapping, inplace=True, level=1)
    # Store just the background subtracting red or green traces, because we don't want to store the object volume
    # Use the exact options in the paper
    trace_opt = dict(interpolate_nan=True)
    df_traces_dict = {key: project_data.calc_paper_traces(channel_mode=mode, **trace_opt)
                      for key, mode in paper_trace_modes.items()}

    # Paper traces are cached and truncated to num_frames, while the tracking
    # dataframes can be longer (or vice versa). Align to a common time axis
    # and neuron set instead of failing with
    # "Length of values (...) does not match length of index (...)".
    n_common = min([len(df) for df in gce_quant_dict.values()] + [len(df) for df in df_traces_dict.values()])
    for _name, _df in [(f'tracking({k})', v) for k, v in gce_quant_dict.items()] + \
                      [(f'paper({k})', v) for k, v in df_traces_dict.items()]:
        if len(_df) != n_common:
            logging.warning(
                f"NWB export for {project_data.shortened_name}: truncating {_name} "
                f"from {len(_df)} to {n_common} frames to align traces with tracking data. "
                f"Consider refreshing the paper-trace cache if this mismatch is unexpected."
            )
    gce_quant_dict = {k: v.iloc[:n_common].copy() for k, v in gce_quant_dict.items()}
    df_traces_dict = {k: v.iloc[:n_common] for k, v in df_traces_dict.items()}

    # Here we have a subset of columns, so we need to keep only the proper set.
    # Neuron sets must be identical across channels; any difference is a hard
    # error, not something to silently intersect away.
    _sets = {k: set(df.columns) for k, df in df_traces_dict.items()}
    _base_set = _sets[base_channel]
    if not all(s == _base_set for s in _sets.values()):
        _only = {k: sorted(s.difference(*[o for k2, o in _sets.items() if k2 != k]))[:10]
                 for k, s in _sets.items()}
        raise ValueError(
            f"Neuron sets differ between paper-trace channels for "
            f"{project_data.shortened_name}; cannot export NWB. "
            + ", ".join(f"{k}-only={v}" for k, v in _only.items())
            + ", counts=(" + ", ".join(f"{k}={len(s)}" for k, s in _sets.items()) + ")."
        )
    # Tracking frames are not guaranteed to store neurons in the same order as
    # the paper traces, so every check and assignment below is by column name.
    for _frame_name in [k for k in gce_quant_dict if k != 'ratio']:
        _tracked = set(gce_quant_dict[_frame_name].columns.get_level_values(1))
        _missing = sorted(_base_set - _tracked)
        if _missing:
            raise ValueError(
                f"Paper-trace neurons missing from {_frame_name} tracking data for "
                f"{project_data.shortened_name}; cannot export NWB. "
                f"Missing (up to 10): {_missing[:10]} "
                f"({len(_missing)}/{len(_base_set)} missing)."
            )
    kept_columns = list(df_traces_dict[base_channel].columns)
    # Assign one neuron at a time by name. A positional `.values` block
    # assignment would mix up neurons whenever the tracking frame orders them
    # differently than the paper traces.
    for col in kept_columns:
        for key, gce_quant in gce_quant_dict.items():
            gce_quant[('intensity_image', col)] = df_traces_dict[key][col].to_numpy()

    # Then drop any other columns that are not in the kept columns
    gce_quant_dict = {k: v.loc[:, (slice(None), kept_columns)] for k, v in gce_quant_dict.items()}

    # Unpack videos. Single channel: only one video (the signal), instead of the same data twice
    video_channels = [k for k in gce_quant_dict if k != 'ratio']
    if include_image_data:
        all_videos = {'red': lambda: project_data.red_data, 'green': lambda: project_data.green_data}
        calcium_video_dict = {k: all_videos[k]() for k in video_channels}
        segmentation_video = project_data.segmentation
        # NeuronSegmentationID holds raw (pre-tracking) mask IDs, so the raw segmentation is written as well
        raw_segmentation_video = untracked_segmentation_or_none(project_data)
    else:
        calcium_video_dict = {k: None for k in video_channels}
        segmentation_video = None
        raw_segmentation_video = None

    # Unpack behavior video and time seriesdata
    video_class = project_data.worm_posture_class
    if video_class.has_full_kymograph:
        if include_image_data:
            behavior_video = video_class.raw_behavior_video
        else:
            behavior_video = None
        # Index all behavior series in physical time (seconds), matching the traces (rate=volumes_per_second)
        original_use_physical_time = video_class.use_physical_time
        video_class.use_physical_time = True
        try:
            behavior_time_series_dict = _calc_behavior_time_series_dict(
                video_class, fluorescence_fps=True, enforce_nonoverlapping_behaviors=enforce_nonoverlapping_behaviors)
            if include_high_res_behavior:
                # Same organization, but at the full behavior camera frame rate
                behavior_high_res_time_series_dict = _calc_behavior_time_series_dict(
                    video_class, fluorescence_fps=False,
                    enforce_nonoverlapping_behaviors=enforce_nonoverlapping_behaviors)
            else:
                behavior_high_res_time_series_dict = None
        finally:
            video_class.use_physical_time = original_use_physical_time

    else:
        print("No behavior data found")
        behavior_video, behavior_time_series_dict, behavior_high_res_time_series_dict = None, None, None

    # Unpack centroids and segmentation-to-final-id mapping
    df_tracking = project_data.final_tracks

    nwb_file, fname = nwb_with_traces_from_components(calcium_video_dict, segmentation_video, gce_quant_dict,
                                                      session_start_time, subject_id, strain, physical_units_class,
                                                      behavior_video, behavior_time_series_dict, df_tracking,
                                                      output_fname, include_image_data,
                                                      behavior_high_res_time_series_dict=behavior_high_res_time_series_dict,
                                                      project_neuron_names=project_neuron_names,
                                                      raw_segmentation_video=raw_segmentation_video,
                                                      experimenter=experimenter,
                                                      excitation_lasers=excitation_lasers)
    # Update in the project config. The export itself is already saved at this
    # point, so a failure here (e.g. read-only filesystem) is only a warning.
    if cfg_nwb is not None:
        try:
            cfg_nwb.config['nwb_filename'] = fname
            cfg_nwb.update_self_on_disk()
        except OSError as e:
            logging.warning(f"Exported NWB file to {fname}, but could not update "
                            f"the project nwb config ({e}). Continuing.")

    return nwb_file, fname


def _stored_excitation_lasers_or_none(project_data):
    """
    The laser states stored with the project (utils_laser_metadata.stored_excitation_lasers), or None. Only the
    stored copy is used, not the raw data, so that the export does not depend on whether the raw data still exists.
    """
    from wbfm.utils.general.utils_laser_metadata import stored_excitation_lasers
    try:
        return stored_excitation_lasers(project_data.project_config)
    except Exception as e:
        logging.warning(f"Could not read the stored excitation lasers of {project_data.shortened_name} "
                        f"({type(e).__name__}: {e}); exporting without them")
        return None


def untracked_segmentation_or_none(project_data):
    """
    The project's raw (pre-tracking) segmentation, or None if it is only the tracked segmentation under another name.

    That happens when the project was read from an NWB file without an untracked segmentation (the reader then sets
    raw_segmentation = segmentation), directly or through hybrid loading. Writing it would label tracked masks as
    untracked.
    """
    raw = getattr(project_data, 'raw_segmentation', None)
    if raw is None:
        return None
    if raw is getattr(project_data, 'segmentation', None) or getattr(project_data, 'raw_segmentation_is_tracked', False):
        logging.warning("The project's raw_segmentation is the tracked segmentation (no untracked segmentation was "
                        "loaded); not writing it as CalciumSeriesSegmentationUntracked")
        return None
    return raw


def _calc_behavior_time_series_dict(video_class, fluorescence_fps: bool, enforce_nonoverlapping_behaviors=False):
    """
    Build the dictionary of behavior time series to be exported to nwb, at either the fluorescence (volume) frame rate
    or the full behavior camera frame rate.

    Each value is either a dataframe (one sub time series per column) or a dict of dataframes/series.
    """
    opt = dict(fluorescence_fps=fluorescence_fps, reset_index=False)
    behavior_time_series_dict = {}
    behavior_time_series_names = ['angular_velocity', 'head_curvature', 'body_curvature', 'reversal_events',
                                  'velocity',
                                  'ventral_only_body_curvature', 'dorsal_only_body_curvature',
                                  'ventral_only_head_curvature', 'dorsal_only_head_curvature']
    behavior_time_series_dict['continuous_behaviors'] = video_class.calc_behavior_from_alias(behavior_time_series_names,
                                                                                             **opt)
    hilbert_outputs = ['hilbert_phase', 'hilbert_amplitude', 'hilbert_frequency', 'hilbert_carrier']
    for name in hilbert_outputs:
        behavior_time_series_dict[name] = video_class.calc_behavior_from_alias(name, **opt)
    # Also add some more basic time series data
    behavior_time_series_dict['kymograph'] = video_class.curvature(**opt)
    behavior_time_series_dict['stage_position'] = video_class.stage_position(**opt)
    behavior_time_series_dict['eigenworms'] = video_class.eigenworms(**opt)
    # Centerline is split into X and Y; each is stored as a 2d (time x segment) series, like stage_position
    behavior_time_series_dict['centerline'] = {
        'X': video_class.centerlineX(**opt),
        'Y': video_class.centerlineY(**opt)}
    df_centerline_abs = video_class.centerline_absolute_coordinates(**opt)
    behavior_time_series_dict['centerline_absolute'] = {
        xy: df_centerline_abs.xs(xy, level=1, axis=1) for xy in ['X', 'Y']}
    # Also add a dataframe of the discrete behaviors
    from wbfm.utils.general.utils_behavior_annotation import BehaviorCodes
    discrete_time_series_names = BehaviorCodes.default_state_hierarchy(use_strings=True,
                                                                       include_self_collision=True)
    df_discrete = video_class.calc_behavior_from_alias(discrete_time_series_names, include_slowing=True, **opt)
    if enforce_nonoverlapping_behaviors:
        idx = behavior_time_series_dict['continuous_behaviors']['velocity'].index
        df_discrete = convert_binary_columns_to_one_hot(pd.DataFrame(df_discrete, index=idx),
                                                        discrete_time_series_names)
    behavior_time_series_dict['discrete_states'] = df_discrete

    # Different sources (e.g. stage vs. centerline) can differ in length by a few frames, especially at full fps
    # All start at frame 0, so truncate everything to the shortest length to share a common time axis
    all_lengths = {f"{name}/{k}": len(ts) for name, value in behavior_time_series_dict.items()
                   for k, ts in (value.items() if isinstance(value, dict) else [(None, value)])}
    n_min = min(all_lengths.values())
    if n_min != max(all_lengths.values()):
        logging.info(f"Truncating behavior time series (fluorescence_fps={fluorescence_fps}) to a common length "
                     f"of {n_min}; original lengths: {all_lengths}")
        behavior_time_series_dict = {
            name: ({k: ts.iloc[:n_min] for k, ts in value.items()} if isinstance(value, dict) else value.iloc[:n_min])
            for name, value in behavior_time_series_dict.items()}
    return behavior_time_series_dict


def nwb_from_matlab_tracker(matlab_fname, output_folder=None):
    """
    Convert a matlab tracker file to an NWB h5 file.

    Parameters
    ----------
    matlab_fname

    Returns
    -------

    """
    if output_folder is None:
        logging.warning("No output folder specified, will not save final output (this is a dry run)")

    import mat73
    mat = mat73.loadmat(matlab_fname)

    # Unpack variables from matlab file
    session_start_time = mat['added']['dateAdded'][0]
    # This is a string like '26-Jan-2019 10:35:22'; convert to datetime
    session_start_time = datetime.strptime(session_start_time, '%d-%b-%Y %H:%M:%S')
    # Convert the datetime to a string that can be used as a subject_id
    subject_id = session_start_time.strftime("%Y%m%d-%H-%M-%S")

    # Define a regular expression pattern to match "ZIM" followed by numbers
    pattern = r'ZIM(\d+)'
    match = re.search(pattern, matlab_fname)
    if match:
        # Extract the matched substring
        strain = match.group(0)
    else:
        print(f"Pattern 'ZIM' not found in the input string.")
        raise NotImplementedError

    # Unpack traces
    id_names = mat["ID1"]
    raw_colnames = [f"neuron_{i:03d}" for i in range(len(id_names))]
    # colnames = [dummy if ID is None else ID for dummy, ID in zip(raw_colnames, id_names)]
    colnames = raw_colnames
    gce_quant = pd.DataFrame(mat["deltaFOverF"], columns=colnames)
    # Add a new level to the columns to specify the type of data (here, just 'intensity_image')
    gce_quant.columns = pd.MultiIndex.from_product([['intensity_image'], gce_quant.columns])
    gce_dict = gce_quant.to_dict()
    # Also needs to have the additional columns that my freely moving projects do:
    #   ['x', 'y', 'z', 'intensity_image', 'label', 'index']
    # But actually build a dictionary and then convert to dataframe to avoid fragmentation warnings
    n = len(gce_quant)
    t_vec = list(gce_quant.index)
    for name in raw_colnames:
        # The label column has to be correct, i.e. each neuron should have a label such as 'neuron_001' -> 1
        idx = int(name.split('_')[1])
        gce_dict[('label', name)] = {t: idx for t in t_vec}
        # TODO: proper x, y, z, index
        gce_dict[('x', name)] = {t: 1 for t in t_vec}
        gce_dict[('y', name)] = {t: 1 for t in t_vec}
        gce_dict[('z', name)] = {t: 1 for t in t_vec}
        gce_dict[('index', name)] = {t: t for t in t_vec}
    gce_quant = pd.DataFrame(gce_dict)

    # Unpack video
    video_dict = {'red': None}

    # TODO: FIX
    raise NotImplementedError
    # nwb_file = nwb_with_traces_from_components(video_dict, gce_quant, session_start_time, subject_id, strain,
    #                                            physical_units_class=None, output_folder=output_folder)
    # return nwb_file


def nwb_with_traces_from_components(calcium_video_dict, segmentation_video, gce_quant_dict, session_start_time, subject_id, strain,
                                    physical_units_class, behavior_video, behavior_time_series_dict, df_tracking,
                                    output_fname, include_image_data, behavior_high_res_time_series_dict=None,
                                    project_neuron_names=None, raw_segmentation_video=None, experimenter=None,
                                    excitation_lasers=None):
    """
    segmentation_video: tracked segmentation (TZXY), written as CalciumSeriesSegmentation
    raw_segmentation_video: raw segmentation before tracking (TZXY), written as CalciumSeriesSegmentationUntracked.
        The NeuronSegmentationID table holds labels of this one (df_tracking's raw_segmentation_id)
    experimenter: optional; see initialize_nwb_file
    excitation_lasers: laser states of the recording (see zimmer_excitation_optics); None if not recorded
    """
    # Initialize and populate the NWB file
    video_keys = list(calcium_video_dict.keys())
    channel_metadata, excitation_note, off_channels = zimmer_excitation_optics(video_keys, excitation_lasers)
    nwbfile = initialize_nwb_file(session_start_time, strain, subject_id, experimenter=experimenter,
                                  description_note=excitation_note)

    # Get the overall metadata of the imaging device
    device = _zimmer_microscope_device(nwbfile)
    if physical_units_class is None:
        # STUB FOR IMMOBILIZED (which has very messy metadata
        logging.warning("No physical units class provided, using default values")
        grid_spacing = [0.4, 0.4, 0.2]
        rate = 2.0  # Volumes per second
    else:
        grid_spacing = physical_units_class.grid_spacing
        rate = physical_units_class.volumes_per_second
    CalcImagingVolume, order_optical_channels = build_optical_channel_objects(
        device, grid_spacing, video_keys, channel_metadata=channel_metadata,
        description=_calcium_volume_description(excitation_note, excitation_lasers))
    nwbfile.add_imaging_plane(CalcImagingVolume)

    # Add the traces and tracking data
    nwbfile = convert_traces_and_tracking_to_nwb(
        nwbfile, segmentation_video, gce_quant_dict, CalcImagingVolume, physical_units_class, device=device,
        project_neuron_names=project_neuron_names
    )
    # Finish: metadata
    nwbfile.processing['CalciumActivity'].add(order_optical_channels)

    # Add the video data (optional)
    if include_image_data:
        convert_calcium_videos_to_nwb(nwbfile, calcium_video_dict, device, CalcImagingVolume, rate,
                                      comments_note=_off_channels_comment(off_channels))
        CalciumSegSeries = convert_segmentation_video_to_nwb(CalcImagingVolume, device, segmentation_video, physical_units_class=physical_units_class)
        nwbfile.processing['CalciumActivity'].add(CalciumSegSeries)
        if raw_segmentation_video is not None and raw_segmentation_video is segmentation_video:
            logging.warning("raw_segmentation_video is the tracked segmentation; not writing it as untracked")
            raw_segmentation_video = None
        if raw_segmentation_video is not None:
            RawSegSeries = convert_segmentation_video_to_nwb(
                CalcImagingVolume, device, raw_segmentation_video, physical_units_class=physical_units_class,
                name=UNTRACKED_SEGMENTATION_NAME,
                comments="Raw segmentation before tracking: labels are per-volume mask IDs, the IDs used in "
                         "NeuronSegmentationID")
            nwbfile.processing['CalciumActivity'].add(RawSegSeries)
        elif df_tracking is not None:
            logging.warning("No raw segmentation available: NeuronSegmentationID holds raw mask IDs, which do not "
                            "index CalciumSeriesSegmentation (the tracked segmentation)")

    # Add the behavior video and time series, if they exist
    if behavior_video is not None and include_image_data:
        nwbfile = convert_behavior_video_to_nwb(nwbfile, behavior_video, fps=physical_units_class.frames_per_second)
    if behavior_time_series_dict is not None:
        nwbfile = convert_behavior_series_to_nwb(nwbfile, behavior_time_series_dict)
    else:
        print("No behavior time series data found, skipping...")
    if behavior_high_res_time_series_dict is not None:
        nwbfile = convert_behavior_series_to_nwb(nwbfile, behavior_high_res_time_series_dict,
                                                 module_name="BehaviorHighResolution",
                                                 description="Behavioral time series at the behavior camera frame rate")
    
    # Add centroids (output of the tracking), if it exists
    if df_tracking is not None:
        position, dt = df_to_nwb_tracking(df_tracking, rate=rate)
        
        if position is not None:
            nwbfile.processing['CalciumActivity'].add(position)
        else:
            raise ValueError(f"Tracking dataframe was found (shape: {df_tracking.shape}), but could not convert it into centroids")

        if include_image_data:
            # This table is not useful (and perhaps misleading) without the corresponding segmentation
            nwbfile.processing['CalciumActivity'].add(dt)

    if output_fname:
        logging.info(f"Saving NWB file to {output_fname}")
        fname = get_sequential_filename(output_fname)
        with NWBHDF5IO(fname, mode='w') as io:
        # with NWBZarrIO(path=fname, mode="w") as io:
            io.write(nwbfile)
        logging.info(f"Saving successful!")

    return nwbfile, fname


def nwb_only_raw_data(project_data, session_start_time, subject_id, strain, physical_units_class,
                      output_folder=None, experimenter=None, excitation_lasers=None):
    """
    Convert a ProjectData class to an NWB h5 file, but only include the raw data.

    Parameters
    ----------
    project_data
    excitation_lasers: laser states of the recording (see zimmer_excitation_optics); None if not recorded

    Returns
    -------

    """
    # Unpack videos from project_data
    p = project_data.project_config.get_preprocessing_class()
    if project_data.project_config.is_single_channel:
        # Red and green point to the same raw channel; store it once, as the signal
        raw_video_dict = {'green': p.open_raw_data_as_4d_dask(red_not_green=True)}
    else:
        raw_video_dict = {'red': p.open_raw_data_as_4d_dask(red_not_green=True),
                          'green': p.open_raw_data_as_4d_dask(red_not_green=False)}

    # NWB file
    channel_metadata, excitation_note, off_channels = zimmer_excitation_optics(list(raw_video_dict.keys()),
                                                                               excitation_lasers)
    nwbfile = initialize_nwb_file(session_start_time, strain, subject_id, experimenter=experimenter,
                                  description_note=excitation_note)

    device = _zimmer_microscope_device(nwbfile)
    rate = physical_units_class.volumes_per_second
    CalcImagingVolume, order_optical_channels = build_optical_channel_objects(
        device, physical_units_class.grid_spacing, list(raw_video_dict.keys()), channel_metadata=channel_metadata,
        description=_calcium_volume_description(excitation_note, excitation_lasers))
    nwbfile.add_imaging_plane(CalcImagingVolume)
    convert_calcium_videos_to_nwb(nwbfile, raw_video_dict, device, CalcImagingVolume, rate, raw_videos=True,
                                  comments_note=_off_channels_comment(off_channels))

    # Create a stub processing module, because I'm not sure where else the channel order should go
    calcium_imaging_module = nwbfile.create_processing_module(
        name='CalciumActivity',
        description='Calcium time series metadata, segmentation, and fluorescence data (STUB)'
    )
    calcium_imaging_module.add(order_optical_channels)

    # Save the NWB file
    fname = None
    if output_folder:
        fname = os.path.join(output_folder, subject_id + '.nwb')
        logging.info(f"Saving NWB file to {fname}")
        with NWBHDF5IO(fname, mode='w') as io:
            io.write(nwbfile)
        logging.info(f"Saving successful!")

    return nwbfile, fname


def initialize_nwb_file(session_start_time, strain, subject_id, experimenter=None, description_note=None):
    """
    experimenter: optional; who recorded the data, as a string or list of strings in 'Last, First' form
        (e.g. 'Rey, Ulises'). If None (default), NWBFile.experimenter is not written
    description_note: optional text appended to the session description (e.g. the excitation lasers)
    """
    print("Initializing nwb file...")
    if isinstance(experimenter, str):
        experimenter = [experimenter]
    elif experimenter is not None:
        experimenter = list(experimenter)
    session_description = 'Add a description for the experiment/session. Can be just long form text'
    if description_note:
        session_description = f"{session_description}. {description_note}"
    nwbfile = NWBFile(
        session_description=session_description,
        # Can use any identity marker that is specific to an individual trial. We use date-time to specify trials
        identifier=session_start_time.strftime("%Y%m%d-%H-%M-%S"),
        # Specify date and time of trial. Datetime entries are in order Year, Month, Day, Hour, Minute, Second. Not all entries are necessary
        session_start_time=session_start_time,
        lab='Zimmer lab',
        institution='University of Vienna',
        related_publications='',
        experimenter=experimenter
    )
    nwbfile.subject = CElegansSubject(
        # This is the same as the NWBFile identifier for us, but does not have to be. It should just identify the subject for this trial uniquely.
        subject_id=subject_id,
        # Age is optional but should be specified in ISO 8601 duration format similarly to what is shown here for growth_stage_time
        # age = pd.Timedelta(hours=2, minutes=30).isoformat(),
        # Date of birth is a required field but if you do not know or if it's not relevant, you can just use the current date or the date of the experiment
        date_of_birth=session_start_time,
        # Specify growth stage of worm - should be one of two-fold, three-fold, L1-L4, YA, OA, dauer, post-dauer L4, post-dauer YA, post-dauer OA
        growth_stage='YA',
        # Optional: specify time in current growth stage
        # growth_stage_time=pd.Timedelta(hours=2, minutes=30).isoformat(),
        # Specify temperature at which animal was cultivated
        cultivation_temp=20.,
        description="free form text description, can include whatever you want here",
        # Currently using the ontobee species link until NWB adds support for C. elegans
        species="http://purl.obolibrary.org/obo/NCBITaxon_6239",
        # Currently just using O for other until support added for other gender specifications
        sex="O",
        strain=strain
    )
    return nwbfile


# Optics of the Zimmer-lab WBFM setup, per channel: (fluorophore, excitation nm, emission center nm, emission width nm)
ZIMMER_CHANNEL_OPTICS = {
    'red': ("mScarlet", 561., 617., 73.),
    'green': ("GFP-GCaMP", 488., 525., 50.),
}


def laser_properties(channel_str='red'):
    """
    Zimmer-setup optics of one channel.

    Returns (emission_lambda, emission_delta, excitation_lambda, laser_description, laser_tuple), where laser_tuple
    is (fluorophore, description, 'excitation-emission-width' string), the form build_optical_channel_objects
    takes; its description is laser_description plus the emission filter.
    """
    if channel_str not in ZIMMER_CHANNEL_OPTICS:
        raise ValueError(f"Unknown channel string: {channel_str}")
    fluorophore, excitation_lambda, emission_lambda, emission_delta = ZIMMER_CHANNEL_OPTICS[channel_str]
    laser_description = (f'{fluorophore} channel, {excitation_lambda} nm excitation, '
                         f'{emission_lambda}/{emission_delta} nm emission')
    laser_tuple = (fluorophore, f"{laser_description}; emission filter Chroma ET {emission_lambda}/{emission_delta}",
                   f"{excitation_lambda}-{emission_lambda}-{emission_delta}m")
    return emission_lambda, emission_delta, excitation_lambda, laser_description, laser_tuple


def _format_wavelengths(wavelengths):
    wavelengths = [f"{w:g}" for w in wavelengths]
    return (" and ".join(wavelengths) if len(wavelengths) <= 2 else ", ".join(wavelengths)) + " nm"


def _format_set_points(df):
    values = [f"{v:g}" for v in pd.unique(df.power_set_point.dropna())]
    return "/".join(values) if values else "not saved"


def zimmer_excitation_optics(video_keys: list, lasers: dict = None):
    """
    Excitation of the Zimmer-setup channels in video_keys ('red' / 'green'), given the laser states of the recording
    (as from utils_laser_metadata.stored_excitation_lasers; None if they are not recorded).

    The optical channels keep the default Zimmer optics (laser_properties) when the laser of each channel's
    fluorophore was on, or when its state is missing in any sampled volume. A channel whose fluorophore's laser was
    off in every sampled volume (e.g. green in a 561 nm only recording) gets the excitation that reached the sample: the
    one known laser that was on, or NaN if that is not a single known wavelength (also if a source of unknown
    wavelength was on). Its description says that its fluorophore was not excited. A laser whose source is not in the
    metadata at all is not taken to be off: its channel keeps the default optics, and the note says its state is
    unknown.

    Wavelengths come from lasers['laser_sources'] (the mapping the summary was made with; default LASER_SOURCES).

    Returns
    -------
    channel_metadata: for build_optical_channel_objects; None means the default Zimmer optics
    excitation_note: sentences on the excitation lasers (or that they were not recorded), for the file and imaging
        volume descriptions
    off_channels: the keys of channels whose fluorophore's laser was off
    """
    if lasers is None:
        defaults = [f"{ZIMMER_CHANNEL_OPTICS[k][1]:g} nm for {ZIMMER_CHANNEL_OPTICS[k][0]}" for k in video_keys]
        note = ("Excitation lasers: not recorded with this project (which lasers were on is only saved in the raw "
                "NDTiff metadata); the optical channels give the setup's standard excitation ("
                + ", ".join(defaults) + "), not the recorded laser states.")
        return None, note, []

    from wbfm.utils.general.utils_laser_metadata import LASER_SOURCES, emitting
    # An empty mapping is valid (no source has a known wavelength); the default is only for a missing one
    laser_sources = lasers.get('laser_sources')
    laser_sources = LASER_SOURCES if laser_sources is None else laser_sources
    lasers_on = [float(w) for w in lasers['lasers_on']]
    unknown_on = list(lasers.get('unknown_sources_on') or [])
    states = lasers.get('states')
    # Check each source separately, even if several sources share a wavelength. A missing emission has no row.
    sampled_volumes = set(lasers.get('sampled_volumes') or [])
    observed = {}
    if states is not None and len(states):
        if 'time' in states:
            sampled_volumes = sampled_volumes or set(states.time)
            observed = {s: set(rows.time) for s, rows in states.groupby('source')}
        else:
            observed = {s: {0} for s in states.source}  # Single image
    n_volumes = len(sampled_volumes)  # Includes volumes without laser states in their metadata
    sampled = f", at {n_volumes} volumes sampled over the recording" if n_volumes else ""
    on_str = _format_wavelengths(lasers_on) if lasers_on else "none of the known lasers"
    note = f"Excitation lasers on (Micro-Manager device states in the raw NDTiff metadata{sampled}): {on_str}."
    if states is not None and len(states):
        on_sources = sorted(set(states.source[emitting(states)]))
        known = [s for s in on_sources if s in laser_sources]
        if known:
            note += " Laser power set points (laser controller units): " + ", ".join(
                f"{laser_sources[s]:g} nm ({s}) {_format_set_points(states[states.source == s])}"
                for s in known) + "."
    if unknown_on:
        note += (" Also on, with unknown wavelength: " + ", ".join(unknown_on) + ".")
    if not lasers.get('constant', True):
        note += (" The laser states were not the same in all sampled volumes (they changed, or a source was not "
                 "reported in every volume).")

    channel_metadata, off_channels = [], []
    for key in video_keys:
        fluorophore, excitation, emission, width = ZIMMER_CHANNEL_OPTICS[key]
        observations = [observed.get(s, set()) for s, w in laser_sources.items() if float(w) == excitation]
        if any(observations) and not all(sampled_volumes <= times for times in observations):
            channel_metadata.append(laser_properties(key)[-1])
            note += (f" The state of the {excitation:g} nm laser is incomplete because some sampled volumes lack "
                     f"source data. The {fluorophore} channel gives the standard {excitation:g} nm excitation.")
            continue
        if excitation in lasers_on:
            channel_metadata.append(laser_properties(key)[-1])
            continue
        if not any(observations):
            # Not in the metadata: unknown, not off
            channel_metadata.append(laser_properties(key)[-1])
            note += (f" The state of the {excitation:g} nm laser is not in the metadata; the {fluorophore} channel "
                     f"gives the standard {excitation:g} nm excitation.")
            continue
        off_channels.append(key)
        single = len(lasers_on) == 1 and not unknown_on
        actual = lasers_on[0] if single else np.nan
        actual_str = f"{actual:g} nm" if single else "unknown"
        description = (f"{fluorophore} emission channel, {emission}/{width} nm emission; the {excitation:g} nm laser "
                       f"was off in this recording (excitation: {actual_str}), so {fluorophore} was not excited; "
                       f"emission filter Chroma ET {emission}/{width}")
        channel_metadata.append((fluorophore, description, f"{actual}-{emission}-{width}m"))
        note += (f" The {excitation:g} nm laser was off, so {fluorophore} was not excited "
                 f"(the {fluorophore} channel has excitation {actual_str}).")
    if not off_channels:
        channel_metadata = None
    elif len(video_keys) == 1:
        # Custom excitation bypasses the default warning in build_optical_channel_objects.
        logging.warning(f"Single-channel NWB export assumes {channel_metadata[0][0]} and its emission filter. "
                        "Verify the fluorophore and wavelengths against the acquisition metadata.")
    return channel_metadata, note, off_channels


def _calcium_volume_description(excitation_note, excitation_lasers):
    """With recorded laser states, the imaging volume description also has them; otherwise it is the default"""
    if excitation_lasers is None:
        return None
    return f"Imaging plane used to acquire calcium imaging data. {excitation_note}"


def _off_channels_comment(off_channels):
    if not off_channels:
        return None
    names = ", ".join(ZIMMER_CHANNEL_OPTICS[k][0] for k in off_channels)
    return f"However, the excitation laser of {names} was off in this recording; see the optical channel descriptions"


def convert_calcium_videos_to_nwb(nwbfile, video_dict: dict, device, CalcImagingVolume, rate, raw_videos=False,
                                  comments_note=None):
    print("Initializing imaging channels...")
    # Convert a dictionary of video data into a single multi-channel numpy array
    # With proper metadata
    # Stack the dask arrays lazily along a new channel axis
    video_list = list(video_dict.values())
    video_data = da.stack(video_list, axis=-1)
    # Reshape to be TXYZC from TZXYC
    video_data = video_data.transpose(0, 2, 3, 1, 4)
    chunk_shape = list(video_data.shape[1:-1])  # Remove time point and channel
    chunk_shape.append(1)  # Add the channel
    chunk_shape.insert(0, 1)  # Add the time point

    # The DataChunkIterator wraps the data generator function and will stitch together the chunks as it iteratively reads over the full file
    if video_data is not None:
        data = CustomDataChunkIterator(
            array=video_data,
            # this will be the max shape of the final image. Can leave blank or set as the size of your full data if you know that ahead of time
            # maxshape=None,
            # buffer_size=10,
            chunk_shape=tuple(chunk_shape)
        )
        wrapped_data = H5DataIO(data=data, compression="gzip", compression_opts=4)
    else:
        wrapped_data = H5DataIO(np.zeros((1, 1, 1, 1), dtype=np.uint8), compression='gzip')

    if len(video_dict) == 1:
        # Single-channel recording: C = 1, and there is no reference channel
        comments = "Single fluorescence channel (GFP-GCaMP signal); there is no reference channel"
    else:
        comments = "GFP-GCaMP channel is the GCaMP signal, mScarlet is the reference signal"
    if comments_note:
        comments = f"{comments}. {comments_note}"

    calcium_image_series = MultiChannelVolumeSeries(
        name="CalciumImageSeries" if not raw_videos else "RawCalciumImageSeries",
        description="Raw GCaMP series images",
        comments=comments,
        data=wrapped_data,
        device=device,
        unit="Voxel gray counts",
        # scan_line_rate=None,  # TODO: what is this?
        resolution=1.,
        #smallest meaningful difference (in specified unit) between values in data: i.e. level of precision
        rate=rate,
        imaging_volume=CalcImagingVolume,
        dimension=video_data.shape if video_data is not None else None,
    )

    nwbfile.add_acquisition(calcium_image_series)


def unrecorded_optics_channel_metadata(red_description, green_description):
    """
    channel_metadata for build_optical_channel_objects, for data whose fluorophores and optics are not recorded.

    Channels are named 'red' and 'green'. Their wavelengths are unknown: they are written as NaN (no wavelength
    string), as each description says.
    """
    note = ("fluorophore, excitation and emission are not recorded in the source data; the wavelengths are unknown "
            "and written as NaN")
    return [("red", f"{red_description}; {note}", None),
            ("green", f"{green_description}; {note}", None)]


def build_optical_channel_objects(device, grid_spacing, video_keys: list, channel_metadata=None, description=None):
    """
    channel_metadata: optional list of (name, description, 'excitation-emission-bandwidth' string) per video key,
        for data not taken on the Zimmer setup, or with other lasers on (zimmer_excitation_optics). By default the
        Zimmer optics (laser_properties) are used.
        A wavelength string of None means the optics are unknown: the wavelengths are written as NaN, and the
        channel order lists '<name>: wavelengths unknown'.
    description: of the imaging volume; default 'Imaging plane used to acquire calcium imaging data'
    """
    if channel_metadata is not None:
        if len(channel_metadata) != len(video_keys):
            raise ValueError(f"Expected one channel_metadata entry per video key {video_keys}, got {channel_metadata}")
    elif len(video_keys) == 1:
        logging.warning("Single-channel NWB export assumes GFP-GCaMP optics (488 nm excitation). "
                        "Verify the fluorophore and wavelengths against the acquisition metadata.")
    # The loop below takes the list of channels and converts it into a list of OpticalChannelPlus objects which hold the metadata
    # for the optical channels used in the experiment
    if channel_metadata is not None:
        CalcChannels = list(channel_metadata)
    else:
        CalcChannels = [laser_properties(key)[-1] for key in video_keys]
    CalcOptChannels = []
    CalcOptChanRefData = []
    for fluor, des, wave in CalcChannels:
        if wave is None:
            excite, emiss_mid, emiss_range = np.nan, np.nan, np.nan
            wave = f"{fluor}: wavelengths unknown"
        else:
            excite = float(wave.split('-')[0])
            emiss_mid = float(wave.split('-')[1])
            emiss_range = float(wave.split('-')[2][:-1])
        OptChan = OpticalChannelPlus(
            name=fluor,
            description=des,
            excitation_lambda=excite,
            excitation_range=[excite - 1.5, excite + 1.5],
            emission_range=[emiss_mid - emiss_range / 2, emiss_mid + emiss_range / 2],
            emission_lambda=emiss_mid
        )
        CalcOptChannels.append(OptChan)
        CalcOptChanRefData.append(wave)
    # This object just contains references to the order of channels because OptChannels does not preserve ordering
    order_optical_channels = OpticalChannelReferences(
        name='order_optical_channels',
        channels=CalcOptChanRefData
    )

    CalcImagingVolume = ImagingVolume(
        name='CalciumImVol',
        description=description or 'Imaging plane used to acquire calcium imaging data',
        optical_channel_plus=CalcOptChannels,
        order_optical_channels=order_optical_channels,
        device=device,
        location='Worm head',
        grid_spacing=grid_spacing,
        grid_spacing_unit='um',
        reference_frame='Worm head'
    )
    return CalcImagingVolume, order_optical_channels


def _iter_volumes(video_data):
    """
    Expects a 5d input (TXYZC), yields a 4d image: XYZC

    In other words, no transposing is done here

    Note: only actually interates over the first dimension; data could be fewer (e.g. no channel)

    """
    if video_data is None:
        return None

    # We iterate through all of the timepoints and yield each timepoint back to the DataChunkIterator
    for i in range(video_data.shape[0]):
        # Make sure array ends up as the correct dtype coming out of this function (the dtype that your data was collected as)
        yield video_data[i]
    return


def convert_traces_and_tracking_to_nwb(nwbfile, segmentation_video, gce_quant_dict, CalcImagingVolume,
                                       physical_units_class, device, DEBUG=False, project_neuron_names=None):
    """
    gce_quant_dict has keys 'green' (Signal), 'ratio' (SignalDFoF) and, for two-channel data, 'red' (Reference).
    Single-channel data (no 'red' key) is written without ReferenceFluorescence; positions and IDs then come from the
    signal channel instead of the reference channel.
    """
    print("Converting traces and tracking to nwb format...")
    has_reference = 'red' in gce_quant_dict
    coords_key = 'red' if has_reference else 'green'
    gce_quant_nwb = {key: convert_tracking_dataframe_to_nwb_format(gce_quant_dict[key], DEBUG)
                     for key in gce_quant_dict}

    rate = physical_units_class.volumes_per_second

    # Extract the blobs (with time series) from each channel
    blobquant_dict = {key: None for key in gce_quant_nwb}
    roi_rows = gce_quant_nwb[coords_key].drop_duplicates('blob_ix')
    for idx in tqdm(roi_rows['blob_ix'], leave=False, disable=not DEBUG,
                    desc="Extracting segmentation ids..."):
        for key, gce_quant in gce_quant_nwb.items():
            blobquant_dict[key] = _add_blob(gce_quant[gce_quant['blob_ix'] == idx], blobquant_dict[key])
    blobquant_coords = blobquant_dict[coords_key]

    print("Extracting segmentation coordinates...")
    volsegs = []
    for t in tqdm(range(blobquant_coords.shape[1]), leave=False, disable=not DEBUG):
        blobs = blobquant_coords[:, t, 0:3]
        IDs = blobquant_coords[:, t, 4]
        labels = IDs.astype(str)
        labels = np.where(labels != 'nan', labels, '')

        vsname = 'Seg_tpoint_' + str(t)
        description = 'Neuron segmentation for time point ' + str(t) + ' in calcium image series'
        volseg = create_vol_seg_centers(vsname, description, CalcImagingVolume, blobs, labels=labels)

        volsegs.append(volseg)


    CalcImSegCoords = ImageSegmentation(
        name='CalciumSeriesSegmentationCoords',
        plane_segmentations=volsegs,
        # reference_images=one_p_series,  # optional
    )

    # Do not repeat ids for all time points: one summary ID per blob, taken as
    # the most common non-empty ID across time. Sampling frame 0 only loses
    # IDs for datasets with tracking gaps at the start of the recording
    # (e.g. 2023-11-30_13-58_wt_worm3_FM kept only 3 of 36 IDs that way).
    calc_IDs = _summary_ids_from_blobquant(blobquant_coords)
    calc_labels = calc_IDs.astype(str)
    calc_labels = np.where(['neuron' not in n for n in calc_labels], calc_labels, '')
    Calclabels = SegmentationLabels(
        name='NeuronIDs',
        labels=calc_labels,
        description='Calcium segmentation labels with xyz coordinates',
        ImageSegmentation=CalcImSegCoords,
        # MCVSeriesSegmentation=CalcImSeg,
    )

    # All response series reference this table. Keep the project ID even for manually named neurons.
    if project_neuron_names is not None:
        volsegs[0].add_column(name='project_neuron_id', description='Original neuron name in the WBFM project',
                              data=[project_neuron_names[name] for name in roi_rows['neuron_name']])
    rt_region = volsegs[0].create_roi_table_region(
        description='Segmented neurons associated with calcium image series. This rt_region uses the location of the neurons at the first time point',
        region=list(np.arange(blobquant_coords.shape[0]))
    )

    # Take only gce quantification column and transpose so time is in the first dimension
    gce_data_green = np.transpose(blobquant_dict['green'][:, :, 3]).astype(float)
    gce_data_ratio = np.transpose(blobquant_dict['ratio'][:, :, 3]).astype(float)

    if has_reference:
        gce_data_red = np.transpose(blobquant_dict['red'][:, :, 3]).astype(float)
        # Traces: Red (reference)
        RefRoiResponse = RoiResponseSeries(
            #See https://pynwb.readthedocs.io/en/stable/pynwb.ophys.html#pynwb.ophys.RoiResponseSeries for additional key word argument options
            name='ReferenceCalciumImResponseSeries',
            description='Fluorescence for reference channel in calcium imaging',
            data=gce_data_red,  #first dimension should represent time and second dimension should represent ROIs
            rois=rt_region,
            unit='integrated image intensity',  #the unit of measurement for the data input here
            rate=rate
        )

        RefFluor = Fluorescence(
            name='ReferenceFluorescence',
            roi_response_series=RefRoiResponse
        )
    else:
        # Single channel: no reference channel to save
        RefFluor = None

    # If you have raw fluorescence values rather than DFoF use the Fluorescence object instead of the DfOverF object to save your RoiResponseSeries
    SignalRoiResponse = RoiResponseSeries(
        # See https://pynwb.readthedocs.io/en/stable/pynwb.ophys.html#pynwb.ophys.RoiResponseSeries for additional key word argument options
        name='SignalCalciumImResponseSeries',
        description='Green fluorescence activity for calcium imaging data',
        data=gce_data_green,
        rois=rt_region,
        unit='integrated image intensity',
        rate=rate,
    )

    SignalFluor = Fluorescence(
        name='SignalFluorescence',
        roi_response_series=SignalRoiResponse
    )

    # Final "ratio" values (dr/r50), or for single-channel data the dF/F of the one channel
    if has_reference:
        dff_description = 'dR/R50 fluorescence activity for calcium imaging data'
    else:
        dff_description = (f'dF/F fluorescence activity for single-channel calcium imaging data (no reference '
                           f'channel; trace mode {SINGLE_CHANNEL_DFF_TRACE_MODE})')
    RatioRoiResponse = RoiResponseSeries(
        # See https://pynwb.readthedocs.io/en/stable/pynwb.ophys.html#pynwb.ophys.RoiResponseSeries for additional key word argument options
        name='SignalCalciumImResponseSeries',
        description=dff_description,
        data=gce_data_ratio,
        rois=rt_region,
        unit='integrated image intensity',
        rate=rate,
    )

    RatioFluor = DfOverF(  # Change to Fluorescence if using raw fluorescence
        name='SignalDFoF',
        roi_response_series=RatioRoiResponse
    )

    # Add data under the processed module
    calcium_imaging_module = nwbfile.create_processing_module(
        name='CalciumActivity',
        description='Calcium time series metadata, segmentation, and fluorescence data'
    )

    # Finish: segmentation
    calcium_imaging_module.add(Calclabels)
    calcium_imaging_module.add(CalcImSegCoords)
    # Finish: signal time series
    calcium_imaging_module.add(SignalFluor)
    if RefFluor is not None:
        calcium_imaging_module.add(RefFluor)
    calcium_imaging_module.add(RatioFluor)

    return nwbfile


def convert_segmentation_video_to_nwb(CalcImagingVolume, device, segmentation_video, physical_units_class,
                                     name="CalciumSeriesSegmentation",
                                     comments="Tracked segmentation: a neuron keeps the same label in every volume"):
    rate = physical_units_class.volumes_per_second
    # Convert segmentation video from TZXY to TXYZ; on-disk (e.g. zarr) arrays are read one volume at a time
    if not isinstance(segmentation_video, (np.ndarray, da.Array)):
        segmentation_video = da.from_array(segmentation_video, chunks=(1,) + tuple(segmentation_video.shape[1:]))
    segmentation_video = segmentation_video.transpose([0, 2, 3, 1])
    chunk_shape = list(segmentation_video.shape[1:])  # One time point
    chunk_shape.insert(0, 1)  # Add the time point
    # Build a generator (like the raw data) but for the segmentation data
    data = CustomDataChunkIterator(
        array=segmentation_video,
        # this will be the max shape of the final image. Can leave blank or set as the size of your full data if you know that ahead of time
        # maxshape=None,
        # buffer_size=10,
        chunk_shape=tuple(chunk_shape)
    )
    wrapped_data = H5DataIO(data=data, compression="gzip", compression_opts=4)
    CalciumSegSeries = MultiChannelVolumeSeries(
        name=name,
        description="Series of indexed masks associated with calcium segmentation",
        comments=comments,
        data=wrapped_data,  # data here should be series of indexed masks
        # Elements below can be kept the same as the CalciumImageSeries defined above
        device=device,
        unit=SEGMENTATION_UNIT,
        dimension=segmentation_video.shape,  # This should be the shape of the video in TXYZ
        resolution=1.,
        # smallest meaningful difference (in specified unit) between values in data: i.e. level of precision
        rate=rate,  # sampling rate in hz
        imaging_volume=CalcImagingVolume
    )
    return CalciumSegSeries


def convert_behavior_video_to_nwb(nwbfile, behavior_video, fps):
    print("Converting behavior to nwb format...")
    # Behavior is expected to be TXY (time, y, x). Chunk one frame at a time:
    # using the whole video as a single chunk exceeds the HDF5 4GB chunk limit
    # (e.g. 40008x700x688 uint8 ~19GB) and fails with
    # "Could not create dataset data in /processing/BF_NIR/BrightFieldNIR".
    # It would also require loading the full video into memory at once.
    if behavior_video.ndim != 3:
        logging.warning(
            f"Expected 3D behavior video (TXY), got shape {behavior_video.shape}; "
            f"attempting to squeeze singleton dimensions."
        )
        behavior_video = da.squeeze(behavior_video) if hasattr(behavior_video, 'compute') else np.squeeze(behavior_video)
    if behavior_video.ndim != 3:
        raise ValueError(
            f"Behavior video must be 3D (TXY) for NWB export, got shape {behavior_video.shape}."
        )
    chunk_shape = (1,) + tuple(behavior_video.shape[1:])

    # Build a generator (like the raw data) but for the behavior data
    data = CustomDataChunkIterator(
        array=behavior_video,
        chunk_shape=tuple(chunk_shape)
    )
    wrapped_data = H5DataIO(data=data, compression="gzip", compression_opts=4)

    behavior_video_series = ImageSeries(
        name="BrightFieldNIR",
        description="Behavioral image in near-infrared light",
        data=wrapped_data,
        unit="seconds",
        rate=fps
    )

    # Create new processing module for the behavior video
    behavior_module = nwbfile.create_processing_module(name="BF_NIR",
                                                       description="Behavioral image in near-infrared light")
    behavior_module.add(behavior_video_series)

    return nwbfile


def convert_behavior_series_to_nwb(nwbfile, behavior_time_series_dict, module_name="Behavior",
                                   description="Behavioral time series"):
    print(f"Converting behavior time series to nwb format (module: {module_name})...")
    behavior_module = nwbfile.create_processing_module(name=module_name, description=description)

    for name, time_series in behavior_time_series_dict.items():
        unit = 'seconds'
        if isinstance(time_series, np.ndarray):
            raise NotImplementedError
            # data = time_series
            # timestamps = np.arange(len(data))
            # unit = 'frames'
        elif isinstance(time_series, dict):
            keys = list(time_series.keys())
            timestamps = time_series[keys[0]].index.values
            _time_series_columns = time_series
        else:
            # Assume pandas dataframe
            # data = time_series.values
            timestamps = time_series.index.values
            # each column should be stored as a sub time series
            _time_series_columns = time_series.to_dict(orient='list')
        time_series_dict = {}
        for colname, coldata in _time_series_columns.items():
            coldata = coldata.values if isinstance(coldata, (pd.Series, pd.DataFrame)) else coldata
            # Convert column name to string, but be careful if it is an integer
            # Specifically if it is <10, it should be padded with zeros to maintain sorting
            if isinstance(colname, int):
                colname = f"{colname:02d}"
            elif isinstance(colname, str):
                pass
            else:
                colname = str(colname)
            time_series_dict[colname] = TimeSeries(name=colname, data=coldata, timestamps=timestamps, unit=unit)
        # This nested requires nested indexing in the final object...
        # _time_series_obj = TimeSeries(name=name, data=data, timestamps=timestamps, unit=unit)
        behavior_module.add(BehavioralTimeSeries(name=name, time_series=time_series_dict))

    return nwbfile


def _add_blob(blob, blobquant):
    blobarr = np.asarray(blob[['X', 'Y', 'Z', 'gce_quant', 'ID']])
    blobarr = blobarr[np.newaxis, :, :]
    if blobquant is None:
        blobquant = blobarr
    else:
        blobquant = np.vstack((blobquant, blobarr))
    return blobquant


def _summary_ids_from_blobquant(blobquant) -> np.ndarray:
    """
    One summary neuron ID per blob, across all time points.

    blobquant has shape (n_blobs, n_times, 5) with the ID string in column 4
    (see _add_blob). Returns the most common non-empty ID per blob.

    Frame 0 must not be used here: datasets with tracking gaps at the start
    of the recording have empty IDs at frame 0 even for confidently
    identified neurons, so sampling frame 0 silently drops almost all IDs.
    """
    summary_ids = []
    for i in range(blobquant.shape[0]):
        ids_this_blob = blobquant[i, :, 4].astype(str)
        ids_this_blob = ids_this_blob[(ids_this_blob != '') & (ids_this_blob != '0') & (ids_this_blob != 'nan')]
        if len(ids_this_blob) == 0:
            summary_ids.append('')
        else:
            values, counts = np.unique(ids_this_blob, return_counts=True)
            summary_ids.append(values[np.argmax(counts)])
    return np.array(summary_ids)


def convert_tracking_dataframe_to_nwb_format(gce_quant_raw, DEBUG=False):
    """
    Converts my tracking dataframe to the format that the NWB tutorial expects, i.e. the Kato lab standard

    Parameters
    ----------
    gce_quant
    DEBUG

    Returns
    -------

    """
    gce_quant = gce_quant_raw.copy()
    # Copy the label column to be blob_ix, but need to manually create the multiindex because it is multiple columns
    new_columns = pd.MultiIndex.from_tuples([('blob_ix', c[1]) for c in gce_quant_raw[['label']].columns])
    gce_quant[new_columns] = gce_quant['label'].copy()
    gce_quant.loc[:, ('blob_ix', slice(None))] = gce_quant.loc[:, ('blob_ix', slice(None))].fillna(
        method='bfill').fillna(method='ffill')
    # Retain the source column name through gaps in its segmentation label.
    gce_quant = gce_quant.stack(level=1, dropna=False).rename_axis(index=['T', 'neuron_name']).reset_index()
    # Replace NaN with 0's, because it has to be int in the end
    gce_quant = gce_quant.fillna(0)
    # Rename columns to be the format of this file
    gce_quant = gce_quant.rename(
        columns={'x': 'X', 'y': 'Y', 'z': 'Z', 'intensity_image': 'gce_quant', 'label': 'ID'})
    if DEBUG:
        print(len(gce_quant['blob_ix'].unique()))  # Count the number of unique blobs in this file
        print(len(gce_quant['T'].unique()))  # Count the number of unique time points in this file
    gce_quant = gce_quant[['X', 'Y', 'Z', 'gce_quant', 'ID', 'T', 'blob_ix', 'neuron_name']]
    gce_quant['ID'] = gce_quant['neuron_name'].where(gce_quant['ID'] != 0, '')

    return gce_quant


def nwb_calcium_data_to_red_green(dat):
    """
    Split an NWB calcium (Multi)ChannelVolumeSeries dataset into red and green dask arrays in pipeline order (TZXY).

    On disk the data is TXYZC (channel last; index 0 = red, 1 = green) or TXYZ. With a single channel (C = 1, as
    written for single-channel projects, or 4d data) both red and green are that one channel. Extra channels are
    ignored. Unlike a squeeze(), this keeps singleton time / z axes.

    Returns
    -------
    red, green, n_channels
    """
    if len(dat.shape) == 4:
        dat_5d = da.from_array(dat, chunks=(1,) + tuple(dat.shape[1:]))[..., np.newaxis]
    elif len(dat.shape) == 5:
        dat_5d = da.from_array(dat, chunks=(1,) + tuple(dat.shape[1:-1]) + (1,))
    else:
        raise ValueError(f"Expected calcium imaging data with 4 (TXYZ) or 5 (TXYZC) dimensions, found {dat.shape}")
    n_channels = dat_5d.shape[-1]
    red = dat_5d[..., 0].transpose((0, 3, 1, 2))
    green = dat_5d[..., 1 if n_channels >= 2 else 0].transpose((0, 3, 1, 2))
    return red, green, n_channels


def nwb_channel_count(nwbfile):
    """Prefer the acquisition's channel axis; use optical channels or trace interfaces for traces-only files."""
    for name in ('CalciumImageSeries', 'RawCalciumImageSeries'):
        if name in nwbfile.acquisition:
            shape = nwbfile.acquisition[name].data.shape
            if len(shape) == 5:
                return shape[-1]
            if len(shape) == 4:
                return 1
    activity = nwbfile.processing.get('CalciumActivity')
    if activity is not None:
        interfaces = activity.data_interfaces
        if 'order_optical_channels' in interfaces:
            return len(interfaces['order_optical_channels'].channels)
        if any(name.startswith('Reference') for name in interfaces):
            return 2
        if any(name.startswith('Signal') for name in interfaces):
            return 1
    return None


def find_nwb_response_series(activity, channel):
    """Use the WBFM series name when present, or an unambiguous series from another exporter."""
    if channel == 'SignalDFoF':
        channel, suffixes = 'Signal', ['DFoF']
    else:
        suffixes = ['Fluorescence', 'RawFluor']
    for suffix in suffixes:
        interface = activity.data_interfaces.get(channel + suffix)
        if interface is None:
            continue
        responses = getattr(interface, 'roi_response_series', interface)
        name = f'{channel}CalciumImResponseSeries'
        if name in responses:
            return responses[name]
        if len(responses) == 1:
            return next(iter(responses.values()))
        logging.warning("No unique %s response series in %s", channel, channel + suffix)
    return None


def _roi_labels(table, indices, coords, read_io):
    if 'ID_labels' not in table.colnames:
        return [''] * len(indices)
    labels = np.asarray(table['ID_labels'][:]).astype(str)
    selected = labels[indices]
    if '' not in selected or coords is None or coords.plane_segmentations.get(table.name) is not table:
        return selected

    # Recover a gap only when the same WBFM ROI ID consistently supplies an unclaimed label.
    ids = np.asarray(table.id[:])[indices]
    candidates = {roi_id: set() for roi_id in ids[selected == '']}
    for name, columns in iter_plane_segmentation_tables(coords, read_io):
        if name.startswith('Seg_tpoint_') and 'ID_labels' in columns:
            for roi_id, label in zip(columns['id'][:], np.asarray(columns['ID_labels'][:]).astype(str)):
                if roi_id in candidates and label:
                    candidates[roi_id].add(label)
    claimed = set(labels)
    recovered = {roi_id: names.pop() for roi_id, names in candidates.items()
                 if len(names) == 1 and names.isdisjoint(claimed)}
    return [label or recovered.get(i, '') for i, label in zip(ids, selected)]


def _project_names(labels):
    return [label if re.fullmatch(r'neuron_\d+', label) else '' for label in labels]


def nwb_response_timebase(series):
    """Read the response clock. Fixed-width filters need a uniform sampling interval."""
    rate = getattr(series, 'rate', None)
    timestamps = getattr(series, 'timestamps', None)
    if timestamps is not None:
        timestamps = np.asarray(timestamps[:], dtype=float)
        steps = np.diff(timestamps)
        if len(steps) and np.isfinite(steps).all() and np.all(steps > 0) and np.allclose(steps, steps[0], atol=0):
            rate = 1 / steps.mean()
    return rate, timestamps


def _response_dataframe(series, coords, read_io):
    """Time by WBFM neuron, using the response series' indices into its NWB ROI table."""
    values = np.asarray(series.data[:])
    if values.ndim == 1:
        values = values[:, None]
    region = getattr(series, 'rois', None)
    indices = np.arange(values.shape[1]) if region is None else np.asarray(region.data[:])
    table = getattr(region, 'table', None)
    if table is None:
        names = [''] * len(indices)
    elif 'project_neuron_id' in table.colnames:
        names = np.asarray(table['project_neuron_id'][:]).astype(str)[indices]
    else:
        names = _project_names(_roi_labels(table, indices, coords, read_io))
    identified = all(names) and len(set(names)) == len(names)
    columns = names if identified else [int2name_neuron(int(i) + 1) for i in indices]
    df = pd.DataFrame(values, columns=columns)
    rate, timestamps = nwb_response_timebase(series)
    df.attrs.update(has_project_neuron_ids=identified, nwb_roi_table_id=getattr(table, 'object_id', None),
                    nwb_response_rate=rate,
                    nwb_starting_time=getattr(series, 'starting_time', None))
    if timestamps is not None:
        df.attrs['nwb_timestamps'] = tuple(timestamps)
    return df


def identified_nwb_table(name, table):
    """Positional ROI numbers are safe only within their own unnamed recording."""
    if table is not None and not table.attrs.get('has_project_neuron_ids', False):
        logging.warning("Skipping NWB %s: ROI identities cannot be matched to named neurons. "
                        "Re-export the project to preserve neuron IDs.", name)
        return None
    return table


_VOXEL_MASK_FEATURES = ['x', 'y', 'z', 'weight']


def _roi_centroids(columns):
    voxels = np.asarray(columns['voxel_mask'][:])
    if voxels.dtype.names:
        voxels = np.column_stack([voxels[field] for field in _VOXEL_MASK_FEATURES])
    points = voxels.astype(float).reshape(-1, 4)
    ends = np.asarray(columns['voxel_mask_index'][:], dtype=int)
    if np.array_equal(ends, np.arange(1, len(points) + 1)):
        # WBFM encodes a missing detection as a single (0, 0, 0) point.
        points[(points[:, :3] == 0).all(axis=1)] = np.nan
        return points
    centroids = np.full((len(ends), 4), np.nan)
    for i, (start, end) in enumerate(zip(np.r_[0, ends[:-1]], ends)):
        roi = points[start:end]
        weight = roi[:, 3].sum()
        if weight > 0 and not (len(roi) == 1 and (roi[0, :3] == 0).all()):
            centroids[i, :3] = np.average(roi[:, :3], axis=0, weights=roi[:, 3])
            centroids[i, 3] = weight
    return centroids


def _read_nwb_positions(coords, read_io):
    """Build one position per volume and ROI, resolving each volume's labels before aligning rows."""
    first = coords.plane_segmentations.get('Seg_tpoint_0')
    project_ids, aliases, positional = {}, {}, {}
    if first is not None:
        ids = first.id[:]
        labels = _roi_labels(first, np.arange(len(ids)), coords, read_io)
        if 'project_neuron_id' in first.colnames:
            names = np.asarray(first['project_neuron_id'][:]).astype(str)
        else:
            names = _project_names(labels)
        project_ids = dict(zip(ids, names))
        aliases = {label: n for label, n in zip(labels, names) if label and n}
        positional = {roi_id: int2name_neuron(i + 1) for i, roi_id in enumerate(ids)}

    values, times, names, identified = [], [], [], []
    for name, columns in iter_plane_segmentation_tables(coords, read_io):
        time = re.fullmatch(r'Seg_tpoint_(\d+)', name)
        if time is None or 'voxel_mask' not in columns:
            continue
        ids = columns['id'][:]
        labels = np.asarray(columns['ID_labels'][:]).astype(str) if 'ID_labels' in columns else [''] * len(ids)
        if 'project_neuron_id' in columns:
            row_names = np.asarray(columns['project_neuron_id'][:]).astype(str)
        else:
            # A label belongs to this volume, even if the previous occupant of its row was named.
            row_names = [aliases.get(label, canonical) if label else project_ids.get(i, '')
                         for i, label, canonical in zip(ids, labels, _project_names(labels))]
        for roi_id, neuron in zip(ids, row_names):
            identified.append(bool(neuron))
            if not neuron:
                if roi_id not in positional:
                    positional[roi_id] = int2name_neuron(len(positional) + 1)
                neuron = positional[roi_id]
            names.append(neuron)
        times.extend([int(time[1])] * len(ids))
        values.append(_roi_centroids(columns))
    if not values:
        return None
    index = pd.MultiIndex.from_arrays([times, names])
    positions = pd.DataFrame(np.concatenate(values), index=index, columns=_VOXEL_MASK_FEATURES)
    if any(identified):
        # Positional names can collide with real names after the exporter filters neurons.
        positions = positions.loc[identified]
    positions = positions.loc[~positions.index.duplicated(keep=False)]
    positions['label'] = [name2int_neuron_and_tracklet(n) for n in positions.index.get_level_values(1)]
    positions = positions.unstack().swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False)
    positions.attrs.update(has_project_neuron_ids=any(identified), nwb_roi_table_id=getattr(first, 'object_id', None))
    return positions


def read_nwb_dff_traces(nwbfile):
    """Read the exported normalization independently of raw fluorescence and position tables."""
    activity = nwbfile.processing.get('CalciumActivity')
    series = find_nwb_response_series(activity, 'SignalDFoF') if activity is not None else None
    if series is not None:
        coords = activity.data_interfaces.get('CalciumSeriesSegmentationCoords')
        return _response_dataframe(series, coords, getattr(nwbfile, 'read_io', None))


def convert_nwb_to_trace_dataframe(nwbfile):
    """Read trace tables by channel. Return separate Positions when no raw fluorescence table carries them."""
    activity = nwbfile.processing['CalciumActivity']
    coords = activity.data_interfaces.get('CalciumSeriesSegmentationCoords')
    read_io = getattr(nwbfile, 'read_io', None)
    responses = {}
    for channel in ('SignalDFoF', 'Signal', 'Reference'):
        series = find_nwb_response_series(activity, channel)
        if series is not None:
            responses[channel] = _response_dataframe(series, coords, read_io)
    positions = _read_nwb_positions(coords, read_io) if coords is not None else None

    # Centroids and segmentation IDs are named independently of response-table row numbers.
    if ('NeuronCentroids' in activity.data_interfaces or 'NeuronSegmentationID' in activity.data_interfaces
            or any(df.attrs['has_project_neuron_ids'] for df in responses.values())
            or (positions is not None and positions.attrs['has_project_neuron_ids'])):
        responses = {k: df for k, df in responses.items() if identified_nwb_table(k, df) is not None}
        positions = identified_nwb_table('positions', positions)

    for channel in ('Signal', 'Reference'):
        fluorescence = responses.get(channel)
        if fluorescence is None:
            continue
        if trace_tables_share_neuron_ids(positions, fluorescence):
            metadata = positions.loc[:, positions.columns.get_level_values(0).isin(fluorescence.columns)]
        else:
            labels = [name2int_neuron_and_tracklet(name) for name in fluorescence.columns]
            metadata = pd.DataFrame(np.broadcast_to(labels, fluorescence.shape), index=fluorescence.index,
                                    columns=pd.MultiIndex.from_product([fluorescence.columns, ['label']]))

        intensities = pd.concat({'intensity_image': fluorescence}, axis=1).swaplevel(0, 1, axis=1)
        traces = metadata.reindex(fluorescence.index).join(intensities)
        traces.attrs = fluorescence.attrs.copy()
        responses[channel] = traces

    if positions is not None and 'Signal' not in responses and 'Reference' not in responses:
        responses['Positions'] = positions
    return responses


def nwb_from_pedro_format(folder_name: str, output_folder=None, experimenter=None):
    """
    Pedro's manually organized format, which contains:
    1. ome.tif for the neuropal stacks
    2. .xlsx for the neuropal ID, with two sheets separated for head and tail
    3. .txt for fiji-exported positions of the ID'ed neurons. This is XY; Z is in the .xlsx file
    4. Optional: ome.tif for the head (if traces are calculated)
    5. Optional: ome.tif for the tail (if traces are calculated)
    6. .mat for metadata and the traces (if traces are calculated)

    Parameters
    ----------
    folder_name

    Returns
    -------

    """
    # Use file names and combine several files into useable format (not nwb yet)
    raw_project_files, df, session_start_time, strain_id, subject_id, fps, traces = \
        unpack_pedro_project(folder_name)

    # Load the neuropal stack (image)
    fname = [f for f in raw_project_files if ('NeuroPAL' in f) and f.endswith('.ome.tif')][0]
    fname = os.path.join(folder_name, fname)
    with tifffile.TiffFile(fname) as f:
        neuropal_stacks = f.asarray()
    # Want to have the dimensions be XYZC
    neuropal_stacks = neuropal_stacks.transpose((3, 2, 0, 1))

    # Pack everything as a NWB file
    nwbfile = initialize_nwb_file(session_start_time, strain_id, subject_id, experimenter=experimenter)

    # Same as the one used for the freely moving experiments
    device = _zimmer_microscope_device(nwbfile)

    # Add neuropal stacks
    nwbfile = add_neuropal_stacks_to_nwb(nwbfile, device, neuropal_stacks)

    # segmentation and IDs
    NeuroPALImSeg = convert_segmentation_to_nwb(nwbfile, df)

    # Add certain things as separate processing modules
    finalize_nwb_processing_modules(NeuroPALImSeg, nwbfile)

    if output_folder:
        fname = os.path.join(output_folder, subject_id + '.nwb')
        logging.info(f"Saving NWB file to {fname}")
        with NWBHDF5IO(fname, mode='w') as io:
            io.write(nwbfile)
        logging.info(f"Saving successful!")

    return nwbfile


def finalize_nwb_processing_modules(NeuroPALImSeg, nwbfile):
    # First, unpack the objects
    calcium_image_series = None
    OpticalChannelRefs = nwbfile.imaging_planes['NeuroPALImVol'].order_optical_channels
    ImSeg = None
    SignalFluor = None
    CalcOptChanRefs = None

    # we add our raw NeuroPAL image to the acquisition module of the base NWB file
    if calcium_image_series is not None:
        nwbfile.add_acquisition(calcium_image_series)
    # we create a processing module for our neuroPAL data
    neuroPAL_module = nwbfile.create_processing_module(
        name='NeuroPAL',
        description='NeuroPAL image metadata and segmentation'
    )
    neuroPAL_module.add(NeuroPALImSeg)
    # neuroPAL_module.add(Seglabels) #optional, include if defining labels in separate SegmentationLabels object
    neuroPAL_module.add(OpticalChannelRefs)

    # we create a processing module for our calcium imaging data
    if ImSeg is not None:
        ophys = nwbfile.create_processing_module(
            name='CalciumActivity',
            description='Calcium time series metadata, segmentation, and fluorescence data'
        )
        ophys.add(ImSeg)
        # ophys.add(CalciumSegSeries) # comment out above line and uncomment this one if using indexed mask approach
        # ophys.add(FirstFrameSeg) # uncomment if using indexed mask approach
        ophys.add(SignalFluor)
        ophys.add(CalcOptChanRefs)
        # ophys.add(RefFluor)
        # ophys.add(ProcFluor)

    return nwbfile


def _zimmer_microscope_device(nwbfile):
    device = nwbfile.create_device(
        name="Spinning disk confocal",
        description="Zeiss Observer.Z1 Inverted Microscope with Yokogawa CSU-X1, "
                    "Zeiss LD LCI Plan-Apochromat 40x WI objective 1.2 NA",
        manufacturer="Zeiss"
    )
    return device


def unpack_pedro_project(folder_name):
    # Unpack the folder name into parts, which will form the basis of the input and output file names
    folder_dirname = Path(folder_name).name
    folder_parts = folder_dirname.split('_')
    raw_project_files = os.listdir(folder_name)
    raw_project_files = [f for f in raw_project_files if not f.startswith('.')]
    # Unpack these parts into metadata for the NWB file
    date_str = folder_parts[0]
    day = int(date_str[:2])
    month = int(date_str[2:4])
    year = int("20" + date_str[4:])
    session_start_time = datetime(year, month, day)
    strain_id = folder_parts[1]
    # Subject is date and then an integer for which worm on that day
    # Get this from the folder name, e.g. <date>_<strain>_worm<id>
    match = re.search(r'worm(\d+)', folder_dirname)
    if match:
        worm_number = int(match.group(1))
    else:
        print(f"Pattern 'worm' not found in the input string.")
        raise NotImplementedError
    subject_id = f"{session_start_time.strftime('%Y%m%d')}-{worm_number:02d}"
    # First load the ID and position data
    # File should be .xlsx and contain "NeuroPAL" in the name
    fname = [f for f in raw_project_files if ('NeuroPAL' in f) and f.endswith('.xlsx')][0]
    fname = os.path.join(folder_name, fname)
    sheet_name_base = f"{folder_parts[0]}_{folder_parts[2]}"
    all_dfs_excel = []
    for suffix in ['head', 'tail']:
        sheet_name = f"{sheet_name_base}_{suffix}"
        try:
            df = pd.read_excel(fname, sheet_name=sheet_name)
            df.loc[~(df['neuron ID'].isnull()), 'body_part'] = suffix
            all_dfs_excel.append(df)
        except ValueError as e:
            print("Did not find sheet", sheet_name, "in file", fname, " this is probably not a problem")
    df = all_dfs_excel[0].copy()
    if len(all_dfs_excel) > 1:
        df.update(all_dfs_excel[1])
    # Now load the XY position data
    fname = [f for f in raw_project_files if ('NeuroPAL' in f) and f.endswith('.txt')][0]
    fname = os.path.join(folder_name, fname)
    df_xy = pd.read_csv(fname, sep='\t', header=None)
    df_xy.columns = ['X', 'Y']
    df = pd.concat([df_xy, df], axis=1)

    # Add column for the z position, which is contained in the comments
    def _convert_comment_to_z(entry):
        if isinstance(entry, str):
            return int(entry.split(' ')[1])
        else:
            return np.nan

    df['Z'] = df['comments'].apply(_convert_comment_to_z)

    # Also load the .mat file to get the frames per second
    # NOT NEEDED IF NO TRACES

    fname = [f for f in raw_project_files if ('MainStruct' in f) and f.endswith('.mat')]
    if len(fname) > 0:
        fname = fname[0]
        fname = os.path.join(folder_name, fname)
        mat = scipy.io.loadmat(fname, simplify_cells=True)

        # Get the core mat dict, which is the only key in this object without __
        mat = mat[[k for k in mat.keys() if '__' not in k][0]]
        fps = mat['fps']

        traces = mat['traces']
    else:
        print(f"No traces found in {folder_name}, setting fps and traces to dummy values")
        fps = 0
        traces = []

    return raw_project_files, df, session_start_time, strain_id, subject_id, fps, traces


def add_neuropal_stacks_to_nwb(nwbfile, device, neuropal_stacks):
    """
    Add a neuropal stack to an existing NWB file.

    Parameters
    ----------
    nwbfile
    device
    neuropal_stacks

    Returns
    -------

    """

    # First, the metadata (hardcoded)

    # Channels is a list of tuples where each tuple contains the fluorophore used, the specific emission filter used, and a short description
    # structured as "excitation wavelength - emission filter center point- width of emission filter in nm"
    # Make sure this list is in the same order as the channels in your data
    channels = [("mNeptune 2.5", "Chroma ET 647/57", "561-647-57m"),
                ("Tag RFP-T", "Chroma ET 586/20", "561-586-20m"),
                ("CyOFP1", "BrightLine HC 617/73", "488-617-73m"),  # excited with blue, observe in red
                ("mTagBFP2", "BrightLine HC 447/60", "405-447-60m"),  # UV excited, observe in blue
                ("GFP-GCaMP", "BrightLine HC 525/50", "488-525-50m"),
                # ("CyOFP1-high filter", "Chroma ET 700/75", "488-700-75m"),
                #("mNeptune 2.5-far red", "Chroma ET 700/75", "639-700-75m")
                ]
    # We also have mScarlet, which is not normally in neuropal

    OptChannels = []
    OptChanRefData = []
    # The loop below takes the list of channels and converts it into a list of OpticalChannelPlus objects which hold the metadata
    # for the optical channels used in the experiment
    for fluor, des, wave in channels:
        excite = float(wave.split('-')[0])
        emiss_mid = float(wave.split('-')[1])
        emiss_range = float(wave.split('-')[2][:-1])
        OptChan = OpticalChannelPlus(
            name=fluor,
            description=des,
            excitation_lambda=excite,
            excitation_range=[excite - 1.5, excite + 1.5],
            emission_range=[emiss_mid - emiss_range / 2, emiss_mid + emiss_range / 2],
            emission_lambda=emiss_mid
        )

        OptChannels.append(OptChan)
        OptChanRefData.append(wave)

    # This object just contains references to the order of channels because OptChannels does not preserve ordering by itself
    OpticalChannelRefs = OpticalChannelReferences(
        name='OpticalChannelRefs',
        channels=OptChanRefData
    )

    ImagingVol = ImagingVolume(
        name='NeuroPALImVol',
        # Add connections to the OptChannels and OpticalChannelRefs objects
        optical_channel_plus=OptChannels,
        order_optical_channels=OpticalChannelRefs,
        # Free form description of what is being imaged in this volume
        description='NeuroPAL image of C. elegans brain',
        # Reference the device created earlier that was used to acquire this data
        device=device,
        # Specifies where in the C. elegans body the image is being taken of
        location="Head and Tail",
        # Specifies the voxel spacing in x, y, z respectively. The values specified should be how many micrometers of physical
        # distance are covered by a single pixel in each dimension
        # TODO: grid spacing
        grid_spacing=[0.4, 0.4, 0.2],
        grid_spacing_unit='micrometers',
        # Origin coords, origin coords unit, and reference frames are carry over fields from other model organisms where you
        # are likely only looking at a small portion of the brain. These fields are unfortunately required but feel free to put
        # whatever feels right here
        origin_coords=[0, 0, 0],
        origin_coords_unit="micrometers",
        reference_frame="Worm head"
    )

    nwbfile.add_imaging_plane(ImagingVol)  # add this ImagingVol to the nwbfile

    # Then, the data
    data = neuropal_stacks
    RGBW_channels = [0, 1, 2, 3]

    Image = MultiChannelVolume(
        name='NeuroPALImageRaw',
        # This is the same OpticalChannelRefs used in the associated Imaging Volume
        order_optical_channels=OpticalChannelRefs,
        description='free form description of image',
        # Specifies which channels in the image are associated with the RGBW channels - should be a list of channel indices as shown above
        RGBW_channels=RGBW_channels,
        # This is the raw data numpy array that we loaded above
        data=H5DataIO(data=data, compression=True),
        # This is a reference to the Imaging Volume object we defined previously
        imaging_volume=ImagingVol
    )

    nwbfile.add_acquisition(Image)

    return nwbfile


def convert_segmentation_to_nwb(nwbfile, df):
    """
    Uses an unpacked matlab file to add segmentation and IDs to create an ImageSegmentation object.

    Will be added to the NWB file as a processing module.

    Parameters
    ----------
    nwbfile
    df

    Returns
    -------

    """
    # Unpack the imaging volume from the main object
    ImagingVol = nwbfile.imaging_planes['NeuroPALImVol']

    vs = PlaneSegmentation(
        name='NeuroPALNeurons',
        description='Neuron centers for multichannel volumetric image. Weight set at 1 for all voxels. Labels refers to cell ID of segmented neurons',
        #Reference the same ImagingVolume that your image was taken with
        imaging_plane=ImagingVol,
    )

    # Use 'blobs' to follow the tutorial
    blobs = df.copy()
    IDs = blobs['neuron ID']
    labels = IDs.replace(np.nan, '', regex=True)
    labels = list(np.asarray(labels))

    valid_ids = []
    for i, row in blobs.iterrows():
        voxel_mask = []
        x = row['X']
        y = row['Y']
        z = row['Z']
        weight = 1

        if np.isnan(x) or np.isnan(y) or np.isnan(z):
            # These are just extra rows in the excel file that don't have any data
            continue

        voxel_mask.append([np.uint(x), np.uint(y), np.uint(z), weight])
        vs.add_roi(voxel_mask=voxel_mask)
        valid_ids.append(i)

    # Add ID's of valid neurons
    labels = [labels[i] for i in valid_ids]
    vs.add_column(
        name='ID_labels',
        description='ROI ID labels',
        data=labels,
        index=True,
    )

    NeuroPALImSeg = ImageSegmentation(
        name='NeuroPALSegmentation',
    )
    NeuroPALImSeg.add_plane_segmentation(vs)

    return NeuroPALImSeg


def plot_image_and_blobs(nwbfile):
    # Unpack
    with NWBHDF5IO(nwbfile, mode='r', load_namespaces=True) as io:
        read_nwbfile = io.read()
        try:
            seg = read_nwbfile.processing['CalciumActivity']['CalciumSeriesSegmentation']['Seg_tpoint_0'].voxel_mask[:]
        except TypeError:
            seg = read_nwbfile.processing['CalciumActivity']['SegmentationVol0']['Seg_tpoint_0'].voxel_mask[:]
        # print(seg)
        image = read_nwbfile.acquisition['CalciumImageSeries'].data[0, ...]

    # Build variables for plotting
    blobs = pd.DataFrame.from_records(seg, columns=['X', 'Y', 'Z', 'weight'])
    blobs = blobs.drop(['weight'], axis=1)
    blobs = blobs.replace('nan', np.nan, regex=True)
    # print(blobs)

    # blobs['x'] = np.round(blobs['x'] / 0.4)
    # blobs['Y'] = np.round(blobs['y'] / 0.4)
    # print(proc_image.shape)

    RGB = image[:, :, :, :-1]

    Zmax = np.max(RGB, axis=2)
    Ymax = np.max(RGB, axis=1)

    plt.figure(figsize=(10, 10))

    plt.imshow(np.transpose(Zmax, [1, 0, 2]))
    plt.scatter(blobs['x'], blobs['y'], s=5, alpha=0.5, color='white')
    plt.xlim((0, Zmax.shape[0]))
    plt.ylim((0, Zmax.shape[1]))
    plt.gca().set_aspect('equal')

    plt.show()

    plt.figure()

    plt.imshow(np.transpose(Ymax, [1, 0, 2]))
    plt.scatter(blobs['x'], blobs['z'], s=5, alpha=0.5, color='white')
    plt.xlim((0, Ymax.shape[0]))
    plt.ylim((0, Ymax.shape[1]))
    plt.gca().set_aspect('equal')

    plt.show()


def plot_image_and_segmentation(nwbfile):
    # Unpack
    with NWBHDF5IO(nwbfile, mode='r', load_namespaces=True) as io:
        read_nwbfile = io.read()
        # Only works if the full segmentation is saved
        seg = read_nwbfile.processing['CalciumActivity']['CalciumSeriesSegmentation'].data[0, ...]
        # print(seg)
        image = read_nwbfile.acquisition['CalciumImageSeries'].data[0, ...]

    # Build variables for plotting
    RGB = image[:, :, :, :-1]

    Zmax = np.max(RGB, axis=2)
    seg_zmax = np.max(seg, axis=2)

    Ymax = np.max(RGB, axis=1)
    seg_ymax = np.max(seg, axis=1)

    plt.figure(figsize=(10, 10))

    plt.imshow(np.transpose(Zmax, [1, 0, 2]))
    plt.imshow(np.transpose(seg_zmax, [1, 0]), alpha=0.5, cmap='tab20')
    # plt.scatter(blobs['x'], blobs['y'], s=5, alpha=0.5, color='white')
    plt.xlim((0, Zmax.shape[0]))
    plt.ylim((0, Zmax.shape[1]))
    plt.gca().set_aspect('equal')

    plt.show()

    plt.figure()

    plt.imshow(np.transpose(Ymax, [1, 0, 2]))
    plt.imshow(np.transpose(seg_ymax, [1, 0]), alpha=0.5, cmap='tab20')
    plt.xlim((0, Ymax.shape[0]))
    plt.ylim((0, Ymax.shape[1]))
    plt.gca().set_aspect('equal')

    plt.show()


class CustomDataChunkIterator(GenericDataChunkIterator):
    """
    Needed because the non-abstract default DataChunkIterator doesn't allow chunk_shape specification
    See: https://hdmf.readthedocs.io/en/stable/hdmf.data_utils.html#hdmf.data_utils.DataChunkIterator

    Code copied from tutorial: https://hdmf.readthedocs.io/en/stable/tutorials/plot_generic_data_chunk_tutorial.html

    I think I don't need to define a __next__ method because numpy + chunk_size takes care of it
    """
    def __init__(self, array: np.ndarray, **kwargs):
        self.array = array
        super().__init__(**kwargs)

    def _get_data(self, selection):
        return np.array(self.array[selection])

    def _get_maxshape(self):
        return self.array.shape

    def _get_dtype(self):
        return self.array.dtype


def df_to_nwb_tracking(df, timestamps=None, reference_frame="unknown", unit="pixels", centroids_are_tracked=True,
                       rate=None, description=None):
    """
    Converts a MultiIndex DataFrame to NWB SpatialSeries + object-ID table.

    df: pandas DataFrame indexed by, e.g., time and object_id, with cols x,y,z (optional: also raw_segmentation_id)
    timestamps: (legacy) array of timestamps aligned to df.index (first level should be time); written as-is
    rate: volumes per second. If given (and timestamps is not), df must be indexed by volume and the centroids are
        written with rate and starting_time = first volume / rate, i.e. volume i is at i / rate seconds. Missing
        volumes between the first and last are filled with NaN, so every row is one volume.
        Without rate or timestamps, volume indices are written as timestamps (labelled seconds; old behaviour).

    """
    if not isinstance(df.columns, pd.MultiIndex):
        raise ValueError("Expected df.columns to be a MultiIndex of (neuron_id, coord)")

    neuron_ids = df.columns.get_level_values(0).unique()
    coord_names = ['x', 'y', 'z']  # or whatever coordinates you have
    if not all(c in df.columns.get_level_values(1) for c in coord_names):
        coord_names = None
    series_timing = None
    if timestamps is None and rate is not None:
        volumes = np.asarray(df.index, dtype=float)
        if len(volumes) == 0 or not np.all(np.isfinite(volumes)) or not np.all(volumes == np.round(volumes)):
            raise ValueError(f"Writing centroids with a rate needs a volume-index (integer) df.index, "
                             f"found {df.index[:5]}")
        first, last = int(volumes.min()), int(volumes.max())
        if len(volumes) != last - first + 1 or not df.index.is_monotonic_increasing:
            logging.warning(f"Centroid dataframe index is not contiguous / sorted (volumes {first}..{last}, "
                            f"{len(volumes)} rows); filling the missing volumes with NaN")
            df = df.reindex(pd.Index(np.arange(first, last + 1), dtype=df.index.dtype))
        timestamps = np.arange(first, last + 1)
        series_timing = dict(rate=float(rate), starting_time=first / float(rate))
    elif timestamps is None:
        timestamps = np.arange(len(df.index))
    if series_timing is None:
        series_timing = dict(timestamps=timestamps)

    if centroids_are_tracked:
        # Build DynamicTable of neurons with correct raw segmentation IDs for all time points
        dt = DynamicTable(
            name="NeuronSegmentationID", id=timestamps,
            description="Raw segmentation ID (label in CalciumSeriesSegmentationUntracked) of each neuron per volume")
        for nid in tqdm(neuron_ids, desc="Adding neuron IDs to DynamicTable"):
            seg_ids = df.loc[:, (nid, 'raw_segmentation_id')].values
            dt.add_column(name=str(nid), description=f"Raw Seg ID for {nid}", data=seg_ids)
        position_name = "NeuronCentroids"
    else:
        dt = None
        position_name = "NeuronCentroidsUntracked"

    if coord_names is not None:
        position = Position(name=position_name)
        for neuron in tqdm(neuron_ids, desc="Adding centroids to Position"):
            neuron_df = df[neuron]
            data = neuron_df[coord_names].to_numpy()

            ss = SpatialSeries(
                name=neuron,
                data=data,
                unit=unit,
                reference_frame=reference_frame,
                description=description if description is not None else "no description",
                **series_timing
            )
            position.add_spatial_series(ss)
    else:
        position = None

    return position, dt


def _spatial_series_volume_index(series, n):
    """
    Row index of a centroid SpatialSeries, in volumes.

    Both forms of the NWB time axis are read:
    - explicit timestamps (older files and other exporters, which store volume indices there) are returned unchanged;
    - rate and starting_time (newer files: volume i at i / rate seconds) are mapped back to volume indices.
    """
    stored = getattr(series, 'timestamps', None)
    if stored is not None:
        stored = np.asarray(stored[:])
        if len(stored) != n:
            raise ValueError(f"Centroid series {series.name!r} has {len(stored)} timestamps for {n} rows")
        return stored
    rate = getattr(series, 'rate', None)
    if rate is None or not np.isfinite(rate) or rate <= 0:
        raise ValueError(f"Centroid series {series.name!r} has neither timestamps nor a positive rate ({rate})")
    first = int(round((getattr(series, 'starting_time', None) or 0.0) * rate))
    return np.arange(first, first + n)


def load_per_neuron_position(nwbfile_module):
    data_dict = {}
    timestamps = None

    for series in nwbfile_module.spatial_series.values():
        data = series.data[:]
        neuron = series.name
        coords = ['x', 'y', 'z'][:data.shape[1]]
        for i, coord in enumerate(coords):
            data_dict[(neuron, coord)] = data[:, i]
        if timestamps is None:
            timestamps = _spatial_series_volume_index(series, data.shape[0])

    df = pd.DataFrame(data_dict, index=timestamps)

    # Currently the Leifer data is stored just as xyz positions in a very tall dataframe, and it should be converted to a multiindex
    if df.shape[1] == 3 and len(nwbfile_module.spatial_series) == 1 and series.control is not None:
        logging.warning("Detected single-series (tall) format for centroids, converting to multiindex format")
        # Reshape from (objects per time)*(time) x 3 and seg IDs to (time) x (objects per time) x 4

        # Drop the improperly formed multiindex column level
        df.columns = df.columns.droplevel(0)

        # The segmentation id (track id) is stored in the "control" field of the series (there is only one series in this case)
        assert len(nwbfile_module.spatial_series) == 1, "Expected only one spatial series"
        series = list(nwbfile_module.spatial_series.values())[0]
        raw_neuron_ind_in_list = series.control[:]
        # Pivot the values, multiindex columns = (object_id, variable)
        df['raw_neuron_ind_in_list'] = raw_neuron_ind_in_list
        df['raw_segmentation_id'] = df['raw_neuron_ind_in_list'] + 1
        df['neuron_name'] = df['raw_segmentation_id'].apply(lambda x: int2name_neuron(x))
        df = df.reset_index(names='time').pivot(index="time", columns="neuron_name", values=["x", "y", "z", "raw_segmentation_id", "raw_neuron_ind_in_list"])

        # Reorder to (neuron_name, z/x/y)
        df = df.swaplevel(0, 1, axis=1).sort_index(axis=1, level=0)
        df, _ = fill_missing_indices_with_nan(df, expected_max_t=int(df.index.max()))
    else:
        df.columns = pd.MultiIndex.from_tuples(df.columns)

    return df


def compute_centroids_parallel(seg_dask, intensity_dask=None):
    """
    Compute centroids for each label in each timepoint using dask.delayed
    
    Args:
        seg_dask: dask array (T, X, Y, Z), integer labels
        intensity_dask (optional): dask array (T, X, Y, Z), intensity values
    Returns:
        centroids: dict {time: {raw_segmentation_index: (x, y, z)}}
    """
    def process_timepoint(seg, intensity, t):
        props = regionprops(seg.astype(int), intensity_image=intensity)
        centroids_t = {}
        for prop in props:
            if intensity is not None:
                centroid = tuple(float(c) for c in prop.weighted_centroid)
            else:
                centroid = tuple(float(c) for c in prop.centroid)
            label = int(prop.label)
            centroids_t[label] = centroid
        return t, centroids_t

    tasks = []
    n_timepoints = seg_dask.shape[0]
    for t in range(n_timepoints):
        seg = seg_dask[t]
        if intensity_dask is not None:
            intensity = intensity_dask[t]
        else:
            intensity = None
        tasks.append(delayed(process_timepoint)(seg, intensity, t))

    results = compute(*tasks, scheduler='threads')  # or 'processes'
    # Assemble into dict
    centroids = {t: centroids_t for t, centroids_t in results}
    return centroids


def add_centroid_data_to_df_tracking(seg_dask, df_tracking, df_tracking_offset=0):
    """df_tracking should have a column that matches the raw segmentation id in each time point to the true or tracked ids"""

    # This doesn't have centroid information, so add it in
    centroids_dict = compute_centroids_parallel(seg_dask)
    # Based on the segmentation ids in tracking_df, create the xyz columns that should be added
    all_neurons = list(df_tracking.columns.get_level_values(0).unique())
    # A dict with 3 entries per neuron: (neuron, x), (neuron, y), (neuron, z) -> (respective array)
    coord_names = ['x', 'y', 'z']
    all_keys = itertools.product(all_neurons, coord_names)
    def _init_nan_numpy():
        _array = np.empty(np.max(df_tracking.index.values) + 1)  # Should not be the shape of df_tracking, which might have empty rows
        _array[:] = np.nan
        return _array
    mapped_centroids_dict = {k: _init_nan_numpy() for k in all_keys}
    
    # Note that df_tracking is 1-indexed, so the index will have to be fixed later
    for t, these_centroids in tqdm(centroids_dict.items(), desc="Mapping centroids to segmentation"):
        if t + df_tracking_offset not in df_tracking.index:
            logging.warning(f"Time {t + df_tracking_offset} not found in df_tracking index, skipping")
            continue
        # For each neuron, get the raw_segmentation_id at this time point and map it to the centroid coordinates
        for neuron in all_neurons:
            try:
                raw_seg = df_tracking.loc[t+df_tracking_offset, (neuron, 'raw_segmentation_id')]
            except KeyError:
                logging.warning(f"Tracking DataFrame does not contain entry for neuron {neuron} at time {t+df_tracking_offset}")
                continue
            if np.isnan(raw_seg):
                continue

            try:
                this_centroid = these_centroids[int(raw_seg)]
            except KeyError:
                logging.error(f"Ground truth was annotated as {int(raw_seg)} at t={t}, but it doesn't exist in the image... this probably means the ground truth has an off-by-one error")
            for _name, _c in zip(coord_names, this_centroid):
                mapped_centroids_dict[(neuron, _name)][t] = _c
    # Convert to dataframe, then combine with original tracking dataframe
    df_centroids = pd.DataFrame(mapped_centroids_dict)
    # assert df_centroids.index.equals(df_tracking.index), f"Centroid DataFrame index {df_centroids.index} does not match tracking DataFrame index {df_tracking.index}"
    df_tracking = pd.concat([df_centroids, df_tracking], axis=1)

    return df_tracking


def calc_simple_segmentation_mapping_table(df_tracking):
    """Create nwb table with the ids, assuming the column names correspond to the raw segmentation ids"""
    timestamps = np.arange(len(df_tracking.index))
    neuron_ids = df_tracking.columns.get_level_values(0).unique()
    dt = DynamicTable(name="NeuronSegmentationID", description="Segmentation IDs per neuron", id=timestamps)
    for nid in tqdm(neuron_ids, desc="Adding neuron IDs to DynamicTable"):
        # Create a vector with the id (i.e. column name) for each time point with a valid centroid, otherwise NaN
        seg_ids = np.zeros(len(timestamps), dtype=float)
        seg_ids[:] = name2int_neuron_and_tracklet(nid)  # Convert the neuron name to an integer ID
        # Remove any invalid time points, assuming all xyz coordinates are either present or nan
        valid_times = timestamps[df_tracking.loc[:, (nid, 'x')].notna()]
        seg_ids[~np.isin(timestamps, valid_times)] = np.nan
        # Add the column to the DynamicTable
        dt.add_column(name=str(nid), description=f"Raw Seg ID for {nid}", data=seg_ids)
    return dt


def add_segmentation_ids_given_video_segmentation(nwb_file, DEBUG=False):
    """
    In the case where the final neuron centroids are saved in the nwb file, but the table mapping those ids to neuron names is not,
    this function will add the centroid ids to the tracking dataframe.

    This assumes that any segmentation will be generated from the centroids themselves, and retain the same ids as the centroids.
    """
    # Load the NWB file
    with NWBHDF5IO(nwb_file, mode='r+') as nwb_io:
        nwb_obj = nwb_io.read()

        activity = nwb_obj.processing['CalciumActivity']
        # Check if the segmentation ids are already present
        if 'NeuronSegmentationID' in activity.data_interfaces:
            logging.info(f"Segmentation IDs already present in {nwb_file}, skipping addition.")
            return nwb_obj

        # Get the final centroid ids
        df_tracking = load_per_neuron_position(activity['NeuronCentroids'])
        if DEBUG:
            print(f"Loaded tracking DataFrame with shape {df_tracking.shape}: {df_tracking.head()}")

        dt = calc_simple_segmentation_mapping_table(df_tracking)
        nwb_obj.processing['CalciumActivity'].add(dt)

        # Save the NWB file
        nwb_io.write(nwb_obj)
        
    logging.info(f"Added segmentation IDs to NWB file {nwb_file}.")
    return nwb_obj


def dask_stack_volumes(volume_iter):
    """Stack a generator of volumes into a dask array along time."""
    return da.stack(volume_iter, axis=0)


def segment_from_centroids_using_watershed(centroids, video, compactness=0.5, dtype=np.uint16, noise_threshold=3, DEBUG=False):

    if len(video.shape) == 5:
        video = video[..., 0]  # Just take the red channel
    T, X, Y, Z = video.shape

    from dask.distributed import get_client  # needs a running dask client (the converters create one)
    client = get_client()
    video_future = client.scatter(video, broadcast=True)
    
    # Stack results
    segmented_video = dask_stack_volumes([da.from_delayed(_iter_segment_video(video_future, centroids[t], t, noise_threshold, dtype, compactness), shape=(X, Y, Z), dtype=dtype) for t in range(T)])

    return segmented_video

@delayed
def _iter_segment_video(video, frame_centroids, t, noise_threshold, dtype, compactness):
    """Segment a single timepoint using watershed"""
    # A copy: the dim-centroid fix below raises voxels of this frame, and `video` is the array that is also written
    # as the image data (in eager mode the raised voxels ended up in the exported video)
    video_frame = np.array(video[t], copy=True)
    X, Y, Z = video_frame.shape
    
    # Create markers as a full-size volume from centroids
    markers = np.zeros_like(video_frame, dtype=np.int32)
    
    for i, (x, y, z) in enumerate(frame_centroids):
        # Convert to integer coordinates and ensure they're within bounds
        if np.isnan(x):
            continue
        x_int, y_int, z_int = int(round(x)), int(round(y)), int(round(z))
        
        if (0 <= z_int < Z and 0 <= y_int < Y and 0 <= x_int < X):
            # Labels start from 1, and assume the centroids are in the correct order
            markers[x_int, y_int, z_int] = i + 1
            # Also make sure that this exact point is not 0 in the video
            if video_frame[x_int, y_int, z_int] <= noise_threshold:
                video_frame[x_int, y_int, z_int] = noise_threshold + 1
                logging.warning(f"Very dim centroid ({i+1}) found for time {t}; setting coordinates to threshold level ({noise_threshold+1}) ")
    
    # If no valid markers, return empty segmentation
    if markers.max() == 0:
        return np.zeros_like(video_frame, dtype=dtype)
    
    try:
        # Apply distance transform to the volume
        distance = ndi.distance_transform_edt(video_frame)
    
        # Apply watershed segmentation
        segmentation = watershed(
            -distance,
            markers, 
            compactness=compactness,
            mask=video_frame > noise_threshold,
            watershed_line=False
        )
    except Exception as e:
        logging.warning(f"Watershed failed for frame {t} with {len(markers)} markers: {e}")
        return np.zeros_like(video_frame, dtype=dtype)

    # # Remap segmentation so each region gets the marker label that seeded it (watershed skips missing indices)  
    # unique_labels = np.unique(segmentation)
    # remapped = np.zeros_like(segmentation, dtype=dtype)
    # for label in unique_labels:
    #     if label == 0:
    #         continue  # background
    #     # Find which marker generated this region
    #     mask = (segmentation == label)
    #     marker_labels = markers[mask]
    #     marker_labels = marker_labels[marker_labels > 0]
    #     if len(marker_labels) > 0:
    #     # Assign the most common marker label to the region
    #         new_label = np.bincount(marker_labels).argmax()
    #     remapped[mask] = new_label
    # segmentation = remapped
    # yield da.from_array(segmentation.astype(dtype))
    return segmentation.astype(dtype)
            
        # except Exception as e:
        #     logging.warning(f"Watershed failed for frame {frame_idx}: {e}")
        #     return markers.astype(dtype)

