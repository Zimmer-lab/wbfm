import os
import re
import nrrd
import numpy as np
from pynwb import NWBFile, NWBHDF5IO
from ndx_multichannel_volume import MultiChannelVolumeSeries
from datetime import datetime
from dateutil import tz
from hdmf.backends.hdf5.h5_utils import H5DataIO
import glob
import argparse
from wbfm.utils.nwb.utils_nwb_export import CustomDataChunkIterator, build_optical_channel_objects, add_centroid_data_to_df_tracking, df_to_nwb_tracking, \
    unrecorded_optics_channel_metadata, parse_session_start_time
import dask.array as da
from tqdm import tqdm
import json
import pandas as pd
from wbfm.utils.nwb.nwb_names import UNTRACKED_SEGMENTATION_NAME, SEGMENTATION_UNIT


# Volume rate of the Flavell recordings (Atanas et al. 2023, Cell)
FLAVELL_VOLUMES_PER_SECOND = 1.7
# The Flavell lab is at MIT (Cambridge, MA); used to place the recording date (no time of day is recorded)
FLAVELL_TIME_ZONE = 'America/New_York'


def iter_volumes(base_dir, n_start, n_timepoints, channel=None, segmentation=False):
    """
    Yield 3D volumes for a given channel. If a file is missing, yield zeros with the shape and dtype of the source
    files (see missing_flavell_frames to list those volumes).
    """
    zero_shape, zero_dtype = None, None
    for t in tqdm(range(n_start, n_timepoints), leave=False, desc=f"Iterating through volumes from video: channel={channel}, segmentation={segmentation}"):
        pattern = get_flavell_timepoint_pattern(base_dir, t, channel, segmentation)
        matches = glob.glob(pattern)
        if matches:
            path = matches[0]
            if os.path.exists(path):
                data, _ = nrrd.read(path)
                if zero_shape is None:
                    zero_shape, zero_dtype = data.shape, data.dtype
                yield data
                continue
        # If file is missing, yield zeros
        if zero_shape is not None:
            yield np.zeros(zero_shape, dtype=zero_dtype)
        else:
            # Try to infer shape from the first available file in the directory
            fallback_pattern = get_flavell_channel_pattern(base_dir, channel, segmentation)
            fallback_matches = glob.glob(fallback_pattern)
            if fallback_matches:
                fallback_data, _ = nrrd.read(fallback_matches[0])
                zero_shape, zero_dtype = fallback_data.shape, fallback_data.dtype
                yield np.zeros(zero_shape, dtype=zero_dtype)
            else:
                raise RuntimeError(f"Cannot determine shape for channel {channel} at time {t}. No files found.")


def missing_flavell_frames(base_dir, n_start, n_timepoints, channel=None, segmentation=False):
    """Volumes (as indices into the written series, i.e. t - n_start) that have no source file."""
    return [t - n_start for t in range(n_start, n_timepoints)
            if not glob.glob(get_flavell_timepoint_pattern(base_dir, t, channel, segmentation))]


def read_flavell_grid_spacing(base_dir):
    """
    Voxel size in um, in data axis order (x, y, z), from the NRRD 'space directions' headers.

    Checks the first file of each channel and of the segmentation: each must be axis-aligned (diagonal) and all must
    agree, otherwise raises ValueError (FileNotFoundError if there are no NRRD files).
    """
    spacings = {}
    for name, (channel, segmentation) in {'ch1': (1, False), 'ch2': (2, False), 'segmentation': (None, True)}.items():
        matches = sorted(glob.glob(get_flavell_channel_pattern(base_dir, channel, segmentation)))
        if not matches:
            continue
        header = nrrd.read_header(matches[0])
        directions = np.asarray(header.get('space directions'), dtype=float)
        if directions.shape != (3, 3):
            raise ValueError(f"Expected 3x3 'space directions' in {matches[0]}, found {directions}")
        if not np.allclose(directions, np.diag(np.diag(directions))):
            raise ValueError(f"Expected axis-aligned voxels in {matches[0]}, found 'space directions' {directions}")
        spacing = np.abs(np.diag(directions))
        if not np.all(spacing > 0):
            raise ValueError(f"Expected positive voxel sizes in {matches[0]}, found {spacing}")
        spacings[name] = spacing
    if not spacings:
        raise FileNotFoundError(f"No NRRD files found in {base_dir} to read the voxel size from")
    first = next(iter(spacings.values()))
    if not all(np.allclose(v, first) for v in spacings.values()):
        raise ValueError(f"NRRD voxel sizes differ: {spacings}")
    return tuple(float(v) for v in first)


def get_flavell_channel_pattern(base_dir, channel=0, segmentation=False):
    """Get the glob pattern for a specific channel in NRRD_cropped."""
    if not segmentation:
        return f'{base_dir}/NRRD_cropped/*_ch{channel}.nrrd'
    else:
        return f'{base_dir}/img_roi_watershed/*.nrrd'


def get_flavell_timepoint_pattern(base_dir, t, channel=0, segmentation=False):
    """Get the glob pattern for a specific timepoint and channel in NRRD_cropped."""
    if not segmentation:
        t_str = f"{t:04d}"
        return f'{base_dir}/NRRD_cropped/*_t{t_str}_ch{channel}.nrrd'
    else:
        return f'{base_dir}/img_roi_watershed/{t}.nrrd'


def get_flavell_tracking_file(base_dir):
    """Get the glob pattern for tracking data in NRRD_cropped."""
    tracking_pattern = f'{base_dir}/*inv_map.json'
    tracking_files = glob.glob(tracking_pattern)
    if not tracking_files:
        raise FileNotFoundError(f"No tracking files found in {base_dir} with pattern {tracking_pattern}")
    if len(tracking_files) > 1:
        raise RuntimeError(f"Multiple tracking files found in {base_dir}: {tracking_files}. Please ensure only one exists.")    
    return tracking_files[0]


def convert_flavell_tracking_to_df(base_dir, tracking_fraction_threshold=0.5, DEBUG=False):
    """Convert Flavell tracking data to DataFrame format."""
    tracking_file = get_flavell_tracking_file(base_dir)
    with open(tracking_file, 'r') as f:
        tracking_data = json.load(f)
        # Build DataFrame: rows=time, columns=UIDs (i.e. neuron names), values=segmentation id (of the raw segmentation)
        df = pd.DataFrame.from_dict(tracking_data, orient='index').T
        if DEBUG:
            print(f"Tracking data loaded from {tracking_file} with shape {df.shape}")
            print(df.head())
        # Flatten any list values in the DataFrame; Some UIDs may have multiple segmentation IDs... technically should be the union of the two
        def _process_elements(x):
            if isinstance(x, list):
                return x[0] if len(x) == 1 else np.nan
            elif isinstance(x, (int, float)):
                # assert np.isnan(x) # This is the only case where we expect a single value
                return x
            else:
                raise TypeError(f"Unexpected type {type(x)} in tracking data: {x}; expected list")
        df = df.applymap(_process_elements)
        if DEBUG:
            print(f"After processing of list data, has shape {df.shape} with df.count()={df.count()}")
            print(df.head())
        # Remove objects with too few tracking points
        df = df.loc[:, df.notna().sum() >= tracking_fraction_threshold * len(df)]
        if DEBUG:
            print(f"After removing low tracking objects, has shape {df.shape} with df.count()={df.count()}")
            print(df.head())

        # Convert datatypes
        if DEBUG:
            print(f"Converting index from")
        df.index.name = 'time'
        # Translate from 1-based to 0-based indexing
        df.index = [int(i) - 1 for i in df.index]
        df.sort_index(inplace=True)
        # Needed for NWB compatibility
        df.columns = df.columns.astype(str)

        # Add MultiIndex column
        df.columns = pd.MultiIndex.from_product([df.columns, ['raw_segmentation_id']])
        if DEBUG:
            print(f"Final DataFrame has shape {df.shape} with df.count()={df.count()}")
            print(df.head())
    return df, tracking_file


def find_min_max_timepoint(base_dir, channel=None, segmentation=False):
    """Find the minimum and maximum timepoint index for a given channel in NRRD_cropped."""
    pattern = get_flavell_channel_pattern(base_dir, channel, segmentation)
    matches = glob.glob(pattern)
    min_t = None
    max_t = -1
    for path in matches:
        # Extract tXXXX from filename if it is a volume, otherwise use the filename directly
        basename = os.path.basename(path)
        if segmentation:
            # Just the basename without the extension
            parts = basename.split('.')
            if len(parts) > 1 and parts[0].isdigit():
                t = int(parts[0])
            else:
                continue
        else:
            parts = basename.split('_')
            for part in parts:
                if part.startswith('t') and part[1:5].isdigit():
                    t = int(part[1:5])
                    break
            else:
                continue
        if min_t is None or t < min_t:
            min_t = t
        if t > max_t:
            max_t = t
    return min_t, max_t


def count_valid_volumes(base_dir, channel):
    """Count valid volumes for a channel."""
    pattern = f'{base_dir}/NRRD_cropped/*_ch{channel}.nrrd'
    matches = glob.glob(pattern)
    return len(matches)


def count_valid_segmentations(base_dir, n_timepoints):
    count = 0
    for t in range(n_timepoints):
        path = f'{base_dir}/img_roi_watershed/{t}.nrrd'
        if os.path.exists(path):
            count += 1
    return count


def dask_stack_volumes(volume_iter, frame_shape):
    """Stack a generator of volumes into a dask array."""
    # Each block is a single volume (3D), stacked along axis=0 (time)
    return da.stack(volume_iter, axis=0)


def create_nwb_file_only_images(session_description, identifier, session_start_time, device_name):
    nwbfile = NWBFile(
        session_description=session_description,
        identifier=identifier,
        session_start_time=session_start_time,
        lab='Flavell lab',
        institution='MIT'
    )
    device = nwbfile.create_device(
        name=device_name,
        description="Microscope of the Flavell lab (MIT) used for these recordings, see Atanas et al. 2023 (Cell); "
                    "model and optics are not recorded in the source data")
    return nwbfile, device


def flavell_recording_name(base_dir):
    """
    Name of the recording, e.g. '2022-03-31-01', from the tracking file '<name>_inv_map.json'.

    The NRRD volumes are named '<name>_tXXXX_chN.nrrd'; if they carry a different name, raises.
    """
    tracking_file = os.path.basename(get_flavell_tracking_file(base_dir))
    name = tracking_file[:-len('_inv_map.json')] if tracking_file.endswith('_inv_map.json') else ''
    if not name:
        raise ValueError(f"Cannot read the recording name from the tracking file {tracking_file}; "
                         f"expected '<name>_inv_map.json'")
    nrrd_names = {re.sub(r'_t\d{4}_ch\d+\.nrrd$', '', os.path.basename(f))
                  for f in glob.glob(f'{base_dir}/NRRD_cropped/*_ch[12].nrrd')}
    if nrrd_names and nrrd_names != {name}:
        raise ValueError(f"Recording name {name!r} (from {tracking_file}) differs from the NRRD file names {nrrd_names}")
    return name


def flavell_session_start_time(recording_name):
    """
    Date of a Flavell recording named 'YYYY-MM-DD-NN' (NN: recording number of that day), or None.

    The time of day is not recorded, so this is midnight in the lab's local time zone (Cambridge, MA).
    """
    match = re.fullmatch(r'(\d{4})-(\d{2})-(\d{2})-\d{2}', recording_name or '')
    if match is None:
        return None
    try:
        return datetime(*(int(g) for g in match.groups()), tzinfo=tz.gettz(FLAVELL_TIME_ZONE))
    except ValueError:
        return None


def flavell_channel_metadata():
    """Optical channel entries for the Flavell data; the source NRRD files do not record the optics."""
    return unrecorded_optics_channel_metadata("Red channel (NRRD ch2), reference",
                                              "Green channel (NRRD ch1), GCaMP signal")


def convert_flavell_to_nwb(
    base_dir,
    output_path,
    session_description=None,
    identifier=None,
    session_start_time=None,
    device_name='Microscope',
    imaging_rate=FLAVELL_VOLUMES_PER_SECOND,
    DEBUG=False
):
    """
    identifier: by default the recording name (see flavell_recording_name), e.g. '2022-03-31-01'.
    session_start_time: by default the date in the recording name 'YYYY-MM-DD-NN', at midnight lab time, because the
        time of day is not recorded (the session description says so). Required if the name has no date.
    """
    recording_name = flavell_recording_name(base_dir)
    if identifier is None:
        identifier = recording_name
    time_note = ""
    if session_start_time is None:
        session_start_time = flavell_session_start_time(recording_name)
        if session_start_time is None:
            raise ValueError(f"Recording name {recording_name!r} has no date 'YYYY-MM-DD-NN'; "
                             f"pass session_start_time (--session_start_time)")
        time_note = (f" session_start_time is the recording date from its name ({recording_name}); the time of day "
                     f"is unknown and set to 00:00 {FLAVELL_TIME_ZONE}.")
    if session_start_time.tzinfo is None:
        raise ValueError(f"session_start_time needs a time zone, got {session_start_time}")
    if session_description is None:
        session_description = f"Flavell lab recording {recording_name} (Atanas et al. 2023, Cell), converted to NWB."
    session_description += time_note
    nwbfile, device = create_nwb_file_only_images(session_description, identifier, session_start_time, device_name)

    # Count valid frames for each channel
    if DEBUG:
        start_frame, end_frame = 1, 20
        print(f"DEBUG mode: limiting to frames {start_frame} to {end_frame}")
    else:
        min_green, n_green = find_min_max_timepoint(base_dir, 1, False)
        min_red, n_red = find_min_max_timepoint(base_dir, 2, False)
        min_seg, n_seg = find_min_max_timepoint(base_dir, segmentation=True)
        # We know the last frame here actually exists, so add 1
        end_frame = max(n_green, n_red, n_seg) + 1
        start_frame = min(min_green, min_red, min_seg)
        if end_frame == 0:
            raise RuntimeError("No valid frames found for all channels.")

    # Use the first valid green volume to get shape
    green_gen = iter_volumes(base_dir, start_frame, end_frame, 1)
    try:
        first_green = next(green_gen)
    except StopIteration:
        raise RuntimeError("No green channel volumes found. Check your input data and n_frames value.")
    frame_shape = first_green.shape

    # Volumes without a source file are written as zeros; record which
    missing = {'red': missing_flavell_frames(base_dir, start_frame, end_frame, 2),
               'green': missing_flavell_frames(base_dir, start_frame, end_frame, 1),
               'segmentation': missing_flavell_frames(base_dir, start_frame, end_frame, segmentation=True)}
    for key, frames in missing.items():
        if frames:
            print(f"{len(frames)} {key} volumes have no source file and are written as zeros: {frames}")

    def _missing_note(keys):
        return " ".join(f"Volumes (0-based) with no {k} source file, written as zeros: {missing[k]}." for k in keys)

    # Build dask arrays for each channel
    green_dask = dask_stack_volumes(iter_volumes(base_dir, start_frame, end_frame, 1), frame_shape)
    red_dask = dask_stack_volumes(iter_volumes(base_dir, start_frame, end_frame, 2), frame_shape)
    seg_dask = dask_stack_volumes(iter_volumes(base_dir, start_frame, end_frame, segmentation=True), frame_shape)
    
    print(f"Found red video with shape {red_dask.shape} and green video with shape {green_dask.shape}")
    print(f"Found segmentation data with shape {seg_dask.shape}")
    
    # Make single multi-channel data series
    # Flavell data is already TXYZ, so stack to make a 5D TXYZC array
    red_green_dask = da.stack([red_dask, green_dask], axis=-1)

    # Ensure chunk_video matches the number of dimensions in red_green_dask
    chunk_video = (1,) + red_green_dask.shape[1:-1] + (1,)
    print(f"Creating NWB file with chunk size {chunk_video} and size {red_green_dask.shape} for green/red data")
    green_red_data = H5DataIO(
        data=CustomDataChunkIterator(array=red_green_dask, chunk_shape=chunk_video, display_progress=True),
        compression="gzip"
    )

    chunk_seg = (1,) + frame_shape  # chunk along time only
    print(f"Segmentations will be stored with chunk size {chunk_seg} and size {seg_dask.shape}")
    seg_data = H5DataIO(
        data=CustomDataChunkIterator(array=seg_dask, chunk_shape=chunk_seg, display_progress=True),
        compression="gzip"
    )

    # Build metadata objects
    grid_spacing = read_flavell_grid_spacing(base_dir)  # x, y, z in um (0.54 isotropic for the published data)
    CalcImagingVolume, _ = build_optical_channel_objects(device, grid_spacing, ['red', 'green'],
                                                         channel_metadata=flavell_channel_metadata())
    # Add directly to the file to prevent hdmf.build.errors.OrphanContainerBuildError
    nwbfile.add_imaging_plane(CalcImagingVolume)

    nwbfile.add_acquisition(MultiChannelVolumeSeries(
        name="CalciumImageSeries",
        description="Series of calcium imaging data",
        comments="Calcium imaging data from Flavell lab; channel 0 = red (NRRD ch2), 1 = green (NRRD ch1). "
                 + _missing_note(['red', 'green']),
        data=green_red_data,  # data here should be series of indexed masks
        # Elements below can be kept the same as the CalciumImageSeries defined above
        device=device,
        unit="Voxel gray counts",
        scan_line_rate=2995.,
        dimension=frame_shape,  # Gives a warning; what should this be?
        resolution=1.,
        # smallest meaningful difference (in specified unit) between values in data: i.e. level of precision
        rate=imaging_rate,  # sampling rate in hz
        imaging_volume=CalcImagingVolume,
    ))
    # Add segmentation under the processed module
    calcium_imaging_module = nwbfile.create_processing_module(
        name='CalciumActivity',
        description='Calcium time series metadata, segmentation, and fluorescence data'
    )
    calcium_imaging_module.add(MultiChannelVolumeSeries(
        name=UNTRACKED_SEGMENTATION_NAME,
        description="Series of indexed masks associated with calcium segmentation",
        comments="Segmentation masks for calcium imaging data from Flavell lab. " + _missing_note(['segmentation']),
        data=seg_data,  # data here should be series of indexed masks
        # Elements below can be kept the same as the CalciumImageSeries defined above
        device=device,
        unit=SEGMENTATION_UNIT,
        scan_line_rate=2995.,
        dimension=frame_shape,  # Gives a warning; what should this be?
        resolution=1.,
        # smallest meaningful difference (in specified unit) between values in data: i.e. level of precision
        rate=imaging_rate,  # sampling rate in hz
        imaging_volume=CalcImagingVolume,
    ))

    # Add tracking information
    df_tracking, tracking_file = convert_flavell_tracking_to_df(base_dir, DEBUG=DEBUG)
    if df_tracking.empty:
        raise RuntimeError(f"Tracking file did not produce a valid dataframe; check formatting of {tracking_file}")
    
    df_tracking = add_centroid_data_to_df_tracking(seg_dask, df_tracking)
    
    position, dt = df_to_nwb_tracking(df_tracking, rate=imaging_rate)
    if position is not None:
        calcium_imaging_module.add(position)
    else:
        raise ValueError("Position should be created")

    calcium_imaging_module.add(dt)

    with NWBHDF5IO(output_path, 'w') as io:
        io.write(nwbfile)
    print(f"Done. NWB file written to {output_path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Convert Flavell data to NWB format.")
    parser.add_argument('--base_dir', type=str, required=True, help='Base directory containing input data, including: NRRD_cropped and img_roi_watershed folders and' \
        '.json files with tracking data')
    parser.add_argument('--output_path', type=str, required=False, help='Output NWB file path')
    parser.add_argument('--session_description', type=str, default=None,
                        help='Session description; default names the recording and the paper')
    parser.add_argument('--identifier', type=str, default=None,
                        help='NWB file identifier; default is the recording name, e.g. 2022-03-31-01')
    parser.add_argument('--session_start_time', type=str, default=None,
                        help='ISO 8601 date and time with a time zone, e.g. 2022-03-31T14:05:00-04:00. Default: the '
                             'date in the recording name (YYYY-MM-DD-NN), time of day unknown; required if the '
                             'name has no date')
    parser.add_argument('--device_name', type=str, default='FlavellMicroscope', help='Device name')
    parser.add_argument('--imaging_rate', type=float, default=FLAVELL_VOLUMES_PER_SECOND,
                        help='Volume rate (Hz); default 1.7 (Atanas et al. 2023)')
    parser.add_argument('--debug', action='store_true', help='If set, only convert the first 10 time points')

    args = parser.parse_args()

    # If the output path is not an absolute path, make it absolute by joining with the base_dir
    if args.output_path is None:
        suffix = '_DEBUG' if args.debug else ''
        args.output_path = os.path.join(args.base_dir, f'flavell_data{suffix}.nwb')  
    if not os.path.isabs(args.output_path):
        args.output_path = os.path.join(args.base_dir, args.output_path)

    convert_flavell_to_nwb(
        base_dir=args.base_dir,
        output_path=args.output_path,
        session_description=args.session_description,
        identifier=args.identifier,
        session_start_time=None if args.session_start_time is None else parse_session_start_time(args.session_start_time),
        device_name=args.device_name,
        imaging_rate=args.imaging_rate,
        DEBUG=args.debug
    )
