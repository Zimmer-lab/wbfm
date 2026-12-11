import h5py
import numpy as np
from hdmf.backends.hdf5.h5_utils import H5DataIO
from pynwb import NWBFile, NWBHDF5IO
from pynwb.file import Subject
from pynwb.behavior import Position, SpatialSeries
from ndx_multichannel_volume import MultiChannelVolumeSeries
from wbfm.utils.nwb.utils_nwb_export import (build_optical_channel_objects, calc_simple_segmentation_mapping_table,
                                             load_per_neuron_position, CustomDataChunkIterator, dask_stack_volumes,
                                             segment_from_centroids_using_watershed,
                                             unrecorded_optics_channel_metadata, parse_session_start_time)
from pynwb import TimeSeries
import dask.array as da
from pathlib import Path
import argparse
from dask import delayed
import logging
from scipy import ndimage as ndi
from tqdm.auto import tqdm
import time
from datetime import datetime, timedelta, timezone
from wbfm.utils.nwb.nwb_names import SEGMENTATION_UNIT


# Volume rate of the Samuel-lab recordings (Susoy et al. 2021, Cell)
HARVARD_VOLUMES_PER_SECOND = 10.0
# Susoy et al. 2021 (Cell 184:5122), STAR Methods: "system pixel size of 0.45 um"; "10 brain volumes per second, each
# volume consisting of 20 optical sections approximately 1.75 um apart"
HARVARD_GRID_SPACING_XYZ_UM = (0.45, 0.45, 1.75)
# The source files do not record when each recording was acquired; the publication date of Susoy et al. 2021
# (published September 16, 2021) stands in for it, and the session description says so
SUSOY_2021_PUBLICATION_DATE = datetime(2021, 9, 16, tzinfo=timezone(timedelta(hours=-4)))  # Boston, EDT


def iter_frames(h5_file, n_timepoints, frame_shape):
    for i in range(n_timepoints):
        data = h5_file[str(i)]["frame"][...]
        yield da.from_array(data, chunks=frame_shape).transpose((1, 2, 3, 0))  # Lazy loading

@delayed
def load_frame(h5_path, i):
    with h5py.File(h5_path, "r") as h5_file:
        data = h5_file[str(i)]["frame"][...]
        return np.array(data).transpose((1, 2, 3, 0))  # Indirect lazy loading via dask.delayed


def convert_harvard_to_nwb(input_path, 
                           output_path=None,
                           session_description=None,
                           identifier=None,
                           device_name="Harvard",
                           imaging_rate=HARVARD_VOLUMES_PER_SECOND,
                           eager_segmentation_mode=False,
                           session_start_time=None,
                           DEBUG=False):
    """
    Convert a Samuel-lab (Harvard University) recording, as in Susoy et al. 2021 (Cell), to NWB.

    session_start_time: the acquisition date and time (datetime with a time zone). The source file does not record it;
        by default the publication date of Susoy et al. 2021 is used, and the session description says so.
    identifier: by default 'samuel_lab_<experiment name>', the experiment name being the input file name without its
        extension (e.g. 'samuel_lab_185-005'), so each file has its own.
    """
    start_time_note = ""
    if session_start_time is None:
        session_start_time = SUSOY_2021_PUBLICATION_DATE
        start_time_note = ("; session_start_time is the publication date of Susoy et al. 2021 (2021-09-16), not the "
                           "acquisition time, which the source file does not record")
    if session_start_time.tzinfo is None or session_start_time.utcoffset() is None:
        raise ValueError(f"session_start_time needs a time zone, got {session_start_time}")

    start_time = time.time()

    # === USER PARAMETERS ===
    experiment_name = Path(input_path).name.split(".")[0]
    if not experiment_name:
        raise ValueError(f"Cannot read an experiment name from {input_path}")
    if identifier is None:
        identifier = f"samuel_lab_{experiment_name}"
    if session_description is None:
        session_description = f"Samuel lab recording {experiment_name} (Susoy et al. 2021, Cell), converted to NWB"
    session_description += start_time_note
    if output_path is None:
        output_path = Path(input_path).with_suffix('.nwb')

    with h5py.File(input_path, "r") as f:

        # === Create NWBFile ===
        nwbfile = NWBFile(
            session_description=session_description,
            identifier=identifier,
            session_start_time=session_start_time,
            experimenter="unknown",
            lab="Samuel lab",
            institution="Harvard University",
            related_publications="Susoy et al. 2021, Cell",
        )

        # === Add Subject ===
        nwbfile.subject = Subject(
            subject_id="subject "+experiment_name,
            species="Caenorhabditis elegans",
            description="unknown",
        )

        # === Add Fluorescence Data ===
        ci_int = f["ci_int"][:]  # shape (97, 1331, 12)
        # Unclear if this is just a list of pixels, but it seems to be... so just take the mean
        ci_mean = ci_int.mean(axis=2)  # shape (97, 1331) → average over 12 pixels

        # Transpose to (time, neurons)
        ci_mean = ci_mean.T  # shape (1331, 97)

        flu_ts = TimeSeries(
            name="mean_fluorescence",
            data=ci_mean,
            unit="a.u.",
            rate=imaging_rate,
            description="Mean calcium intensity per neuron, averaged over ROI pixels"
        )
        nwbfile.add_acquisition(flu_ts)

        # === Add 3D Tracking Data ===
        calcium_imaging_module = nwbfile.create_processing_module(
            name='CalciumActivity',
            description='Calcium time series metadata, segmentation, and fluorescence data'
        )
        points = f["points"][:]  # shape (1331, 98, 3)
        if DEBUG:
            points = points[:10, ...]
        position_module = Position(name="NeuronCentroids")

        for neuron_idx in tqdm(range(points.shape[1]), desc="Formatting neuron positions..."):
            neuron_trace = points[:, neuron_idx, :]  # (1331, 3)

            position_module.add_spatial_series(SpatialSeries(
                name=f"neuron_{(neuron_idx+1):03d}",
                data=neuron_trace,
                unit="voxels",
                reference_frame="Voxel grid of CalciumImageSeries",
                description=f"3D position of neuron {neuron_idx}, as voxel indices (x, y, z) of CalciumImageSeries; "
                            f"multiply by the CalciumImVol grid_spacing for micrometers",
                rate=imaging_rate,
                starting_time=0.0,
            ))

        calcium_imaging_module.add(position_module)

        # Also add the mapping to segmentation ID (segmentation is done below)
        df_tracking = load_per_neuron_position(position_module)

        dt = calc_simple_segmentation_mapping_table(df_tracking)
        calcium_imaging_module.add(dt)

        # Tranpose channel to be last
        print(f"Detected video with frame shape: {f['0/frame'].shape}")
        frame_shape = f["0/frame"].shape
        frame_shape = frame_shape[1:] + (frame_shape[0], )

        nn_keys = []
        for key in f.keys():
            if key.isdigit():
                nn_keys.append(int(key))
        num_frames = np.array(nn_keys).max() + 1    
        if DEBUG:
            num_frames = 10
        series_shape = (num_frames, ) + frame_shape
        
        # Build metadata objects
        grid_spacing = HARVARD_GRID_SPACING_XYZ_UM  # x, y, z in um (Susoy et al. 2021, STAR Methods)
        device = nwbfile.create_device(
            name=device_name,
            description="Microscope of the Samuel lab (Harvard University) used for these recordings, see Susoy et "
                        "al. 2021 (Cell); model and optics are not recorded in the source data")
        channel_metadata = unrecorded_optics_channel_metadata(
            "Channel 0 of the source frames, used as the red (reference) channel",
            "Channel 1 of the source frames, used as the green (GCaMP) channel")
        CalcImagingVolume, _ = build_optical_channel_objects(device, grid_spacing, ['red', 'green'],
                                                             channel_metadata=channel_metadata)
        # Add directly to the file to prevent hdmf.build.errors.OrphanContainerBuildError
        nwbfile.add_imaging_plane(CalcImagingVolume)

        imvol_dask = dask_stack_volumes([da.from_delayed(load_frame(input_path, i), shape=frame_shape, dtype=np.uint16) for i in range(num_frames)])
        imvol_dask = imvol_dask.compute()
        # Check for nan and inf
        if np.isnan(imvol_dask).any() or np.isinf(imvol_dask).any():
            raise ValueError("Input data contains NaN or Inf values")

        chunk_video = (1,) + imvol_dask.shape[1:-1] + (1,)
        video_data = H5DataIO(
            data=CustomDataChunkIterator(array=imvol_dask, chunk_shape=chunk_video, display_progress=True),
            compression="gzip"
        )

        nwbfile.add_acquisition(MultiChannelVolumeSeries(
            name="CalciumImageSeries",
            description="Series of calcium imaging data",
            comments="Calcium imaging data from Harvard lab",
            data=video_data,  # data here should be series of indexed masks
            # Elements below can be kept the same as the CalciumImageSeries defined above
            device=device,
            unit="Voxel gray counts",
            dimension=series_shape,  
            resolution=1.,
            # smallest meaningful difference (in specified unit) between values in data: i.e. level of precision
            rate=imaging_rate,  # sampling rate in hz
            imaging_volume=CalcImagingVolume,
        ))

        # Calculate segmentation using simple watershed
        seg_dask = segment_from_centroids_using_watershed(points, imvol_dask, DEBUG=DEBUG)
        if eager_segmentation_mode:
            print(f"Eager segmentation mode enabled; computing segmentation in memory; estimated size: {seg_dask.nbytes / (1024**3):.2f} GB")
            seg_dask = seg_dask.compute()
            # Check for nan or inf
            if np.isnan(seg_dask).any() or np.isinf(seg_dask).any():
                raise ValueError("Segmentation data contains NaN or Inf values")

        chunk_seg = (1,) + frame_shape[:-1]  # chunk along time only
        print(f"Segmentations will be stored with chunk size {chunk_seg} and size {seg_dask.shape}")
        seg_data = H5DataIO(
            data=CustomDataChunkIterator(array=seg_dask, chunk_shape=chunk_seg, display_progress=True),
            compression="gzip"
        )
        calcium_imaging_module.add(MultiChannelVolumeSeries(
            name="CalciumSeriesSegmentation",
            description="Series of indexed masks associated with calcium segmentation",
            comments="Segmentation masks for calcium imaging data from Harvard lab, generated via watershed",
            data=seg_data,  # data here should be series of indexed masks
            # Elements below can be kept the same as the CalciumImageSeries defined above
            device=device,
            unit=SEGMENTATION_UNIT,
            dimension=frame_shape,  # Gives a warning; what should this be?
            resolution=1.,
            # smallest meaningful difference (in specified unit) between values in data: i.e. level of precision
            rate=imaging_rate,  # sampling rate in hz
            imaging_volume=CalcImagingVolume,
        ))

        # === Write NWB file ===
        with NWBHDF5IO(output_path, "w") as io:
            io.write(nwbfile)

    end_time = time.time()
    print(f"NWB file written to {output_path} (total time: {end_time - start_time:.2f} seconds)")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Convert Harvard data to NWB format.")
    parser.add_argument('--input_path', type=str, required=True, help='Full dataset as an .h5 file')
    parser.add_argument('--output_path', type=str, required=False, help='Output NWB file path')
    parser.add_argument('--session_description', type=str, default=None,
                        help='Session description; default names the recording and the paper')
    parser.add_argument('--identifier', type=str, default=None,
                        help='NWB file identifier; default samuel_lab_<input file name without extension>')
    parser.add_argument('--device_name', type=str, default='HarvardMicroscope', help='Device name')
    parser.add_argument('--imaging_rate', type=float, default=HARVARD_VOLUMES_PER_SECOND, help='Imaging rate (Hz)')
    parser.add_argument('--eager_segmentation_mode', action='store_true', help='Instead of lazy segmentation, compute segmentation eagerly in memory (may be much faster)')
    parser.add_argument('--use_processes', action='store_true', help='Instead of threads for dask, use processes (may be much faster for watershed step)')
    parser.add_argument('--session_start_time', type=str, default=None,
                        help='Acquisition date and time, ISO 8601 with a time zone (e.g. 2019-05-14T13:20:00-04:00). '
                             'Not in the source file; default: the publication date of Susoy et al. 2021')
    parser.add_argument('--debug', action='store_true', help='If set, only convert the first 10 time points')

    args = parser.parse_args()
    # Parse before starting the cluster: a time without a time zone is rejected
    session_start_time = (parse_session_start_time(args.session_start_time) if args.session_start_time
                          else None)
    # Start Dask dashboard for visualization. Imported here, not at module level: other code imports this module
    # for its constants (e.g. the NWB data-release script), which must not need a distributed scheduler.
    from dask.distributed import Client
    client = Client(processes=args.use_processes, n_workers= 4)# if args.eager_segmentation_mode else 16)
    print(f"Dask dashboard available at: {client.dashboard_link}")
    print("If running on a remote computer, you may need to set up SSH port forwarding to access the dashboard in your browser.")
    print("For example, run the following command on your local machine:")
    print("  ssh -N -L 8787:localhost:8787 <your-remote-username>@<remote-host>")
    print("Then open http://localhost:8787 in your local web browser.")

    convert_harvard_to_nwb(
        input_path=args.input_path,
        output_path=args.output_path,
        session_description=args.session_description,
        identifier=args.identifier,
        device_name=args.device_name,
        imaging_rate=args.imaging_rate,
        eager_segmentation_mode=args.eager_segmentation_mode,
        session_start_time=session_start_time,
        DEBUG=args.debug
    )

