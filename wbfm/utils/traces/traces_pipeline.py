import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import zarr
from tqdm.auto import tqdm

from wbfm.utils.external.utils_neuron_names import name2int_neuron_and_tracklet
from wbfm.utils.general.high_performance_pandas import get_names_from_df
from wbfm.utils.neuron_matching.utils_matching import calc_nearest_neighbor_matches
from wbfm.utils.projects.finished_project_data import ProjectData, read_step4_traces
from wbfm.utils.projects.project_config_classes import SubfolderConfigFile, ModularProjectConfig
from wbfm.utils.tracklets.training_data_from_tracklets import build_subset_df_from_tracklets


def extract_traces_of_training_data_from_config(project_cfg: SubfolderConfigFile,
                                                training_cfg: SubfolderConfigFile,
                                                name_mode='tracklet'):
    """Principally used for positions, but the rest could be useful for quality control"""
    project_data = ProjectData.load_final_project_data_from_config(project_cfg, to_load_tracklets=True)
    df = project_data.df_all_tracklets
    which_frames = project_data.which_training_frames

    df_train = build_subset_df_from_tracklets(df, which_frames)
    df_train = df_train.dropna().reset_index(drop=True)

    # Note that the training config works with the same function as step 4c for getting the local masks
    fname = os.path.join("2-training_data", "training_data_tracks.h5")
    if hasattr(df_train, 'sparse'):
        df_train = df_train.sparse.to_dense()
    training_cfg.save_data_in_local_project(df_train, fname, also_save_csv=True)


def _save_traces_as_hdf_and_update_configs(final_neuron_names: list,
                                           df_green: pd.DataFrame,
                                           df_red: pd.DataFrame,
                                           traces_cfg: SubfolderConfigFile, background_per_pixel: dict,
                                           green_output=None) -> None:
    # Save traces (red and green) and neuron names
    # Note: both files are always written (snakemake targets and status checks need them); for single-channel
    # projects they are identical
    # csv doesn't work well when some entries are lists
    red_fname = Path('4-traces/red_traces.h5')
    green_fname = Path('4-traces/green_traces.h5')
    red_path = Path(traces_cfg.resolve_relative_path(str(red_fname)))
    green_path = green_output or Path(traces_cfg.resolve_relative_path(str(green_fname)))
    red_path.parent.mkdir(parents=True, exist_ok=True)
    # A fixed staging folder, so that one left by a killed attempt is removed by the next
    staged = red_path.parent / '.staging_raw_traces'
    shutil.rmtree(staged, ignore_errors=True)
    staged.mkdir()
    try:
        for channel, df in [('red', df_red), ('green', df_green)]:
            path = staged / f'{channel}.h5'
            # Keep the remaining correction with the sums, including when a project borrows just these HDFs.
            with pd.HDFStore(path, mode='w') as store:
                store.put('df_with_missing', df)
                store.get_storer('df_with_missing').attrs.background_per_pixel = background_per_pixel[channel]
            read_step4_traces(path, channel)
        (staged / 'red.h5').replace(red_path)
        (staged / 'green.h5').replace(green_path)
    finally:
        shutil.rmtree(staged, ignore_errors=True)

    # Save the output filenames
    traces_cfg.config['traces']['green'] = str(green_fname)
    traces_cfg.config['traces']['red'] = str(red_fname)
    traces_cfg.config['traces']['neuron_names'] = final_neuron_names
    traces_cfg.update_self_on_disk()


def match_segmentation_and_tracks_using_indices(final_tracks, frame_list, all_matches):
    """
    See also match_segmentation_and_tracks_using_centroids
    """

    all_neurons = final_tracks.columns.get_level_values(0).unique()
    all_neuron_ids = np.array([name2int_neuron_and_tracklet(n) for n in all_neurons], dtype=int)
    for i_volume in tqdm(frame_list, desc="Matching segmentation and tracks using segmentation indices"):
        # Get the array of matches for this time point, dropping nan values, in the format: [Final idx, segmentation idx, confidence]
        # Check if the time point exists in the final_tracks dataframe
        if i_volume not in final_tracks.index:
            continue
        this_seg_idx = final_tracks.loc[i_volume, (slice(None), 'raw_segmentation_id')].values
        if len(this_seg_idx) == 0:
            # No indices for this volume, skip
            continue
        valid_idx = np.where(~np.isnan(this_seg_idx))[0]
        this_seg_idx = this_seg_idx[valid_idx].astype(int)
        this_final_idx = all_neuron_ids[valid_idx]
        this_conf = np.ones_like(this_final_idx, dtype=float)  # Confidence is 1.0 for all matches

        all_matches[i_volume] = np.array([this_final_idx, this_seg_idx, this_conf]).T


def match_segmentation_and_tracks_using_centroids(_get_zxy_from_pandas: Callable,
                                                  all_matches: defaultdict,
                                                  frame_list: list,
                                                  max_dist: float,
                                                  project_data: ProjectData,
                                                  DEBUG: bool = False) -> None:
    """

    Parameters
    ----------
    _get_zxy_from_pandas
    all_matches
    frame_list
    max_dist
    project_data

    Returns
    -------
    None
    """
    # _get_zxy_from_pandas returns rows in sorted final-name order.
    names = get_names_from_df(project_data.final_tracks)
    final_ids = [name2int_neuron_and_tracklet(name) for name in names]
    for i_volume in tqdm(frame_list, desc="Matching segmentation and tracks using centroids"):
        # Get tracking point cloud
        # NOTE: This dataframe starts at 0, not start_volume
        try:
            zxy0 = _get_zxy_from_pandas(i_volume)
            # TODO: use physical units and align between z and xy
            zxy1 = project_data.get_centroids_as_numpy(i_volume)
        except KeyError:
            zxy0, zxy1 = [], []
        if len(zxy1) == 0 or len(zxy0) == 0:
            continue
        # Get matches
        matches, conf, = calc_nearest_neighbor_matches(zxy0, zxy1, max_dist=max_dist)

        def seg_array_to_mask_ind(i):
            # The seg_zxy array has the 0th row corresponding to segmentation mask label 1
            # BUT can also skip rows and might generally be non-monotonic
            return project_data.segmentation_metadata.i_in_array_to_mask_index(i_volume, i)

        # Save
        all_matches[i_volume] = np.array(
            [[final_ids[m[0]], seg_array_to_mask_ind(m[1]), c] for m, c in zip(matches, conf)]
        )


def _unpack_configs_for_traces(project_cfg, track_cfg):
    # Settings
    max_dist = track_cfg.config['final_3d_tracks']['max_dist_to_segmentation']
    params_start_volume = project_cfg.start_volume
    project_data = ProjectData.load_final_project_data_from_config(project_cfg)
    num_frames = project_data.num_frames

    return max_dist, params_start_volume, num_frames


def _unpack_configs_for_extraction(project_cfg: ModularProjectConfig, traces_cfg):
    # Settings
    params_start_volume = project_cfg.start_volume
    project_data = ProjectData.load_final_project_data_from_config(project_cfg)
    num_frames = project_data.num_frames
    frame_list = list(range(params_start_volume, num_frames + params_start_volume))

    coords = ['z', 'x', 'y']
    fname = traces_cfg.resolve_relative_path_from_config('reindexed_masks')
    reindexed_masks = zarr.open(fname)

    return coords, reindexed_masks, frame_list, params_start_volume
