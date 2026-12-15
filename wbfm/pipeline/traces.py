import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from collections import defaultdict
from tempfile import TemporaryDirectory

from filelock import FileLock
import numpy as np
import pandas as pd

from wbfm.utils.external.utils_neuron_names import int2name_using_mode, name2int_neuron_and_tracklet
from wbfm.utils.external.utils_zarr import zip_raw_data_zarr
from wbfm.utils.general.postprocessing.utils_metadata import region_props_all_volumes, \
    _convert_nested_dict_to_dataframe
from wbfm.utils.general.preprocessing.utils_preprocessing import preprocessing_lock
from wbfm.utils.general.utils_filenames import atomic_output_path
from wbfm.utils.projects.finished_project_data import PAPER_TRACE_FILENAMES, ProjectData, resolve_trace_channel_mode, \
    video_background_offsets
from wbfm.utils.projects.utils_project import safe_cd
from wbfm.utils.segmentation.util.utils_paths import owns_trace_outputs
from wbfm.utils.traces.traces_pipeline import _unpack_configs_for_traces, match_segmentation_and_tracks_using_centroids, \
    _unpack_configs_for_extraction, _save_traces_as_hdf_and_update_configs, match_segmentation_and_tracks_using_indices
from wbfm.utils.general.high_performance_pandas import get_names_from_df
from wbfm.utils.visualization.plot_traces import make_default_summary_plots_using_config
from wbfm.utils.visualization.utils_segmentation import _unpack_config_reindexing, reindex_segmentation


def _validate_tracking_for_matching(project_data, allow_only_global_tracker, match_using_indices):
    final_tracks = project_data.final_tracks
    if final_tracks is None:
        raise ValueError("Step 4 requires final tracks")
    # Sanity check: make sure that this is not just the global tracker, unless that is explicitly allowed
    if not allow_only_global_tracker:
        # Load the file, which saves which filename was used for the global tracks
        _ = project_data.intermediate_global_tracks
        if project_data.final_tracks_fname == project_data.intermediate_tracks_fname:
            raise ValueError("Final tracks and global tracks are the same. "
                             "If you want to use the global tracker, set allow_only_global_tracker=True")

    if not final_tracks.index.is_unique:
        raise ValueError("Final tracks must have unique volume indices")
    names = get_names_from_df(final_tracks)
    required = ('raw_segmentation_id',) if match_using_indices else ('z', 'x', 'y')
    # Only the columns the matching reads must be unique (e.g. NWB tracks can repeat raw_segmentation_id)
    column_counts = final_tracks.columns.value_counts()
    for name in names:
        if 'tracklet' in name:
            raise ValueError(f"Improper neuron name in final tracks: {name}")
        name2int_neuron_and_tracklet(name)
        for column in required:
            count = column_counts.get((name, column), 0)
            if count != 1:
                raise ValueError(f"Step-4 matching requires exactly one column {column!r} for {name} (found {count})")
    return names


def match_segmentation_and_tracks_using_config(project_data: ProjectData,
                                               allow_only_global_tracker: bool = False,
                                               match_using_indices: bool = True,
                                               DEBUG: bool = False) -> None:
    """
    Connect the 3d traces to previously segmented masks

    NOTE: This assumes that the positions of the global tracks may be non-trivially different
    e.g. from a different tracking algorithm

    Get both red and green traces for each neuron


    Parameters
    ----------
    segment_cfg
    track_cfg
    traces_cfg
    project_cfg
    allow_only_global_tracker
    match_using_indices - If True (default=False), match using indices instead of xyz coordinates
    DEBUG

    Returns
    -------

    """
    project_cfg = project_data.project_config
    track_cfg = project_cfg.get_tracking_config()
    traces_cfg = project_cfg.get_traces_config()
    max_dist, params_start_volume, num_frames = _unpack_configs_for_traces(project_cfg, track_cfg)
    final_tracks = project_data.final_tracks

    final_neuron_names = _validate_tracking_for_matching(project_data, allow_only_global_tracker, match_using_indices)

    # Main loop: Match segmentations to tracks
    # Also: get connected red brightness and mask
    # Initialize multi-index dataframe for data
    all_matches = defaultdict(list)  # key = i_vol; val = [Final idx, segmentation idx, confidence]
    frame_list = list(range(params_start_volume, num_frames + params_start_volume))
    if DEBUG:
        frame_list = frame_list[:2]  # Shorten (to avoid break)
    coords = ['z', 'x', 'y']
    def _get_zxy_from_pandas(t):
        all_zxy = np.zeros((len(final_neuron_names), 3))
        for i, name in enumerate(final_neuron_names):
            all_zxy[i, :] = np.asarray(final_tracks[name][coords].loc[t])
        return all_zxy

    if not final_neuron_names:
        # Emit all volumes so reindexing also clears preexisting masks on an empty rerun.
        all_matches.update((t, np.empty((0, 3))) for t in frame_list)
    elif match_using_indices:
        # If present, we can just directly use the columns from the final_tracks dataframe
        try:
            match_segmentation_and_tracks_using_indices(final_tracks, frame_list, all_matches)
        except KeyError as e:
            project_cfg.logger.error(f"Error matching segmentations and tracks using indices: {e}; "
                                     "Rematching using centroids instead")
            all_matches = defaultdict(list)
            match_segmentation_and_tracks_using_centroids(_get_zxy_from_pandas, all_matches, frame_list, max_dist,
                                                          project_data, DEBUG=DEBUG)
    else:
        match_segmentation_and_tracks_using_centroids(_get_zxy_from_pandas, all_matches, frame_list, max_dist,
                                                      project_data, DEBUG=DEBUG)

    relative_fname = traces_cfg.config['all_matches']
    if DEBUG:
        relative_fname = str(Path(relative_fname).with_suffix('.debug.pickle'))
    temporary = project_cfg.pickle_data_in_local_project(all_matches, relative_fname + '.partial.pickle')
    Path(temporary).replace(project_cfg.resolve_relative_path(relative_fname))


def _matched_sources(matches, raw_names, min_confidence):
    """Accepted raw label per displayed neuron and volume. A merge has multiple sources (-1)."""
    final_ids = [name2int_neuron_and_tracklet(name) for name in raw_names]
    data = np.zeros((len(matches), len(raw_names)), dtype=np.int32)
    position = {idx: j for j, idx in enumerate(final_ids)}
    for row, pairs in enumerate(matches.values()):
        pairs = np.asarray(pairs)
        if not pairs.size:
            continue
        if min_confidence is not None and pairs.shape[1] > 2:
            pairs = pairs[pairs[:, 2] > min_confidence]
        # Reindexing lets the last assignment of the same raw mask win. Preserve the stitched
        # measurement if several raw masks were manually combined into one final neuron.
        owners = {int(raw): int(dest) for dest, raw in pairs[:, :2]}
        for raw, dest in owners.items():
            col = position.get(dest)
            if col is not None:
                data[row, col] = raw if data[row, col] == 0 else -1
    return pd.DataFrame(data, index=list(matches), columns=raw_names)


def _published_gap_samples(project_data):
    """Previously measured (volume, raw label, directly assigned) samples outside the displayed masks."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation import has_reference_runs, reference_segmentation_dir
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import _blend_source_labels
    cfg = project_data.project_config
    seg = cfg.get_segmentation_config()
    if not has_reference_runs(seg.config):
        return None
    traces = cfg.get_traces_config()
    folder = Path(traces.absolute_subfolder)
    recovery = folder / '.curation_gap_samples.npy'
    if not (folder / 'green_traces.h5').exists() and recovery.is_file():
        # An interrupted extraction has already replaced the matches or red HDF.
        return pd.MultiIndex.from_arrays(np.load(recovery).T)
    paths = [traces.resolve_relative_path(traces.config['traces'].get(channel)) for channel in ('red', 'green')]
    matches_path = traces.resolve_relative_path_from_config('all_matches')
    if not all(path and Path(path).is_file() for path in [matches_path, *paths]):
        return None
    old = project_data.red_traces
    if old is None or old.empty or 'area' not in old.columns.get_level_values(-1):
        return None
    areas = old.xs('area', axis=1, level=1).reindex(range(project_data.num_frames))
    # Archived HDFs can contain secondary-run measurements even without a displayed voxel.
    # Usually there was no stitched assignment. An index can also point to a fully occluded raw mask.
    missing = (areas > 0).to_numpy()
    ids = np.array([name2int_neuron_and_tracklet(name) for name in areas])
    masks = project_data.segmentation
    if masks is not None:
        for i in np.flatnonzero(missing.any(axis=1)):
            volume = np.asarray(masks[areas.index[i]])
            missing[i] &= ~np.isin(ids, np.unique(volume[volume > 0]))
    if not missing.any():
        return pd.MultiIndex.from_arrays([[], [], []])
    assigned = _matched_sources(pd.read_pickle(matches_path), areas.columns, traces.config['traces']['min_confidence'])
    assigned = assigned.reindex(areas.index, fill_value=0)
    if masks is None:
        missing &= (assigned == 0).to_numpy()
    time, neuron = np.nonzero(missing)
    refdir = reference_segmentation_dir(seg)
    with np.load(refdir / 'segments.npz') as manifest:
        sources = _blend_source_labels(refdir, assigned, areas.index, int(manifest['n_global']))
    labels = sources.to_numpy()[time, neuron]
    direct = assigned.to_numpy()[time, neuron] > 0
    valid = labels > 0
    return pd.MultiIndex.from_arrays([areas.index[time[valid]], labels[valid], direct[valid]])


def _reference_trace_options(traces_cfg, published_gaps=None):
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import DEFAULT_REFERENCE_TRACES
    given = traces_cfg.config.get('reference_traces')
    if given is not None and not isinstance(given, dict):
        raise ValueError(f"reference_traces in the traces config must be a mapping (e.g. {{placement: subpixel}}), "
                         f"not {given!r}")
    opts = {**DEFAULT_REFERENCE_TRACES, **(given or {})}
    if (published_gaps is not None and 'offset' not in (given or {})
            and not traces_cfg.config['traces'].get('subtracted_offsets')):
        opts['offset'] = None  # preserve the units of published raw sums during a curation rebuild
    crossfade = opts.get('crossfade', True)
    unknown = set(opts) - {'placement', 'voxels', 'subpixel_z', 'offset', 'blend_gate', 'level_match', 'crossfade'}
    if unknown:
        raise ValueError(f"Unknown reference_traces options: {sorted(unknown)}")
    if not isinstance(crossfade, bool):
        raise ValueError("reference_traces.crossfade must be a YAML boolean")
    if 'level_match' in opts and not isinstance(opts['level_match'], bool):
        raise ValueError("reference_traces.level_match must be a YAML boolean")
    return given, opts


def _check_reference_step1(project_data, published_gaps=None):
    project_cfg = project_data.project_config
    segment_cfg = project_cfg.get_segmentation_config()
    from wbfm.utils.segmentation.util.utils_reference_segmentation import (
        check_reference_step1_marker, has_reference_runs, reference_segmentation_dir)
    if segment_cfg.config.get('segmentation_type') != 'reference_propagation':
        return
    refdir = reference_segmentation_dir(segment_cfg)
    check_reference_step1_marker(refdir)
    if has_reference_runs(segment_cfg.config):
        from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import (
            validate_segment_manifest, _uses_saved_shifts)
        if project_cfg.start_volume != 0:
            raise ValueError("Set start_volume to 0 in project_config.yaml for reference segmentation")
        _, opts = _reference_trace_options(project_cfg.get_traces_config(), published_gaps)
        from_shifts = opts.get('crossfade', True) and _uses_saved_shifts(opts['placement'], opts['voxels'], opts['offset'])
        validate_segment_manifest(refdir, project_data.num_frames, from_shifts=from_shifts)


def extract_traces_using_config(project_data: ProjectData,
                                name_mode='neuron',
                                DEBUG=False, green_output=None, published_gaps=None):
    """
    Final step that loops through original data and extracts traces using labeled masks

    Single-channel projects: the one channel (red_data, which is the same as green_data) is read once, and identical
    red and green trace files are written (both are expected by later steps)
    """
    with preprocessing_lock(project_data.project_config):
        _extract_traces(project_data, name_mode, green_output, published_gaps)


def _extract_traces(project_data, name_mode, green_output, published_gaps):
    """Measure and write both channels while holding the preprocessing lock."""
    project_cfg = project_data.project_config
    if project_cfg.get_preprocessing_class().incomplete_marker.exists():
        raise RuntimeError("Preprocessing is incomplete. Finish step 0b before extracting traces.")
    # Step 4c can also be called directly with a project opened before preprocessing ran again.
    # Keep in-memory video overrides if the underlying config is unchanged.
    if getattr(project_data, '_video_config', None) != project_cfg.get_preprocessing_config().config:
        project_data = ProjectData.load_final_project_data(project_cfg.absolute_self_path,
                                                           allow_hybrid_loading=hasattr(project_data, '_nwb_io'),
                                                           skip_nwb_traces=True)
        project_cfg = project_data.project_config
    _check_reference_step1(project_data, published_gaps)
    traces_cfg = project_cfg.get_traces_config()
    coords, reindexed_masks, frame_list, params_start_volume = \
        _unpack_configs_for_extraction(project_cfg, traces_cfg)

    single_channel = project_data.is_single_channel
    if project_data.red_data is None:
        raise FileNotFoundError("The red video is missing from this project")
    if not single_channel and project_data.green_data is None:
        raise FileNotFoundError("The green video is missing from this two-channel project")
    opt = dict(name_mode=name_mode, reindexed_masks=reindexed_masks,
               frame_list=frame_list, params_start_volume=params_start_volume,
               red_video=project_data.red_data,
               green_video=None if single_channel else project_data.green_data)

    def measure_stitched(from_runs=None):
        try:
            red, green = region_props_all_volumes(**opt, from_runs=from_runs)
        except OSError as e:
            project_cfg.logger.error(f"Error extracting traces: {e}; retrying with no parallelization")
            red, green = region_props_all_volumes(**opt, from_runs=from_runs, max_workers=1)
        df_red = _convert_nested_dict_to_dataframe(coords, frame_list, red)
        df_green = df_red.copy() if single_channel else _convert_nested_dict_to_dataframe(coords, frame_list, green)
        return df_red, df_green

    qc, level_qc = [], []
    df_red, df_green = _blend_reference_segment_traces(
        project_data, pd.DataFrame(index=frame_list), None, coords, params_start_volume,
        name_mode=name_mode, qc=qc, level_qc=level_qc, measure_stitched=measure_stitched, published_gaps=published_gaps)

    offsets = {channel: df.attrs['subtracted_offset'] for channel, df in (('red', df_red), ('green', df_green))
               if 'subtracted_offset' in df.attrs}
    if offsets:
        traces_cfg.config['traces']['subtracted_offsets'] = offsets
    else:
        traces_cfg.config['traces'].pop('subtracted_offsets', None)
    final_neuron_names = get_names_from_df(df_red)

    # Calibrate the new measurements from the videos, even when project_data also loaded older trace tables.
    retained = video_background_offsets(project_data)
    background = {channel: 0.0 if channel in offsets else retained[channel] for channel in ('red', 'green')}
    if single_channel:
        background['green'] = background['red']  # Both tables measure red, even on a two-channel acquisition.
    _save_traces_as_hdf_and_update_configs(final_neuron_names, df_green, df_red, traces_cfg, background, green_output)
    level_qc_file = Path(traces_cfg.absolute_subfolder) / 'qc_level_match.csv'
    if level_qc:
        # per neuron x boundary: a large factor can also mean the runs followed different cells; check those neurons
        pd.DataFrame(level_qc).to_csv(level_qc_file, index=False)
    elif level_qc_file.exists():
        level_qc_file.unlink()     # from an earlier extraction with other options
    if qc:
        pd.DataFrame(qc).to_csv(Path(traces_cfg.absolute_subfolder) / 'qc_blend.csv', index=False)
        project_cfg.logger.info(f"Trace QC: {qc[0]['placement']} / {qc[0]['voxels']}, "
                                f"{sum(row['neurons_not_blended'] for row in qc)} neurons x boundaries gated")


def _blend_reference_segment_traces(project_data: ProjectData, df_red, df_green, coords, params_start_volume,
                                    name_mode='neuron', qc=None, level_qc=None, measure_stitched=None,
                                    published_gaps=None):
    """
    Reference segmentation in overlapping runs (segment_volumes, the default): crossfade the traces of the
    overlapping runs instead of switching at one volume (utils_reference_segmentation_segments.blend_segment_traces).
    Single-reference recordings retain their original stitched measurements. Every reference recording has the
    reference_traces offset (default: the camera offset) subtracted, also where the runs are not measured from the
    saved shifts (single reference, crossfade: false, the label-video fallback): there from the stitched sums
    """
    project_cfg = project_data.project_config
    segment_cfg = project_cfg.get_segmentation_config()

    def stitched():
        return (df_red, df_green) if measure_stitched is None else measure_stitched()

    if segment_cfg.config.get('segmentation_type', None) != 'reference_propagation':
        return stitched()
    params = segment_cfg.config.get('reference_segmentation_params', None) or {}
    from wbfm.utils.segmentation.util.utils_reference_segmentation import has_reference_runs, reference_segmentation_dir
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import (
        blend_segment_traces, LABEL_VIDEO_TRACES)
    # How the masks are measured (traces config, reference_traces; see blend_segment_traces): placement 'rounded' /
    # 'subpixel', voxels 'per_volume' / 'fixed', subpixel_z, offset (None, a number or 'auto'). Not set: sub-pixel
    # placement with fixed voxels (DEFAULT_REFERENCE_TRACES; 2026-12-06, 5 recordings: steps > 5% -28 to -49%), or the
    # label videos where that is not possible (carried masks; outputs of removed variants); with options set
    # explicitly, such runs raise
    # Given options override the defaults one by one ({offset: null} keeps sub-pixel / fixed). blend_gate: which
    # neuron x boundary pairs are left to one run ('xy_median', default; 'xy_median_and_z'; '3d_per_volume'; see
    # blend_segment_traces); it applies to the label-video fallback as well. offset: 'auto' by default (the camera
    # offset of each video, subtracted per voxel; later steps then subtract nothing), null for the raw sums (later
    # steps subtract reset_background_per_pixel). level_match (default false, opt-in; only with an offset): match the
    # runs' levels per neuron before the crossfade (blend_segment_traces; factors in 4-traces/qc_level_match.csv)
    given, opts = _reference_trace_options(project_cfg.get_traces_config(), published_gaps)
    crossfade = opts.pop('crossfade', True)
    if not has_reference_runs(segment_cfg.config):
        project_cfg.logger.info("Single-reference compatibility mode (segment_volumes disabled): measuring stitched masks")
        if qc is not None:
            qc.append(dict(switch_volume=None, neurons_not_blended=0, placement='rounded', voxels='per_volume',
                           crossfade=False, blend_gate=None))
        return _subtract_offset_from_stitched(project_data, *stitched(), offset=opts.get('offset'))
    refseg_dir = reference_segmentation_dir(segment_cfg)
    if not (refseg_dir / 'segments.npz').exists():
        raise ValueError(f"Missing {refseg_dir / 'segments.npz'}; restore step-1 outputs or rerun step 1")
    if params_start_volume != 0:
        raise ValueError("Set start_volume to 0 in project_config.yaml for reference segmentation")
    if not crossfade:
        if opts['placement'] != 'rounded' or opts['voxels'] != 'per_volume' or opts.get('subpixel_z'):
            raise ValueError("crossfade: false requires placement: rounded, voxels: per_volume and no subpixel_z")
        project_cfg.logger.info("Measuring displayed stitched masks (rounded / per_volume, crossfade off)")
        if qc is not None:
            qc.append(dict(switch_volume=None, neurons_not_blended=0, placement='rounded', voxels='per_volume',
                           crossfade=False, blend_gate=None))
        return _subtract_offset_from_stitched(project_data, *stitched(), offset=opts.get('offset'))
    # the offset also applies to the label-video fallback (subtracted after it), so it alone does not rule it out
    given_measurement = set(given or {}) - {'blend_gate', 'crossfade', 'offset'}
    project_cfg.logger.info(f"Crossfading the traces of the overlapping segment runs ({refseg_dir}); {opts}")
    single_channel = project_data.is_single_channel
    kw = dict(coords=coords, qc=qc, level_qc=level_qc, measure_stitched=measure_stitched, published_gaps=published_gaps,
              max_dist=float(params.get('segment_blend_max_dist', 3.0)), n_workers=int(params.get('n_workers', 4) or 4))
    kw['z_to_xy_ratio'] = project_data.physical_unit_conversion.z_to_xy_ratio
    final_tracks = project_data.final_tracks
    if final_tracks is not None:
        # Use the same accepted assignments as reindex_segmentation, including centroid-based matches.
        traces_cfg = project_cfg.get_traces_config()
        names = get_names_from_df(final_tracks)
        # Match the column spelling emitted by regionprops, including archives whose final tracks use
        # more leading zeros than their raw-trace tables.
        final_ids = [name2int_neuron_and_tracklet(name) for name in names]
        raw_names = [int2name_using_mode(idx, name_mode) for idx in final_ids]
        matches_file = traces_cfg.resolve_relative_path_from_config('all_matches')
        if matches_file and Path(matches_file).is_file():
            matches = pd.read_pickle(matches_file)
            sources = _matched_sources(matches, raw_names, traces_cfg.config['traces']['min_confidence'])
        elif names:
            sources = final_tracks.xs('raw_segmentation_id', axis=1, level=1).loc[:, names]
            sources = sources.set_axis(raw_names, axis=1)
        else:
            sources = pd.DataFrame(index=df_red.index)
        kw['assigned_sources'] = sources
    args = (refseg_dir, df_red, None if single_channel else df_green, project_data.red_data,
            None if single_channel else project_data.green_data)
    try:
        return blend_segment_traces(*args, **kw, **opts)
    except NotImplementedError as e:
        if given_measurement:
            raise
        if qc is not None:
            qc.clear()
        if level_qc is not None:
            level_qc.clear()
        project_cfg.logger.warning(f"Traces from the label videos (rounded placement; offset subtracted from the "
                                   f"blended sums): {e}")
        # the label-video blend is linear in the sums and the voxel counts, so the offset can be subtracted after it
        df_red, df_green = blend_segment_traces(*args, **kw, **LABEL_VIDEO_TRACES, blend_gate=opts['blend_gate'])
        return _subtract_offset_from_stitched(project_data, df_red, df_green, opts.get('offset'))


def _subtract_offset_from_stitched(project_data: ProjectData, df_red, df_green, offset):
    """offset (None, a number or 'auto') per voxel from the sums of tables measured without it (stitched masks or
    the label-video blend): sum - offset * area, recorded in df.attrs['subtracted_offset'] as blend_segment_traces
    does. Single-channel projects: both tables from the red video."""
    if offset is None:
        return df_red, df_green
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import _subtract_offset
    _subtract_offset(df_red, project_data.red_data, offset, 'red')
    if project_data.is_single_channel:
        df_green = df_red.copy()
    else:
        _subtract_offset(df_green, project_data.green_data, offset, 'green')
    return df_red, df_green


def calc_paper_traces_using_config(project_data: ProjectData,
                                   DEBUG=False):
    """
    Calculate paper traces using the traces config

    The traces were just (re)extracted, so any cached paper traces are outdated: they are deleted first. Otherwise a
    rerun of step 4 (e.g. after rerunning segmentation, or converting a project to single-channel) silently reuses the
    paper traces of the previous run.
    """
    project_data.data_cacher.clear_disk_cache(verbose=0)
    # Also produce the paper-style "final" traces, and copy them to the final traces folder
    if project_data.red_traces is not None and project_data.red_traces.shape[1] == 0:
        # Keep the recording's time axis and replace any summaries left by a previous nonempty run.
        rows = project_data.red_traces.index[:project_data.project_config.num_frames]
        seconds = np.arange(len(rows)) / project_data.physical_unit_conversion.volumes_per_second
        empty = pd.DataFrame(index=seconds)
        for fname in project_data.data_cacher.list_of_paper_trace_methods(return_filenames=True):
            if fname is not None:
                empty.to_hdf(fname, key='df_with_missing')
    else:
        project_data.calc_all_paper_traces()
    project_data.copy_paper_traces_to_main_folder()


def reindex_segmentation_using_config(project_data: ProjectData, DEBUG=False):
    """
    Reindexes segmentation, which originally has arbitrary numbers, to reflect tracking
    """
    project_cfg = project_data.project_config
    traces_cfg = project_cfg.get_traces_config()
    raw_seg_masks = project_data.raw_segmentation

    all_matches, new_masks, min_confidence, out_fname = _unpack_config_reindexing(traces_cfg, raw_seg_masks, project_cfg)
    options = {}
    segment_cfg = project_cfg.get_segmentation_config()
    from wbfm.utils.segmentation.util.utils_reference_segmentation import has_reference_runs, reference_segmentation_dir
    if has_reference_runs(segment_cfg.config):
        manifest = reference_segmentation_dir(segment_cfg) / 'segments.npz'
        with np.load(manifest) as segments:
            # The stitched video holds global identities, including masks with no surviving final match.
            options['lut_size'] = int(segments['n_global']) + 1
    try:
        reindex_segmentation(DEBUG, all_matches, raw_seg_masks, new_masks, min_confidence, **options)
    except OSError as e:
        project_cfg.logger.error(f"Error reindexing segmentation: {e}; retrying with no parallelization")
        reindex_segmentation(DEBUG, all_matches, raw_seg_masks, new_masks, min_confidence, max_workers=1, **options)

    return out_fname


def _remove_published_paper_traces(traces_cfg):
    folder = Path(traces_cfg.absolute_subfolder)
    for name in PAPER_TRACE_FILENAMES:
        (folder / name).unlink(missing_ok=True)


def _mark_raw_traces_complete(path, single_channel):
    # PPCA draws from NumPy's global RandomState. Persist its state at the old raw/paper boundary
    # so a separate process (or a retry) gets the same initial loadings as the combined step.
    generator, keys, position, has_gaussian, gaussian = np.random.get_state()
    temporary = path.with_suffix('.partial.npz')
    np.savez(temporary, generator=generator, keys=keys, position=position,
             has_gaussian=has_gaussian, gaussian=gaussian, single_channel=single_channel)
    temporary.replace(path)


def _require_owned_traces(project_cfg, traces_cfg, paper_only=False):
    if not owns_trace_outputs(project_cfg.project_dir, traces_cfg, paper_only=paper_only):
        raise ValueError(f"Cannot write borrowed trace outputs from {traces_cfg.absolute_self_path}: "
                         f"outputs must belong to the invoking project {project_cfg.project_dir}")


def _recover_paper_outputs(folder, outputs):
    pending = folder / '.paper-traces.pending'
    committed = folder / '.paper-traces.committed'
    missing = json.loads(pending.read_text()) if pending.exists() else []
    publication_complete = committed.exists()
    for output in outputs:
        previous = output.with_name(f'{output.name}.previous')
        if publication_complete:
            previous.unlink(missing_ok=True)
        elif previous.exists():
            # Also recovers .previous files from rebuilds predating the transaction marker.
            previous.replace(output)
        elif os.path.relpath(output, folder) in missing:
            output.unlink(missing_ok=True)
    pending.unlink(missing_ok=True)
    committed.unlink(missing_ok=True)


@contextmanager
def _locked_trace_outputs(project_cfg, paper_only=False):
    traces_cfg = project_cfg.get_traces_config()
    _require_owned_traces(project_cfg, traces_cfg, paper_only=paper_only)
    folder = Path(traces_cfg.absolute_subfolder)
    with FileLock(str(Path(project_cfg.project_dir) / '.paper-traces.lock')), safe_cd(project_cfg.project_dir):
        # The managed filenames include both modes. Recovery must work even with unreadable inputs.
        project = ProjectData(project_cfg.project_dir, project_cfg, _is_single_channel=project_cfg.is_single_channel)
        cached = [Path(path) for path in project.data_cacher.disk_cache_filenames()]
        published = [folder / name for name in PAPER_TRACE_FILENAMES]
        _recover_paper_outputs(folder, [*published, *cached])
        yield traces_cfg


def _back_up_paper_output(path):
    if path.exists():
        path.replace(path.with_name(f'{path.name}.previous'))


@contextmanager
def _stage_paper_outputs(cache, folder):
    cache_dir = cache.cache_dir
    if cache_dir is None:
        raise PermissionError("Cannot create the project's paper trace cache")
    cached = [Path(path) for path in cache.disk_cache_filenames()]
    published = [folder / name for name in PAPER_TRACE_FILENAMES]
    outputs = [*cached, *published]
    pending = folder / '.paper-traces.pending'
    with TemporaryDirectory(dir=cache_dir, prefix='.paper-traces-') as staged:
        # Remember absent outputs too, so a killed first publication can be rolled back.
        with atomic_output_path(pending) as temp:
            temp.write_text(json.dumps([os.path.relpath(p, folder) for p in outputs if not p.exists()]))
        try:
            for output in published:
                _back_up_paper_output(output)
            cache.rebuild_cache_dir = staged
            try:
                yield
            finally:
                cache.rebuild_cache_dir = None
            for output in cached:
                _back_up_paper_output(output)
                new = Path(staged) / output.name
                if new.is_file():
                    new.replace(output)
            # One commit point for both directories, including removal of inactive variants.
            pending.replace(folder / '.paper-traces.committed')
        finally:
            _recover_paper_outputs(folder, outputs)


def _write_paper_traces(project_cfg, cpu_limit=None, **project_kwargs):
    traces_cfg = project_cfg.get_traces_config()
    project_kwargs.update(allow_hybrid_loading=False, require_step4_traces=True)
    project_data = ProjectData.load_final_project_data(project_cfg, **project_kwargs)
    project_data.data_cacher.ppca_cpu_limit = cpu_limit
    # Both raw tables have the same validated volume index. The microscope may be offline.
    project_data.num_frames = len(project_data.red_traces.index[:project_cfg.num_frames])
    with _stage_paper_outputs(project_data.data_cacher, Path(traces_cfg.absolute_subfolder)):
        calc_paper_traces_using_config(project_data)
    project_cfg.logger.info("paper traces complete")


def finish_step_4_paper_traces(project_cfg, **project_kwargs):
    """Rebuild paper traces from finished raw traces, replaying the saved RNG state when available."""
    with _locked_trace_outputs(project_cfg, paper_only=True) as traces_cfg:
        marker = Path(traces_cfg.absolute_subfolder) / 'raw_traces_complete.npz'
        if marker.with_suffix('.partial.npz').exists():
            raise RuntimeError("Raw trace extraction is incomplete. Finish step 4 before retrying paper traces.")
        if marker.exists():
            with np.load(marker) as state:
                np.random.set_state((str(state['generator']), state['keys'], int(state['position']),
                                     int(state['has_gaussian']), float(state['gaussian'])))
        _write_paper_traces(project_cfg, **project_kwargs)


def full_step_4_make_traces_from_config(project_cfg, allow_only_global_tracker=False, match_using_indices=True,
                                        DEBUG=False, make_paper_traces=True, cpu_limit=None, debug_tracks=None,
                                        after_curation=False,
                                        **project_kwargs):
    """Publish traces and return the tracks filename used for matching, or write a two-volume debug preview."""
    project_kwargs['verbose'] = project_kwargs.get('verbose', 0)
    # Acquire both locks before moving any previous trace files or opening the videos.
    with _locked_trace_outputs(project_cfg) as traces_cfg, preprocessing_lock(project_cfg):
        # Fresh extraction uses the current videos, even if an earlier extraction left a marker.
        project_cfg.get_preprocessing_class(do_background_subtraction=False, refresh=True)
        project_kwargs['initialization_kwargs'] = dict(project_kwargs.get('initialization_kwargs') or {})
        project_kwargs['initialization_kwargs']['_is_single_channel'] = resolve_trace_channel_mode(
            project_cfg, for_extraction=True)
        project_data = ProjectData.load_final_project_data(project_cfg, **project_kwargs)
        if DEBUG and debug_tracks is not None:
            project_data.final_tracks = debug_tracks
        _validate_tracking_for_matching(project_data, allow_only_global_tracker, match_using_indices)
        selected_tracks = project_data.final_tracks_fname
        from wbfm.pipeline.seed_traces import seed_trace_options
        seed_traces = seed_trace_options(traces_cfg)['enabled']     # a wrong option fails before the extraction
        published_gaps = _published_gap_samples(project_data) if after_curation else None
        _check_reference_step1(project_data, published_gaps)
        if project_data.raw_segmentation is None or project_data.red_data is None:
            raise FileNotFoundError("Step 4 requires raw segmentation masks and the red video")
        if not project_data.is_single_channel and project_data.green_data is None:
            raise FileNotFoundError("The green video is missing from this two-channel project")
        # Set environment variables to (try to) deal with rare blosc decompression errors
        os.environ["BLOSC_NOLOCK"] = "1"
        os.environ["BLOSC_NTHREADS"] = "1"
        if DEBUG:
            match_segmentation_and_tracks_using_config(project_data, allow_only_global_tracker, match_using_indices,
                                                       DEBUG=True)
            return
        # Staged HDFs of a killed attempt; reclaim the space before the masks are rebuilt (green_traces.previous.h5
        # is kept for recovery)
        shutil.rmtree(Path(traces_cfg.resolve_relative_path('4-traces')) / '.staging_raw_traces', ignore_errors=True)
        Path(traces_cfg.resolve_relative_path('4-traces/green_traces.partial.h5')).unlink(missing_ok=True)
        _remove_published_paper_traces(traces_cfg)
        project_data.data_cacher.clear_disk_cache(verbose=0)
        marker = Path(traces_cfg.absolute_subfolder) / 'raw_traces_complete.npz'
        # The traces target requires green. Publish it last so any interruption schedules raw extraction.
        green = Path(traces_cfg.resolve_relative_path('4-traces/green_traces.h5'))
        pending_green = green.with_suffix('.partial.h5')
        previous_green = green.with_suffix('.previous.h5')
        gap_recovery = green.parent / '.curation_gap_samples.npy'
        if published_gaps is not None:
            from wbfm.utils.general.utils_filenames import atomic_output_path
            with atomic_output_path(gap_recovery) as temporary, temporary.open('wb') as stream:
                np.save(stream, published_gaps.to_frame(index=False).to_numpy(dtype=np.int64))
        if green.exists():
            green.replace(previous_green)
            project_cfg.logger.info(f"Moved previous green traces to {previous_green} for recovery")
        # Distinguish an interrupted extraction with old raw HDFs from a complete, pre-marker project.
        partial = marker.with_suffix('.partial.npz')
        if marker.exists():
            marker.replace(partial)
        else:
            partial.touch()
        # Overwrites matching pickle object; nothing needs to be reloaded
        match_segmentation_and_tracks_using_config(project_data,
                                                   allow_only_global_tracker=allow_only_global_tracker,
                                                   match_using_indices=match_using_indices,
                                                   DEBUG=DEBUG)

        # Creates segmentations indexed to tracking
        project_data = ProjectData.load_final_project_data(project_cfg, skip_nwb_traces=True, **project_kwargs)
        new_mask_fname = reindex_segmentation_using_config(project_data)

        # Zips the reindexed segmentations to shrink requirements
        out_fname_zip = str(zip_raw_data_zarr(new_mask_fname))
        traces_cfg = project_data.project_config.get_traces_config()
        relative_fname = traces_cfg.unresolve_absolute_path(out_fname_zip)
        traces_cfg.config['reindexed_masks'] = relative_fname
        traces_cfg.update_self_on_disk()

        # Reads masks from disk, and writes traces
        project_data = ProjectData.load_final_project_data(project_cfg, skip_nwb_traces=True, **project_kwargs)
        _extract_traces(project_data, 'neuron', pending_green, published_gaps)

        single_channel = project_data.is_single_channel
        _mark_raw_traces_complete(marker, single_channel)
        pending_green.replace(green)
        previous_green.unlink(missing_ok=True)
        gap_recovery.unlink(missing_ok=True)
        project_cfg.logger.info("raw traces complete")
        if not make_paper_traces:
            # A session open during extraction may have cached paper traces of the previous raw traces
            project_data.data_cacher.clear_disk_cache(verbose=0)
            return selected_tracks

        try:
            _write_paper_traces(project_cfg, cpu_limit=cpu_limit, **project_kwargs)
        except Exception as e:
            project_cfg.logger.exception(f"paper traces FAILED (raw traces are fine): {e}")

        try:
            # By default make some visualizations
            project_data = ProjectData.load_final_project_data(project_cfg, **project_kwargs)
            project_data.data_cacher.ppca_cpu_limit = cpu_limit
            if project_data.neuron_names:
                make_default_summary_plots_using_config(project_data)
            else:
                project_data.logger.info("No neurons were measured; skipping trace plots")
        except Exception as e:
            project_data.logger.error(f"Encountered error while making visualizations; this step may have failed and need to be rerun, but leaving intermediate products for debugging ({e})")

        if seed_traces and not after_curation:
            # Opt-in (traces config seed_traces.enabled). They depend only on step 1 and the videos, so the
            # re-extraction after curation (3b+update_after_manual_annotation.py) does not redo them
            try:
                from wbfm.pipeline.seed_traces import calc_seed_traces_using_config
                calc_seed_traces_using_config(project_cfg, n_workers=cpu_limit)
            except Exception as e:
                project_cfg.logger.exception(f"seed traces FAILED (the raw traces are fine): {e}")
    return selected_tracks
