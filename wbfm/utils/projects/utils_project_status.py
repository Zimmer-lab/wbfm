import logging
import os.path as osp
from tqdm.auto import tqdm

from wbfm.utils.external.utils_zarr import resolve_zarr_path, zarr_reader_folder_or_zipstore
from wbfm.utils.external.custom_errors import AnalysisOutOfOrderError, IncompleteConfigFileError
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.utils.projects.utils_project import safe_cd


def _check_and_print(all_to_check: list, description: str, verbose: int):
    all_exist = all(map(osp.exists, all_to_check))
    if verbose >= 1:
        if all_exist:
            if verbose >= 2:
                print(f"Found all files ({description})")
        else:
            print(f"Did not find some necessary files: {all_to_check}")
    return all_exist


def check_all_needed_data_for_step(project_config: ModularProjectConfig,
                                   step_index: int,
                                   raise_error=True,
                                   training_data_required=True,
                                   verbose=1):
    if project_config is None or not project_config.has_valid_self_path:
        logging.warning("No project config provided; cannot check data")
        if raise_error:
            raise IncompleteConfigFileError("No project config provided; cannot check data")
        else:
            return True
    flag = True
    if step_index > 0:
        flag = check_preprocessed_data(project_config, verbose)
        if not flag and raise_error:
            raise AnalysisOutOfOrderError('Preprocessing')
    if step_index > 1:
        flag = check_segmentation(project_config, verbose)
        if not flag and raise_error:
            raise AnalysisOutOfOrderError('Segmentation')
    if step_index > 2:
        if training_data_required:
            flag = check_training_final(project_config, verbose)
        else:
            flag = True
        if not flag and raise_error:
            raise AnalysisOutOfOrderError('Training data')
    if step_index > 3:
        flag = check_tracking(project_config, verbose)
        if not flag and raise_error:
            raise AnalysisOutOfOrderError('Tracking')
    if step_index > 4:
        flag = check_traces(project_config, verbose)
        if not flag and raise_error:
            raise AnalysisOutOfOrderError('Traces')
    return flag


def check_preprocessed_data(project_config: ModularProjectConfig, verbose=0):

    try:
        p = project_config.get_preprocessing_class()
        all_to_check = [
            p.get_path_to_preprocessed_data(red_not_green=True),
            p.get_path_to_preprocessed_data(red_not_green=False)
        ]
        all_exist = _check_and_print(all_to_check, 'preprocessed data', verbose)

        return all_exist
    except (AssertionError, TypeError):
        return False


def check_segmentation(project_config: ModularProjectConfig, verbose=0):
    cfg_segment = project_config.get_segmentation_config()

    try:
        all_to_check = [
            resolve_zarr_path(cfg_segment.resolve_relative_path_from_config('output_masks')),
            cfg_segment.resolve_relative_path_from_config('output_metadata')
        ]
        all_exist = _check_and_print(all_to_check, 'segmentation', verbose)

        return all_exist
    except (AssertionError, TypeError):
        return False


def check_training_raw(project_config: ModularProjectConfig, verbose=0):
    cfg_training = project_config.get_training_config()

    try:
        with safe_cd(cfg_training.project_dir):
            training_folder = '2-training_data'
            file_names = ['clust_df_dat.pickle', 'frame_dat.pickle', 'match_dat.pickle']
            all_to_check = map(lambda file: osp.join(training_folder, 'raw', file), file_names)
            all_exist = _check_and_print(all_to_check, 'raw training data', verbose)
            return all_exist
    except (AssertionError, TypeError):
        return False


def check_training_only_tracklets(project_config: ModularProjectConfig, verbose=0):
    cfg_training = project_config.get_training_config()

    try:
        all_to_check = [
            cfg_training.resolve_relative_path_from_config('df_3d_tracklets'),
        ]
        all_exist = _check_and_print(all_to_check, 'all tracklets', verbose)
        return all_exist
    except (AssertionError, TypeError):
        return False


def check_training_final(project_config: ModularProjectConfig, verbose=0):
    cfg_training = project_config.get_training_config()

    try:
        all_to_check = [
            cfg_training.resolve_relative_path_from_config('df_3d_tracklets'),
            cfg_training.resolve_relative_path_from_config('df_training_3d_tracks'),
            cfg_training.resolve_relative_path_from_config('reindexed_masks'),
            cfg_training.resolve_relative_path_from_config('reindexed_metadata')
        ]
        all_exist = _check_and_print(all_to_check, 'final training data', verbose)
        return all_exist
    except (AssertionError, TypeError):
        return False


def check_tracking(project_config: ModularProjectConfig, verbose=0):
    tracking_cfg = project_config.get_tracking_config()

    try:
        all_to_check = [tracking_cfg.resolve_relative_path_from_config('final_3d_tracks_df')]
        all_exist = _check_and_print(all_to_check, 'tracking', verbose)

        return all_exist
    except (AssertionError, TypeError):
        return False


def check_traces(project_config: ModularProjectConfig, verbose=0, require_matches=True):
    try:
        with safe_cd(project_config.project_dir):
            traces_cfg = project_config.get_traces_config()
            if osp.exists(osp.join(traces_cfg.absolute_subfolder, 'raw_traces_complete.partial.npz')):
                return False
            all_to_check = []
            for channel in ('red', 'green'):
                configured = traces_cfg.config.get('traces', {}).get(channel)
                path = (traces_cfg.resolve_relative_path(configured) if configured else
                        traces_cfg.resolve_relative_path(f'{channel}_traces.h5', prepend_subfolder=True))
                all_to_check.append(path)
                # Mask intermediates alone do not mean seed fitting succeeded.
                if configured == f'4-traces/{channel}_mask_traces.h5':
                    all_to_check.append(traces_cfg.resolve_relative_path(f'4-traces/{channel}_traces.h5'))
            if require_matches:
                matched = traces_cfg.config.get('all_matches')
                all_to_check.append(traces_cfg.resolve_relative_path(matched) if matched else
                                    traces_cfg.resolve_relative_path('all_matches.pickle', prepend_subfolder=True))
            all_exist = _check_and_print(all_to_check, 'traces', verbose)

            return all_exist
    except (AssertionError, TypeError):
        return False


def available_trace_table(project_data, channel_mode=None, calculation_mode=None):
    """Table supplying the neuron names and time span, including signal-only NWB recordings."""
    if channel_mode == 'SignalDFoF':
        return project_data.nwb_dff_traces
    if calculation_mode == 'likelihood':
        return project_data.final_tracks
    if channel_mode is not None:
        return project_data.red_traces if channel_mode == 'red' else project_data.green_traces
    for name in ('red_traces', 'green_traces', 'nwb_dff_traces'):
        traces = getattr(project_data, name, None)
        if traces is not None and not traces.empty:
            return traces
    return None


def trace_tables_share_neuron_ids(first, second):
    """Row-based NWB names can only be joined within their source ROI table."""
    if first is None or second is None:
        return False
    if first is second or all(t.attrs.get('has_project_neuron_ids', True) for t in (first, second)):
        return True
    source = first.attrs.get('nwb_roi_table_id')
    return source is not None and source == second.attrs.get('nwb_roi_table_id')


def trace_neuron_names(project_data, channel_mode, calculation_mode='integration'):
    from wbfm.utils.general.high_performance_pandas import get_names_from_df
    from wbfm.utils.general.utils_paper import channel_mode_requires_two_channels

    traces = available_trace_table(project_data, channel_mode, calculation_mode)
    if traces is None or traces.empty:
        return []
    names = get_names_from_df(traces)
    if (channel_mode != 'SignalDFoF' and calculation_mode != 'likelihood'
            and channel_mode_requires_two_channels(channel_mode)):
        reference = project_data.red_traces
        if not trace_tables_share_neuron_ids(reference, traces):
            return []
        names = [name for name in names if name in reference]
        if channel_mode == 'linear_model':
            predictors = ('area', 'intensity_image', 'x', 'y')
            names = [name for name in names if all((name, field) in reference for field in predictors)
                     and (name, 'intensity_image') in traces]
    return names


def check_traces_and_segmentation_sanity(project_data, max_frames_to_sample: int = 20,
                                         check_traces: bool = True,
                                         check_segmentation: bool = True) -> list:
    """
    Return a list of user-facing problem strings; empty if the project looks sane.

    Designed to be called by GUIs (trace explorer, progress GUI) so that users get a
    clear error instead of a blank/missing trace display when segmentation failed.

    Parameters
    ----------
    project_data
        Duck-typed ProjectData-like object (only attributes are used, to avoid imports)
    max_frames_to_sample
        Number of frames to sample evenly when counting segmented objects
    check_traces
        If True, report when the traces table is empty/missing
    check_segmentation
        If True, inspect segmentation metadata for failed segmentation (no objects,
        or too many objects)

    Checks:
    - No traces found (empty/missing traces dataframe)
    - No objects found in segmentation metadata
    - Too many objects per frame (segmentation likely failed, e.g. unsuited dataset or
      parameters): object count saturates the configured max_number_of_objects, or is
      implausibly high (> 500) when no cap is configured or for reference segmentation (its cap is per run reference)
    - Most frames have zero detected objects (nearly-empty segmentation)
    """
    import numpy as np

    problems = []

    # --- No traces ---------------------------------------------------------
    if check_traces and available_trace_table(project_data) is None:
        problems.append(
            "No traces found: the traces table is empty (or missing). "
            "This usually means segmentation or tracking failed, or the wrong project was loaded. "
            "Check that earlier pipeline steps completed and that segmentation parameters "
            "match this dataset."
        )

    # --- Object counts from segmentation metadata --------------------------
    if not check_segmentation:
        return problems

    seg_meta = getattr(project_data, 'segmentation_metadata', None)
    if seg_meta is None:
        return problems

    try:
        frames = list(seg_meta.which_frames)
    except Exception:
        return problems
    if not frames:
        problems.append(
            "No objects found in segmentation metadata: no frames contain detected objects. "
            "Segmentation likely failed; check the dataset and segmentation parameters "
            "(e.g. thresholds, max_number_of_objects) and re-run segmentation."
        )
        return problems

    # Sample frames evenly for speed
    if len(frames) > max_frames_to_sample:
        sample_idx = np.linspace(0, len(frames) - 1, max_frames_to_sample).astype(int)
        sampled_frames = [frames[i] for i in sample_idx]
    else:
        sampled_frames = frames

    counts = []
    for t in sampled_frames:
        try:
            counts.append(len(seg_meta.detect_neurons_from_file(int(t))))
        except Exception:
            continue
    if not counts:
        return problems

    max_count = int(max(counts))
    median_count = float(np.median(counts))

    # Configured cap, if available. Reference segmentation (reference_propagation) caps each run's reference, not each
    # frame: a frame holds the masks of the runs covering it plus carried masks, so it can exceed the cap without any
    # failure (muscle beads, cap 300: up to 325 per frame); only the implausibility fallback applies there.
    max_allowed = None
    try:
        cfg = getattr(project_data, 'project_config', None)
        seg_cfg = cfg.get_segmentation_config()
        if seg_cfg.config.get('segmentation_type') != 'reference_propagation':
            max_allowed = seg_cfg.config.get('postprocessing_params', {}).get('max_number_of_objects')
    except Exception:
        max_allowed = None

    if max_count == 0:
        problems.append(
            "No objects found in segmentation for any sampled frame. "
            "Segmentation likely failed; check the dataset and segmentation parameters "
            "and re-run segmentation."
        )
    elif median_count == 0:
        problems.append(
            f"Segmentation found objects in only a few frames (max {max_count} objects in a "
            "sampled frame, but the median sampled frame is empty). "
            "Tracking/traces will be unreliable; consider re-running segmentation."
        )
    elif max_allowed is not None and max_count >= int(max_allowed):
        problems.append(
            f"Too many objects identified (segmentation likely failed): found up to {max_count} "
            f"objects per frame, reaching the configured max_number_of_objects={max_allowed}. "
            "This often indicates an unsuited dataset or imperfect segmentation parameters; "
            "adjust segmentation parameters and re-run segmentation before trusting traces."
        )
    elif max_allowed is None and max_count > 500:
        # Heuristic fallback when no cap is configured (a worm has ~100-200 neurons)
        problems.append(
            f"Too many objects identified (segmentation likely failed): found up to {max_count} "
            "objects per frame, which is implausibly high for a worm. "
            "This often indicates an unsuited dataset or imperfect segmentation parameters; "
            "adjust segmentation parameters and re-run segmentation before trusting traces."
        )

    return problems


def check_zarr_file_integrity(project_config: ModularProjectConfig, verbose=0):
    p = project_config.get_preprocessing_class()
    fnames = [p.get_path_to_preprocessed_data(red_not_green=True),
              p.get_path_to_preprocessed_data(red_not_green=False)]

    for fname in fnames:
        logging.info(f"Checking integrity of {fname}")
        z = zarr_reader_folder_or_zipstore(fname)

        for frame in tqdm(z, leave=False):
            tmp = frame.shape


def print_sacred_log(project_config: str) -> None:
    from sacred.observers import TinyDbReader
    project_config = ModularProjectConfig(project_config)

    reader = TinyDbReader(project_config.get_log_dir())
    results = reader.fetch_report(indices=-1)

    try:
        print(results[0])
    except KeyError:
        print("Key error in the log; this means a step is in progress or the log is corrupted")


def get_project_status(project_config: ModularProjectConfig, verbose=2):
    """
    Returns the index of the last step that was completed

    Parameters
    ----------
    project_config
    verbose

    Returns
    -------

    """
    opt = dict(project_config=project_config, training_data_required=False, raise_error=False)

    project_config.logger.info("Determining status of project...")
    i_step = 1
    for i_step in tqdm([1, 2, 3, 4, 5]):
        passed = check_all_needed_data_for_step(step_index=i_step, **opt)
        if not passed:
            if verbose >= 1:
                project_config.logger.info(f"==============================")
                project_config.logger.info(f"Next pipeline step required: {i_step-1}")
                project_config.logger.info(f"==============================")
            break
    else:
        if verbose >= 1:
            project_config.logger.info("All steps of project are complete; manual annotation can begin")

    # Return last completed step
    return i_step - 1
