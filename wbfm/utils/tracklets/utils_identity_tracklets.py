"""
Tracklets and tracklet matches (global2tracklet) from final tracks whose identities are already fixed, e.g. the
mask propagation of `segmentation_type: reference_propagation` (see utils_reference_segmentation.py), where steps 2
and 3 are skipped.

Each neuron's track is cut into tracklets at every gap (volumes where the neuron is NaN, i.e. where the mask was left
out: twitches or a poor local match), and every tracklet is matched to its neuron. Rebuilding final tracks from the
tracklets and matches gives back the input tracks exactly (see `tracks_from_tracklets_and_matches`), so the usual
tracklet machinery (trace explorer GUI, manual corrections, 3b+update_after_manual_annotation.py) works on such
projects.

Files (the "automatic" slots that ProjectData reads; manual corrections are saved elsewhere and take precedence):
    training config `df_3d_tracklets` (default 2-training_data/all_tracklets.pickle): sparse tracklet DataFrame
    tracking config `global2tracklet_matches_fname` (default 3-tracking/global2tracklet.pickle): dict
        neuron name -> list of tracklet names
"""
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from wbfm.utils.external.utils_neuron_names import int2name_tracklet
from wbfm.utils.general.high_performance_pandas import get_names_from_df
from wbfm.utils.tracklets.training_data_from_tracklets import tracklet_dataframe_column_names

DEFAULT_IDENTITY_TRACKS_FNAME = '3-tracking/postprocessing/combined_3d_tracks.h5'
DEFAULT_TRACKLETS_FNAME = '2-training_data/all_tracklets.pickle'
DEFAULT_GLOBAL2TRACKLET_FNAME = '3-tracking/global2tracklet.pickle'


def _runs_of_true(mask: np.ndarray) -> List[Tuple[int, int]]:
    """[start, end) positions of every run of consecutive True values."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _metadata_lookup(segmentation_metadata, t) -> Tuple[dict, Optional[pd.Series]]:
    """For volume t: mask label -> position in the metadata table (raw_neuron_ind_in_list), and the brightnesses."""
    if segmentation_metadata is None:
        return {}, None
    md = getattr(segmentation_metadata, 'segmentation_metadata', segmentation_metadata)
    try:
        df_t = md[t]
    except (KeyError, IndexError):
        return {}, None
    if df_t is None or len(df_t) == 0:
        return {}, None
    return {int(lab): i for i, lab in enumerate(df_t.index)}, df_t['total_brightness']


def tracklets_from_identity_tracks(df_tracks: pd.DataFrame, segmentation_metadata=None,
                                   split_before: Optional[Dict[str, List[int]]] = None
                                   ) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """
    One tracklet per run of consecutive volumes in which a neuron is present (non-NaN z), matched to that neuron.
    split_before: neuron name -> positions (in df_tracks' rows) where a new tracklet starts even if the neuron is
        present on both sides (e.g. where its identity is uncertain); the tracklets are still matched to the neuron.

    Parameters
    ----------
    df_tracks: final tracks, columns (neuron_XXX, [z, x, y, likelihood, raw_segmentation_id, volume]), index = volumes
    segmentation_metadata: DetectedNeurons (or its dict of per-volume DataFrames), used for the tracklet columns
        raw_neuron_ind_in_list and brightness_red. These are NaN where the mask label is not in the metadata of that
        volume (the propagated mask was completely covered by a neighbour or left the field of view), or everywhere if
        no metadata is given.

    Returns
    -------
    df_tracklets: sparse DataFrame in the format of step 2 (columns (tracklet_XXXXXXX, tracklet_dataframe_column_names),
        same index as df_tracks). z, x, y, likelihood, raw_segmentation_id and volume are copied from the tracks.
    global2tracklet: neuron name -> list of its tracklet names (in time order); every neuron is a key, also if it has
        no tracklet.
    """
    column_names = tracklet_dataframe_column_names()
    neuron_names = get_names_from_df(df_tracks)
    index = df_tracks.index
    n_t = len(index)

    lookups = {}

    def lookup(t):
        if t not in lookups:
            lookups[t] = _metadata_lookup(segmentation_metadata, t)
        return lookups[t]

    data = {}
    global2tracklet = {}
    i_tracklet = 0
    for neuron in neuron_names:
        df_neuron = df_tracks[neuron]
        global2tracklet[neuron] = []
        valid = df_neuron['z'].notna().to_numpy()
        runs = _runs_of_true(valid)
        if split_before and split_before.get(neuron):
            cuts = sorted(set(int(c) for c in split_before[neuron]))
            runs = [(a, b) for start, end in runs
                    for a, b in zip([start] + [c for c in cuts if start < c < end],
                                    [c for c in cuts if start < c < end] + [end])]
        for start, end in runs:
            name = int2name_tracklet(i_tracklet)
            i_tracklet += 1
            global2tracklet[neuron].append(name)
            values = {c: df_neuron[c].to_numpy(dtype=float)[start:end] for c in df_neuron.columns
                      if c in column_names}
            seg_ids = values['raw_segmentation_id']
            ind_in_list = np.full(end - start, np.nan)
            brightness = np.full(end - start, np.nan)
            for k, (t, seg_id) in enumerate(zip(index[start:end], seg_ids)):
                label_to_i, bright = lookup(t)
                i = label_to_i.get(int(seg_id), None) if not np.isnan(seg_id) else None
                if i is not None:
                    ind_in_list[k] = i
                    brightness[k] = float(bright.iat[i])
            values['raw_neuron_ind_in_list'] = ind_in_list
            values['brightness_red'] = brightness
            for c in column_names:
                full = np.full(n_t, np.nan)
                if c in values:
                    full[start:end] = values[c]
                data[(name, c)] = pd.arrays.SparseArray(full, fill_value=np.nan)

    df_tracklets = pd.DataFrame(data, index=index)
    df_tracklets.columns = pd.MultiIndex.from_tuples(df_tracklets.columns, names=['bodyparts', 'coords'])
    return df_tracklets, global2tracklet


def tracks_from_tracklets_and_matches(df_tracklets: pd.DataFrame, global2tracklet: Dict[str, List[str]],
                                      coords: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Final tracks from tracklets and their matches: per neuron, the union of its tracklets (dense; neurons in sorted
    order). This is what the tracklet -> track combination of step 3b does, without its matching and bookkeeping;
    used to check that tracklets and matches are consistent with the tracks they were made from.

    coords: which tracklet columns to keep (default: those of combined_3d_tracks.h5)
    """
    if coords is None:
        coords = ['z', 'x', 'y', 'likelihood', 'raw_segmentation_id', 'volume']
    cols, data = [], []
    for neuron in sorted(global2tracklet.keys()):
        combined = pd.DataFrame(np.nan, index=df_tracklets.index, columns=coords)
        for name in global2tracklet[neuron]:
            tracklet = df_tracklets[name][coords]
            if hasattr(tracklet, 'sparse'):
                tracklet = tracklet.sparse.to_dense()
            combined = combined.combine_first(tracklet)[coords]
        for c in coords:
            cols.append((neuron, c))
            data.append(combined[c].to_numpy(dtype=float))
    return pd.DataFrame(np.column_stack(data) if data else None, index=df_tracklets.index,
                        columns=pd.MultiIndex.from_tuples(cols, names=[None, 'coords']))


def reference_tracking_outputs(project_cfg):
    """All automatic paths needed by the workflow, and the subset step 1 may write."""
    from wbfm.utils.segmentation.util.utils_paths import project_owns_path
    tracking, training = project_cfg.get_tracking_config(), project_cfg.get_training_config()
    products = [(tracking, DEFAULT_IDENTITY_TRACKS_FNAME), (training, DEFAULT_TRACKLETS_FNAME),
                (tracking, DEFAULT_GLOBAL2TRACKLET_FNAME)]
    paths = [cfg.resolve_relative_path(name) for cfg, name in products]
    owned = [path for (cfg, _), path in zip(products, paths)
             if project_owns_path(project_cfg.project_dir, cfg.absolute_self_path)
             and project_owns_path(project_cfg.project_dir, path)]
    return paths, owned


def select_automatic_output_if_unset(cfg, key, automatic_path, labels_source=None):
    """
    Keep the saved project selection, including versioned files produced by manual correction; otherwise select the
    automatic output. A kept selection is never switched or deleted, but it refers to the global neuron labels of the
    step-1 output it was made from, and a rerun of step 1 numbers the neurons anew. So a WARNING names the kept file
    if it is older than labels_source (the step-1 output whose labels the automatic file has; default: the automatic
    file itself, just written), and INFO otherwise.
    """
    active = cfg.resolve_relative_path_from_config(key)
    automatic = cfg.resolve_relative_path(automatic_path)
    if active and active != automatic and Path(active).exists():
        source = Path(labels_source) if labels_source is not None else Path(automatic)
        if source.exists() and Path(active).stat().st_mtime < source.stat().st_mtime:
            cfg.logger.warning(f"Keeping the selected {key} {active}, which predates the current step-1 output "
                               f"{source}: step 1 renumbers the global neuron labels on every run, so the labels in "
                               f"{active} probably no longer match the segmentation and traces. Redo the curation on "
                               f"the new output, or select the automatic output by setting {key}: {automatic_path}")
        else:
            cfg.logger.info(f"Keeping selected {key} at {active}; automatic output is {automatic_path}")
        return
    if cfg.config.get(key) != automatic_path:
        cfg.config[key] = automatic_path
        cfg.update_self_on_disk()


def save_tracklets_and_matches_using_config(project_cfg, df_tracklets: pd.DataFrame,
                                            global2tracklet: Dict[str, List[str]], outputs=None) -> Tuple[str, str]:
    """
    Write tracklets and matches to the automatic slots the project loader reads (training config `df_3d_tracklets`,
    tracking config `global2tracklet_matches_fname`). Refresh the standard automatic files while preserving an
    existing selection of versioned tracks or matches. Separate manual-correction slots take precedence on load.

    If outputs is supplied, refresh only the declared paths. Borrowed tracking products remain inputs.
    Returns the absolute filenames (tracklets, matches).
    """
    train_cfg = project_cfg.get_training_config()
    track_cfg = project_cfg.get_tracking_config()

    labels_source = track_cfg.resolve_relative_path(DEFAULT_IDENTITY_TRACKS_FNAME)
    tracklets_fname = train_cfg.resolve_relative_path(DEFAULT_TRACKLETS_FNAME)
    matches_fname = track_cfg.resolve_relative_path(DEFAULT_GLOBAL2TRACKLET_FNAME)
    if outputs is None or tracklets_fname in outputs:
        train_cfg.pickle_data_in_local_project(df_tracklets, DEFAULT_TRACKLETS_FNAME, custom_writer=pd.to_pickle)
        select_automatic_output_if_unset(train_cfg, 'df_3d_tracklets', DEFAULT_TRACKLETS_FNAME, labels_source)
    if outputs is None or matches_fname in outputs:
        track_cfg.pickle_data_in_local_project(global2tracklet, DEFAULT_GLOBAL2TRACKLET_FNAME)
        select_automatic_output_if_unset(track_cfg, 'global2tracklet_matches_fname', DEFAULT_GLOBAL2TRACKLET_FNAME,
                                         labels_source)

    for key in ['manual_correction_tracklets_df_fname', 'manual_correction_global2tracklet_fname',
                'wiggle_split_tracklets_df_fname']:
        fname = track_cfg.resolve_relative_path_from_config(key)
        if fname is not None and Path(fname).exists():
            logging.warning(f"{key} exists ({fname}) and takes precedence over the tracklets / matches just written")
    num_tracklets = sum(len(v) for v in global2tracklet.values())
    project_cfg.logger.info(f"Built {num_tracklets} tracklets for {len(global2tracklet)} neurons; "
                            f"tracking outputs: {list(outputs) if outputs is not None else [tracklets_fname, matches_fname]}")
    return tracklets_fname, matches_fname
