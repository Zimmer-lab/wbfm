"""
A synthetic reference-segmentation project with tracklets (no cluster data, no StarDist).

Runs the real step-1 entry point (segment_video_using_reference) on a synthetic project, with only the image-processing
core (run_reference_segmentation) replaced by a stand-in that writes its usual outputs. Masks are static; some are left
out in a few volumes (LEFT_OUT), so their identity tracks split into several tracklets.
"""
from pathlib import Path

import numpy as np
import pytest

from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.utils.segmentation.util import utils_reference_segmentation as refseg

NUM_FRAMES = 30
WINDOW = 5
# Volumes where a mask is left out (ok == False), per 0-based mask index
LEFT_OUT = {0: [10, 11], 1: list(range(20, 25)), 5: [0, 1, 2]}

def _ok_matrix(n_t, n_masks):
    ok = np.ones((n_t, n_masks), dtype=bool)
    for m, ts in LEFT_OUT.items():
        if m < n_masks:
            ok[ts, m] = False
    return ok


def _fake_run_reference_segmentation(mask_vol, with_new_keys=True):
    """Stand-in for run_reference_segmentation: static masks (the synthetic neurons do not move), some left out."""
    from skimage.measure import regionprops

    def fake(video_fname, start, end, out_dir, n_total=None, masks_out_fname=None, tracks_out_fname=None, **kwargs):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        n_total = end if n_total is None else n_total
        n_t = end - start
        props = regionprops(mask_vol)
        labels = np.array([p.label for p in props])
        cents = np.array([p.centroid[1:] for p in props])
        starts = np.arange(0, n_t, WINDOW)
        rng = np.random.default_rng(1)
        mwq = rng.uniform(0.6, 1.0, (len(starts), len(labels))).astype(np.float32)
        nearest_w = np.clip(np.searchsorted(starts + (WINDOW - 1) / 2, np.arange(n_t)), 0, len(starts) - 1)
        shifts = np.zeros((n_t, len(labels), 2))
        ok = _ok_matrix(n_t, len(labels))
        twitch = np.zeros_like(ok)
        twitch[LEFT_OUT[0], 0] = True
        np.savez(out_dir / 'motion.npz', window_starts=starts, start=start, end=end)
        np.save(out_dir / 'masks_ref.npy', mask_vol)
        extra = dict(twitch=twitch, quality=mwq[nearest_w], window=WINDOW) if with_new_keys else {}
        np.savez(out_dir / 'mask_shifts.npz', labels=labels, centroids=cents, window_shifts=np.zeros((len(starts),
                 len(labels), 2)), window_quality=mwq, shifts=shifts, ok=ok, **extra)
        refseg.propagate_masks_to_zarr(mask_vol, shifts, ok, str(masks_out_fname), start, n_total, n_workers=2)
        df = refseg.tracks_from_propagation(mask_vol, labels, shifts, ok, mwq[nearest_w], start, n_total)
        df.to_hdf(tracks_out_fname, key='df_with_missing')
        return masks_out_fname

    return fake


def _run_step_1(sp, monkeypatch, with_new_keys=True):
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    prep_cfg = cfg.get_preprocessing_config()
    prep_cfg.config['bounding_boxes_fname'] = None  # Not part of the synthetic project
    prep_cfg.update_self_on_disk()
    seg_cfg = cfg.get_segmentation_config()
    seg_cfg.config['segmentation_type'] = 'reference_propagation'
    seg_cfg.config['reference_segmentation_params'] = dict(segment_volumes=None)   # one run (faked below)
    seg_cfg.update_self_on_disk()
    # Fresh project: no final tracks yet (step 1 sets the default path)
    track_cfg = cfg.get_tracking_config()
    Path(track_cfg.resolve_relative_path_from_config('final_3d_tracks_df')).unlink()
    track_cfg.config['final_3d_tracks_df'] = None
    track_cfg.update_self_on_disk()

    monkeypatch.setattr(refseg, 'run_reference_segmentation',
                        _fake_run_reference_segmentation(sp.masks[0], with_new_keys=with_new_keys))
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    refseg.segment_video_using_reference(cfg.get_preprocessing_config(), cfg.get_segmentation_config(), cfg)
    return cfg


def _load_like_gui(sp) -> ProjectData:
    """Same loading options as napari_trace_explorer_from_config with tracklets (the GUI's correction mode)"""
    initialization_kwargs = dict(use_custom_padded_dataframe=False, force_tracklets_to_be_sparse=True,
                                 set_up_tracklet_interactivity=True)
    return ProjectData.load_final_project_data(str(sp.project_config_fname), to_load_tracklets=True,
                                               to_load_interactivity=True, to_load_segmentation_metadata=True,
                                               to_load_frames=True, initialization_kwargs=initialization_kwargs,
                                               allow_hybrid_loading=True, verbose=0)


def make_reference_tracklet_project(parent_dir, with_step_4=True):
    """Synthetic single-channel project after reference step 1 (and step 4): tracklets, matches and final tracks."""
    monkeypatch = pytest.MonkeyPatch()
    try:
        sp = make_synthetic_project(parent_dir, single_channel=True, num_frames=NUM_FRAMES)
        _run_step_1(sp, monkeypatch)
    finally:
        monkeypatch.undo()
    if with_step_4:
        from wbfm.pipeline.traces import full_step_4_make_traces_from_config
        full_step_4_make_traces_from_config(ModularProjectConfig(str(sp.project_config_fname)))
    return sp
