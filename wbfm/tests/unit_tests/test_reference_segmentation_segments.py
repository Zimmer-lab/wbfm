"""Segment-wise reference segmentation: segments, linking by mask overlap, stitched label video / tracks / tracklets."""
import numpy as np
import pytest

from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import (
    link_masks, overlap_iou, run_reference_segmentation_in_segments, segment_bounds, segment_split_volumes)


def test_segment_bounds():
    assert segment_bounds(0, 1249, 300, 10) == [(0, 300, 0, 310), (300, 600, 300, 610), (600, 900, 600, 910),
                                                (900, 1249, 900, 1249)]
    # a remainder of at least half a segment is its own segment
    assert segment_bounds(0, 1050, 300, 10)[-1] == (900, 1050, 900, 1050)
    assert segment_bounds(0, 100, 300, 10) == [(0, 100, 0, 100)]


def test_overlap_iou_and_links():
    a = np.zeros((2, 1, 10, 10), np.uint16)
    b = np.zeros_like(a)
    a[:, 0, 0:4, 0:4] = 1
    a[:, 0, 6:10, 6:10] = 2
    b[:, 0, 0:4, 1:5] = 7       # mask 1 moved by 1 px: IoU 12/20
    b[:, 0, 6:10, 0:3] = 8      # no overlap with anything
    la, lb, iou = overlap_iou(a, b, range(2))
    assert list(la) == [1, 2] and list(lb) == [7, 8]
    np.testing.assert_allclose(iou, [[12 / 20, 0], [0, 0]])
    assert link_masks(la, lb, iou, 0.3) == [(1, 7, 0.6)]


@pytest.fixture
def fake_stardist(monkeypatch):
    from scipy import ndimage
    from wbfm.utils.segmentation.util import utils_model, utils_pipeline
    monkeypatch.setattr(utils_pipeline, 'initialize_stardist_model', lambda *a, **k: None)
    monkeypatch.setattr(utils_model, 'segment_with_stardist_3d',
                        lambda vol, model: ndimage.label(vol > np.percentile(vol, 99.3))[0])
    monkeypatch.setattr(utils_pipeline, 'perform_post_processing_3d', lambda masks, *a, **k: masks)


def test_segments_end_to_end(tmp_path, fake_stardist):
    import zarr
    from wbfm.tests.unit_tests.test_reference_segmentation_z import _volumes
    from wbfm.utils.tracklets.utils_identity_tracklets import tracklets_from_identity_tracks
    vols = _volumes(n_t=40, jump_at=1000, activity=0.2)
    video = str(tmp_path / 'video.zarr')
    z = zarr.open(video, mode='w', shape=vols.shape, chunks=(1,) + vols.shape[1:], dtype=np.uint16)
    z[:] = vols.astype(np.uint16)
    out = tmp_path / 'refseg'
    masks_fname, tracks = run_reference_segmentation_in_segments(video, 0, 40, out, segment_volumes=20, overlap=4,
                                                                 n_workers=2)
    s = np.load(out / 'segments.npz')
    assert s['bounds'].tolist() == [[0, 20, 0, 24], [20, 40, 20, 40]]
    n0 = len(np.load(out / 'segment_00' / 'mask_shifts.npz')['labels'])
    links = s['links_01']
    # a static worm: (nearly) every mask of segment 1 is linked to one of segment 0
    assert len(links) >= 0.9 * n0 and np.median(links[:, 2]) > 0.8
    n_global = int(s['n_global'])
    names = sorted({c[0] for c in tracks.columns})
    assert len(names) == n_global
    # label video in global labels, the same labels as the tracks' raw_segmentation_id
    m = zarr.open(masks_fname, mode='r')
    for t in (5, 25):
        ids = set(np.unique(np.asarray(m[t]))) - {0}
        present = {int(tracks[n]['raw_segmentation_id'].iloc[t]) for n in names
                   if not np.isnan(tracks[n]['raw_segmentation_id'].iloc[t])}
        assert ids <= set(range(1, n_global + 1)) and present <= ids and len(present) >= 0.9 * len(ids)
    # tracklets: split at the segment boundary for every neuron
    splits = segment_split_volumes(out)
    assert set(splits) == set(names) and all(v == [20] for v in splits.values())
    _, g2t = tracklets_from_identity_tracks(tracks, split_before=splits)
    linked_names = [n for n in names if tracks[n]['z'].iloc[:20].notna().any() and tracks[n]['z'].iloc[20:].notna().any()]
    assert linked_names and all(len(g2t[n]) >= 2 for n in linked_names)


def test_segments_through_steps_1_and_4(tmp_path, fake_stardist):
    """The real step-1 entry point with segment_volumes set, then step 4 and loading like the GUI."""
    from pathlib import Path
    from wbfm.pipeline.traces import full_step_4_make_traces_from_config
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util import utils_reference_segmentation as refseg
    from wbfm.utils.tracklets.utils_identity_tracklets import tracks_from_tracklets_and_matches
    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=30)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    prep_cfg = cfg.get_preprocessing_config()
    prep_cfg.config['bounding_boxes_fname'] = None
    prep_cfg.update_self_on_disk()
    seg_cfg = cfg.get_segmentation_config()
    seg_cfg.config['segmentation_type'] = 'reference_propagation'
    seg_cfg.config['reference_segmentation_params'] = dict(segment_volumes=15, segment_overlap=3, n_workers=2,
                                                           tile_size=32, tile_stride=16, z_block=4)
    seg_cfg.update_self_on_disk()
    track_cfg = cfg.get_tracking_config()
    Path(track_cfg.resolve_relative_path_from_config('final_3d_tracks_df')).unlink()
    track_cfg.config['final_3d_tracks_df'] = None
    track_cfg.update_self_on_disk()
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    refseg.segment_video_using_reference(cfg.get_preprocessing_config(), cfg.get_segmentation_config(), cfg)
    full_step_4_make_traces_from_config(ModularProjectConfig(str(sp.project_config_fname)))

    refdir = Path(sp.project_dir) / '1-segmentation' / 'reference_segmentation'
    assert (refdir / 'segments.npz').exists() and (refdir / 'segment_01').exists()
    p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
    assert p.has_tracklets()
    tracks = p.final_tracks
    names = sorted({c[0] for c in tracks.columns})
    # final tracks = tracklets + matches; every neuron present on both sides of the boundary has >= 2 tracklets
    df_rebuilt = tracks_from_tracklets_and_matches(p.df_all_tracklets, p.global2tracklet)
    pd_cols = df_rebuilt.columns
    import pandas as pd
    pd.testing.assert_frame_equal(df_rebuilt, tracks[pd_cols], check_names=False)
    both = [n for n in names if tracks[n]['z'].iloc[:15].notna().any() and tracks[n]['z'].iloc[15:].notna().any()]
    assert both and all(len(p.global2tracklet[n]) >= 2 for n in both)
    # traces exist for the stitched neurons
    tr = p.red_traces.xs('intensity_image', axis=1, level=1)
    assert set(both) <= set(tr.columns) and tr[both].notna().mean().mean() > 0.5


def test_gated_masks_are_still_linked(tmp_path):
    """Masks left out by the quality gate in the overlap volumes are linked by their propagated positions."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import ungated_masks
    shape = (4, 20, 20)
    m = np.zeros(shape, np.uint16)
    m[1:3, 2:6, 2:6] = 1
    m[1:3, 10:14, 10:14] = 2
    for name, t0, shift in [('a', 0, 0.0), ('b', 8, 1.0)]:
        d = tmp_path / name
        d.mkdir()
        np.save(d / 'masks_ref.npy', m)
        np.savez(d / 'motion.npz', start=t0)
        n_t = 12
        sh = np.zeros((n_t, 2, 2))
        sh[..., 1] = shift
        ok = np.zeros((n_t, 2), bool)   # gated everywhere: absent from the label videos
        np.savez(d / 'mask_shifts.npz', shifts=sh, labels=np.array([1, 2]), ok=ok, shifts_z=np.zeros((n_t, 2)))
    shared = range(8, 12)
    la, lb, iou = overlap_iou(ungated_masks(tmp_path / 'a', shared, shape), ungated_masks(tmp_path / 'b', shared, shape),
                              shared)
    assert [(a, b) for a, b, _ in link_masks(la, lb, iou, 0.3)] == [(1, 1), (2, 2)]


def test_stitch_ranges_and_link_volumes():
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import link_volume_subset, stitch_ranges
    b = segment_bounds(0, 1249, 300, 10)
    assert stitch_ranges(b) == [(0, 300), (300, 600), (600, 900), (900, 1249)]
    # runs of 300 every 150, middle-anchored: switch half-way between the run middles
    b = segment_bounds(0, 1249, 150, 150)
    assert b[0] == (0, 150, 0, 300) and b[1] == (150, 300, 150, 450) and b[-1] == (1050, 1249, 1050, 1249)
    r = stitch_ranges(b, 'middle')
    assert r[0] == (0, 225) and r[1] == (225, 375) and r[-1][1] == 1249
    assert all(a1 == b0 for (_, a1), (b0, _) in zip(r[:-1], r[1:]))
    for (ca, cb), (_, _, ra, rb) in zip(r, b):
        assert ra <= ca < cb <= rb
    assert link_volume_subset(range(10), 30) == list(range(10))
    v = link_volume_subset(range(150, 300), 30)
    assert len(v) == 30 and v[0] == 150 and v[-1] == 299
    assert link_volume_subset(range(5), None) == list(range(5))


def test_middle_anchored_overlapping_segments(tmp_path, fake_stardist):
    import zarr
    from wbfm.tests.unit_tests.test_reference_segmentation_z import _volumes
    vols = _volumes(n_t=40, jump_at=1000, activity=0.2)
    video = str(tmp_path / 'video.zarr')
    z = zarr.open(video, mode='w', shape=vols.shape, chunks=(1,) + vols.shape[1:], dtype=np.uint16)
    z[:] = vols.astype(np.uint16)
    out = tmp_path / 'refseg'
    masks_fname, tracks = run_reference_segmentation_in_segments(
        video, 0, 40, out, segment_volumes=10, overlap=10, n_workers=2, motion_model='flow', anchor='middle',
        link_volumes=4, flow_slabs=0)
    s = np.load(out / 'segments.npz')
    assert s['bounds'].tolist() == [[0, 10, 0, 20], [10, 20, 10, 30], [20, 30, 20, 40], [30, 40, 30, 40]]
    assert s['ranges'].tolist() == [[0, 15], [15, 25], [25, 32], [32, 40]] and str(s['anchor']) == 'middle'
    n0 = len(np.load(out / 'segment_00' / 'mask_shifts.npz')['labels'])
    for k in (1, 2, 3):
        assert len(s[f'links_{k:02d}']) >= 0.9 * n0
    assert segment_split_volumes(out) and all(v == [15, 25, 32] for v in segment_split_volumes(out).values())
    # every volume of the stitched label video holds masks (from the run whose middle is nearest)
    m = zarr.open(masks_fname, mode='r')
    assert all(len(np.unique(np.asarray(m[t]))) > 0.8 * n0 for t in (0, 14, 15, 24, 25, 31, 32, 39))
