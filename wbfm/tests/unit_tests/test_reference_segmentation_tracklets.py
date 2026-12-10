"""
Tracklets + matches for `segmentation_type: reference_propagation` projects (no cluster data, no StarDist).

The end-to-end test runs the real step-1 entry point (segment_video_using_reference) on a synthetic project, with only
the image-processing core (run_reference_segmentation) replaced by a stand-in that writes its usual outputs, then
loads the tracklets with ProjectData, uses the GUI's annotator backend to correct them, and propagates the corrections
with the same functions as 3b+update_after_manual_annotation.py and step 4.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import zarr

from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.utils.segmentation.util import utils_reference_segmentation as refseg
from wbfm.utils.tracklets.utils_identity_tracklets import tracklets_from_identity_tracks, \
    tracks_from_tracklets_and_matches

NUM_FRAMES = 30
WINDOW = 5
# Volumes where a mask is left out (ok == False), per 0-based mask index
LEFT_OUT = {0: [10, 11], 1: list(range(20, 25)), 5: [0, 1, 2]}
TRACK_COLS = ['z', 'x', 'y', 'likelihood', 'raw_segmentation_id', 'volume']


##
## Unit tests on hand-made tracks
##

def _hand_made_tracks():
    n_t = 8
    cols, data = [], []
    present = {'neuron_001': np.ones(n_t, bool),
               'neuron_002': np.array([1, 1, 0, 1, 1, 0, 0, 1], bool),
               'neuron_003': np.zeros(n_t, bool)}
    for i, (name, p) in enumerate(present.items()):
        values = dict(z=np.full(n_t, 1.0 + i), x=np.arange(n_t) + 10.0 * i, y=np.full(n_t, 5.0),
                      likelihood=np.linspace(0.5, 1, n_t), raw_segmentation_id=np.full(n_t, i + 1.0),
                      volume=np.full(n_t, 100.0))
        for c in TRACK_COLS:
            cols.append((name, c))
            data.append(np.where(p, values[c], np.nan))
    return pd.DataFrame(np.array(data).T, columns=pd.MultiIndex.from_tuples(cols, names=[None, 'coords']))


def _hand_made_metadata(n_t=8):
    # Label 2 is missing at t=4 (e.g. completely covered by a neighbouring mask); label order differs from 1, 2, 3
    md = {}
    for t in range(n_t):
        labels = [3, 1] if t == 4 else [3, 2, 1]
        md[t] = pd.DataFrame({'total_brightness': [1000.0 * lab + t for lab in labels]}, index=labels)
    return md


def test_tracklets_split_at_gaps_and_match_their_neuron():
    df_tracks = _hand_made_tracks()
    df_tracklets, g2t = tracklets_from_identity_tracks(df_tracks, _hand_made_metadata())

    assert set(g2t.keys()) == {'neuron_001', 'neuron_002', 'neuron_003'}
    assert g2t['neuron_003'] == []
    assert len(g2t['neuron_001']) == 1
    assert len(g2t['neuron_002']) == 3  # [0, 2), [3, 5), [7, 8)
    all_names = [n for v in g2t.values() for n in v]
    assert len(set(all_names)) == len(all_names)
    assert all(n.startswith('tracklet_') for n in all_names)

    # Step-2 format: sparse, all tracklet columns, same index
    assert set(df_tracklets.columns.get_level_values(1)) == {
        'z', 'x', 'y', 'likelihood', 'raw_neuron_ind_in_list', 'raw_segmentation_id', 'brightness_red', 'volume'}
    assert all(isinstance(dt, pd.SparseDtype) for dt in df_tracklets.dtypes)
    assert df_tracklets.index.equals(df_tracks.index)
    # Tracklets are contiguous runs
    spans = [tuple(np.flatnonzero(df_tracklets[n]['z'].notna().to_numpy())[[0, -1]]) for n in g2t['neuron_002']]
    assert spans == [(0, 1), (3, 4), (7, 7)]

    # Metadata columns: position of the label in that volume's metadata, and its brightness
    t1 = df_tracklets[g2t['neuron_001'][0]].sparse.to_dense()
    np.testing.assert_array_equal(t1['raw_neuron_ind_in_list'], [2, 2, 2, 2, 1, 2, 2, 2])
    np.testing.assert_array_equal(t1['brightness_red'], 1000 + np.arange(8))
    t2 = df_tracklets[g2t['neuron_002'][1]].sparse.to_dense()
    assert t2.loc[3, 'raw_neuron_ind_in_list'] == 1
    assert np.isnan(t2.loc[4, 'raw_neuron_ind_in_list']) and np.isnan(t2.loc[4, 'brightness_red'])
    assert t2.loc[4, 'raw_segmentation_id'] == 2  # Kept: the tracks are reproduced exactly

    # Tracks rebuilt from tracklets + matches equal the input
    df_rebuilt = tracks_from_tracklets_and_matches(df_tracklets, g2t)
    pd.testing.assert_frame_equal(df_rebuilt, df_tracks[df_rebuilt.columns], check_names=False)


def test_kept_label_without_axial_estimate_uses_its_reference_plane(tmp_path):
    masks = np.zeros((3, 4, 4), np.uint16)
    masks[1:, 1:3, 1:3] = 1
    # Saved runs can lack a local axial estimate for an otherwise valid lateral placement.
    np.save(tmp_path / 'masks_ref.npy', masks)
    np.savez(tmp_path / 'motion.npz', start=0)
    np.savez(tmp_path / 'mask_shifts.npz', labels=[1], ok=[[True]], quality=[[1.]],
             shifts=np.zeros((1, 1, 2)), shifts_z=[[np.nan]])
    tracks = refseg.identity_tracks_from_saved_outputs(tmp_path)
    assert tracks.loc[0, ('neuron_001', 'raw_segmentation_id')] == 1
    assert tracks.loc[0, ('neuron_001', 'z')] == np.where(masks == 1)[0].mean()


def test_tracklets_without_metadata():
    df_tracks = _hand_made_tracks()
    df_tracklets, g2t = tracklets_from_identity_tracks(df_tracks)
    assert df_tracklets.xs('raw_neuron_ind_in_list', axis=1, level=1).sparse.to_dense().isna().all().all()
    pd.testing.assert_frame_equal(tracks_from_tracklets_and_matches(df_tracklets, g2t), df_tracks, check_names=False)


##
## Synthetic project; step 1 with a stand-in for the image processing
##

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


def _run_update_after_manual_annotation(sp, make_paper_traces=True):
    """The steps of wbfm/scripts/postprocessing/3b+update_after_manual_annotation.py"""
    from wbfm.pipeline.traces import full_step_4_make_traces_from_config
    from wbfm.pipeline.tracking import match_tracks_and_tracklets_using_config
    from wbfm.pipeline.tracklets import consolidate_tracklets_using_config
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    track_config = cfg.get_tracking_config()
    track_config.config['final_3d_postprocessing']['only_use_previous_matches'] = True
    track_config.update_self_on_disk()
    match_tracks_and_tracklets_using_config(cfg)
    z_threshold = cfg.get_training_config().config['pairwise_matching_params']['z_threshold']
    consolidate_tracklets_using_config(cfg, z_threshold=z_threshold)
    full_step_4_make_traces_from_config(cfg, after_curation=True, make_paper_traces=make_paper_traces)


def _raw_traces(project_data):
    return project_data.red_traces.xs('intensity_image', axis=1, level=1)


@pytest.fixture(scope='module')
def refseg_project(tmp_path_factory):
    monkeypatch = pytest.MonkeyPatch()
    try:
        sp = make_synthetic_project(tmp_path_factory.mktemp('refseg'), single_channel=True, num_frames=NUM_FRAMES)
        _run_step_1(sp, monkeypatch)
    finally:
        monkeypatch.undo()
    from wbfm.pipeline.traces import full_step_4_make_traces_from_config
    full_step_4_make_traces_from_config(ModularProjectConfig(str(sp.project_config_fname)))
    return sp


def test_step_1_writes_tracklets_and_matches(refseg_project):
    sp = refseg_project
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    train_cfg, track_cfg = cfg.get_training_config(), cfg.get_tracking_config()
    assert train_cfg.config['df_3d_tracklets'] == '2-training_data/all_tracklets.pickle'
    assert track_cfg.config['global2tracklet_matches_fname'] == '3-tracking/global2tracklet.pickle'
    assert track_cfg.config['final_3d_tracks_df'] == '3-tracking/postprocessing/combined_3d_tracks.h5'
    assert Path(train_cfg.resolve_relative_path_from_config('df_3d_tracklets')).exists()
    assert Path(track_cfg.resolve_relative_path_from_config('global2tracklet_matches_fname')).exists()

    ms = np.load(Path(sp.project_dir) / '1-segmentation' / 'reference_segmentation' / 'mask_shifts.npz')
    assert {'ok', 'twitch', 'quality', 'window'}.issubset(ms.files)

    p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
    assert p.has_tracklets()
    g2t = p.global2tracklet
    assert sorted(g2t.keys()) == sp.neuron_names
    # One tracklet per neuron, plus one per gap in the middle of the recording
    num_expected = {n: 1 for n in sp.neuron_names}
    num_expected['neuron_001'] = 2
    num_expected['neuron_002'] = 2
    assert {k: len(v) for k, v in g2t.items()} == num_expected
    # Final tracks rebuilt from tracklets + matches equal the step-1 final tracks
    df_rebuilt = tracks_from_tracklets_and_matches(p.df_all_tracklets, g2t)
    pd.testing.assert_frame_equal(df_rebuilt, p.final_tracks[df_rebuilt.columns], check_names=False)
    # ... and the tracks are absent exactly where the masks are left out
    ok = _ok_matrix(NUM_FRAMES, len(sp.neuron_names))
    np.testing.assert_array_equal(p.final_tracks.xs('z', axis=1, level=1)[sp.neuron_names].notna().to_numpy(), ok)


@pytest.mark.parametrize('with_new_keys', [True, False])
def test_regenerate_from_saved_step_1_outputs(tmp_path, monkeypatch, with_new_keys):
    """Finished projects: tracklets from the saved step-1 outputs (also mask_shifts.npz without the new keys)"""
    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=NUM_FRAMES)
    cfg = _run_step_1(sp, monkeypatch, with_new_keys=with_new_keys)
    track_cfg = cfg.get_tracking_config()
    df_step_1 = pd.read_hdf(track_cfg.resolve_relative_path_from_config('final_3d_tracks_df'))
    tracklets_fname = Path(cfg.get_training_config().resolve_relative_path_from_config('df_3d_tracklets'))
    matches_fname = Path(track_cfg.resolve_relative_path_from_config('global2tracklet_matches_fname'))
    df_tracklets_step_1 = pd.read_pickle(tracklets_fname)
    with open(matches_fname, 'rb') as f:
        g2t_step_1 = pickle.load(f)
    tracklets_fname.unlink()
    matches_fname.unlink()

    df_rebuilt = refseg.identity_tracks_from_saved_outputs(refseg.reference_segmentation_dir(
        cfg.get_segmentation_config()))
    pd.testing.assert_frame_equal(df_rebuilt, df_step_1)
    assert refseg._compare_with_final_tracks(cfg, df_rebuilt)

    refseg.write_reference_tracklets_using_config(ModularProjectConfig(str(sp.project_config_fname)))
    pd.testing.assert_frame_equal(pd.read_pickle(tracklets_fname), df_tracklets_step_1)
    with open(matches_fname, 'rb') as f:
        assert pickle.load(f) == g2t_step_1


def test_traces_from_propagated_masks(refseg_project):
    sp = refseg_project
    p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
    traces = _raw_traces(p)[sp.neuron_names]
    ok = _ok_matrix(NUM_FRAMES, len(sp.neuron_names))
    np.testing.assert_array_equal(traces.notna().to_numpy(), ok)
    # Signal follows the synthetic activity
    expected = sp.activity.to_numpy() * sp.bleach[:, None]
    for i, name in enumerate(sp.neuron_names):
        valid = ok[:, i]
        assert np.corrcoef(traces[name].to_numpy()[valid], expected[valid, i])[0, 1] > 0.99


def test_gui_backend_and_corrections_flow_to_traces(refseg_project):
    sp = refseg_project
    p = _load_like_gui(sp)
    p.check_data_desyncing(raise_error=True)  # Done by the GUI on start-up with tracklets
    traces_before = _raw_traces(p).copy()
    seg_ids_before = p.final_tracks.xs('raw_segmentation_id', axis=1, level=1).copy()

    ann = p.tracklet_annotator
    assert ann.gt_mismatches is None  # No frame pairs for reference segmentation
    tracklet_obj = ann.df_tracklet_obj
    assert tracklet_obj.interactive_mode
    # Clicking a mask in the GUI finds its tracklet via (time, label)
    for t in [0, 12, 29]:
        name = tracklet_obj.get_tracklet_from_segmentation_index(t, 3)
        assert name in ann.combined_global2tracklet_dict['neuron_003']
    assert tracklet_obj.get_tracklet_from_segmentation_index(10, 1) is None  # neuron_001 left out (twitch)

    # Correction 1: swap neuron_003 and neuron_004 from t=15 on (split both tracklets, reassign the right halves)
    t_swap = 15
    right_halves = {}
    for neuron in ['neuron_003', 'neuron_004']:
        ann.current_neuron = neuron
        ann.set_current_tracklet(ann.get_tracklet_attached_at_time(t_swap, neuron))
        assert ann.split_current_tracklet(t_swap, set_right_half_to_current=True)
        right_halves[neuron] = ann.current_tracklet_name
        ann.clear_current_tracklet()
    for neuron, other in [('neuron_003', 'neuron_004'), ('neuron_004', 'neuron_003')]:
        ann.current_neuron = neuron
        ann.set_current_tracklet(right_halves[other])
        assert ann.is_current_tracklet_confict_free
        assert ann.save_current_tracklet_to_current_neuron() == right_halves[other]
    # Correction 2: remove neuron_005 from t=20 on (split, the right half stays unmatched)
    t_cut = 20
    ann.current_neuron = 'neuron_005'
    ann.set_current_tracklet(ann.get_tracklet_attached_at_time(t_cut, 'neuron_005'))
    assert ann.split_current_tracklet(t_cut, set_right_half_to_current=True)
    ann.clear_tracklet_and_neuron()
    # Correction 3: remove a whole tracklet (neuron_001 after its twitch)
    ann.current_neuron = 'neuron_001'
    late = ann.get_tracklet_attached_at_time(25, 'neuron_001')
    assert ann.remove_tracklet_from_neuron(late, 'neuron_001')
    ann.clear_tracklet_and_neuron()

    # Save through the normal mechanism (the GUI's save button)
    assert ann.save_manual_matches_to_disk()
    track_cfg = ModularProjectConfig(str(sp.project_config_fname)).get_tracking_config()
    assert Path(track_cfg.resolve_relative_path_from_config('manual_correction_global2tracklet_fname')).exists()
    assert Path(track_cfg.resolve_relative_path_from_config('manual_correction_tracklets_df_fname')).exists()

    # Reloading picks up the manual corrections
    p2 = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
    assert right_halves['neuron_004'] in p2.global2tracklet['neuron_003']

    # Propagate to final tracks and traces as for tracked projects
    _run_update_after_manual_annotation(sp)
    p3 = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
    assert p3.final_tracks_fname != str(Path(sp.project_dir) / '3-tracking/postprocessing/combined_3d_tracks.h5')
    seg_ids = p3.final_tracks.xs('raw_segmentation_id', axis=1, level=1)
    traces = _raw_traces(p3)
    late_t = traces.index >= t_swap
    # Swapped identities
    np.testing.assert_array_equal(seg_ids.loc[late_t, 'neuron_003'], 4)
    np.testing.assert_array_equal(seg_ids.loc[~late_t, 'neuron_003'], 3)
    pd.testing.assert_series_equal(traces.loc[late_t, 'neuron_003'], traces_before.loc[late_t, 'neuron_004'],
                                   check_names=False)
    pd.testing.assert_series_equal(traces.loc[late_t, 'neuron_004'], traces_before.loc[late_t, 'neuron_003'],
                                   check_names=False)
    pd.testing.assert_series_equal(traces.loc[~late_t, 'neuron_003'], traces_before.loc[~late_t, 'neuron_003'],
                                   check_names=False)
    # Removed parts
    assert seg_ids.loc[traces.index >= t_cut, 'neuron_005'].isna().all()
    assert traces.loc[traces.index >= t_cut, 'neuron_005'].isna().all()
    pd.testing.assert_series_equal(traces.loc[traces.index < t_cut, 'neuron_005'],
                                   traces_before.loc[traces.index < t_cut, 'neuron_005'], check_names=False)
    assert traces.loc[traces.index >= 12, 'neuron_001'].isna().all()
    # Untouched neurons
    for name in ['neuron_002', 'neuron_006']:
        pd.testing.assert_series_equal(traces[name], traces_before[name])
        pd.testing.assert_series_equal(seg_ids[name], seg_ids_before[name])


def test_tracklets_split_before():
    import pandas as pd
    from wbfm.utils.tracklets.utils_identity_tracklets import tracklets_from_identity_tracks
    n = 12
    cols = pd.MultiIndex.from_product([['neuron_001', 'neuron_002'],
                                       ['z', 'x', 'y', 'likelihood', 'raw_segmentation_id', 'volume']])
    df = pd.DataFrame(1.0, index=np.arange(n), columns=cols)
    df.loc[5, 'neuron_002'] = np.nan   # absent in volume 5
    tr, g2t = tracklets_from_identity_tracks(df, split_before={'neuron_001': [4, 8], 'neuron_002': [5, 9]})
    assert len(g2t['neuron_001']) == 3 and len(g2t['neuron_002']) == 3   # 0-3, 4-7, 8-11 / 0-4, 6-8, 9-11
    runs = [tuple(np.flatnonzero(tr[t]['z'].notna().to_numpy())[[0, -1]]) for t in g2t['neuron_002']]
    assert runs == [(0, 4), (6, 8), (9, 11)]


def test_step1_rerun_preserves_selected_corrections(tmp_path, monkeypatch):
    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=NUM_FRAMES)
    cfg = _run_step_1(sp, monkeypatch)
    track_cfg = cfg.get_tracking_config()
    train_cfg = cfg.get_training_config()
    edited = []
    for owner, key in [(track_cfg, 'final_3d_tracks_df'), (track_cfg, 'global2tracklet_matches_fname'),
                       (train_cfg, 'df_3d_tracklets')]:
        auto = Path(owner.resolve_relative_path_from_config(key))
        versioned = auto.with_name(auto.stem + '-v2' + auto.suffix)
        # Keep valid data: project loading consults these paths during step 1.
        if key == 'final_3d_tracks_df':
            pd.read_hdf(auto).iloc[::-1].to_hdf(versioned, key='df_with_missing')
        else:
            pd.to_pickle(pd.read_pickle(auto), versioned, protocol=2)
        owner.config[key] = str(owner.unresolve_absolute_path(versioned))
        owner.update_self_on_disk()
        edited.append((key, auto, versioned, versioned.read_bytes()))
        auto.unlink()
    seg_cfg = cfg.get_segmentation_config()
    finished_zip = Path(seg_cfg.resolve_relative_path_from_config('output_masks'))
    assert finished_zip.name == 'masks.zarr.zip'
    refseg.segment_video_using_reference(cfg.get_preprocessing_config(), seg_cfg, cfg)
    for key, auto, versioned, saved in edited:
        owner = cfg.get_training_config() if key == 'df_3d_tracklets' else cfg.get_tracking_config()
        assert versioned.read_bytes() == saved, key
        assert Path(owner.resolve_relative_path_from_config(key)) == versioned
        assert auto.exists(), key


@pytest.fixture
def direct_reference_project(tmp_path, monkeypatch):
    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=NUM_FRAMES)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    seg = cfg.get_segmentation_config()
    seg.config.update(segmentation_type='reference_propagation',
                      reference_segmentation_params=dict(segment_volumes=None))
    seg.update_self_on_disk()
    monkeypatch.setattr(refseg, 'run_reference_segmentation', _fake_run_reference_segmentation(sp.masks[0]))
    prep = cfg.get_preprocessing_config()
    prep.config['bounding_boxes_fname'] = None
    return cfg, seg, prep


@pytest.mark.parametrize('mode', ['reference_propagation', '2d', '3d'])
def test_direct_step1_refuses_borrowed_mask_zip(direct_reference_project, tmp_path, monkeypatch, mode):
    from wbfm.utils.segmentation.util import utils_pipeline as pipeline
    from wbfm.utils.external.utils_zarr import zip_raw_data_zarr
    cfg, seg, prep = direct_reference_project
    owner = make_synthetic_project(tmp_path, project_name='owner', num_frames=3)
    masks = owner.project_dir / '1-segmentation/masks.zarr'
    archive = zip_raw_data_zarr(masks)
    original = archive.read_bytes()
    metadata = Path(seg.resolve_relative_path_from_config('output_metadata'))
    original_metadata = metadata.read_bytes()
    seg.config.update(output_masks=str(masks), segmentation_type=mode)
    runners = {'2d': pipeline.segment_video_using_config_2d, '3d': pipeline.segment_video_using_config_3d,
               'reference_propagation': refseg.segment_video_using_reference}
    monkeypatch.setattr(pipeline, 'initialize_stardist_model', lambda *args: pytest.fail('must check ownership first'))
    with pytest.raises(ValueError, match='outside.*project'):
        runners[mode](prep, seg, cfg, continue_from_frame=None if mode == 'reference_propagation' else 1)
    assert archive.read_bytes() == original
    assert metadata.read_bytes() == original_metadata
    assert not (masks.parent / 'reference_segmentation').exists()
    assert not (metadata.parent / 'reference_segmentation').exists()


@pytest.mark.parametrize('borrowed,workflow', [('training_data', False), ('tracking', False), ('training_data', True)])
def test_step1_writes_only_owned_tracking_products(direct_reference_project, tmp_path, monkeypatch, borrowed, workflow):
    from wbfm.utils.tracklets.utils_identity_tracklets import (
        DEFAULT_IDENTITY_TRACKS_FNAME, DEFAULT_TRACKLETS_FNAME, DEFAULT_GLOBAL2TRACKLET_FNAME)
    cfg, seg, prep = direct_reference_project
    owner = make_synthetic_project(tmp_path, project_name='owner', num_frames=3)
    owner_cfg = ModularProjectConfig(str(owner.project_config_fname))
    external = owner_cfg.get_training_config() if borrowed == 'training_data' else owner_cfg.get_tracking_config()
    cfg.config['subfolder_configs'][borrowed] = external.absolute_self_path
    products = [DEFAULT_TRACKLETS_FNAME, DEFAULT_IDENTITY_TRACKS_FNAME, DEFAULT_GLOBAL2TRACKLET_FNAME]
    originals = {}
    local = []
    for path in products:
        if (path == DEFAULT_TRACKLETS_FNAME) == (borrowed == 'training_data'):
            file = owner.project_dir / path
            if not file.exists():
                pd.to_pickle({'owner': []}, file)
            originals[file] = file.read_bytes()
        else:
            file = Path(cfg.project_dir) / path
            file.unlink(missing_ok=True)
            local.append(file)
    if workflow:
        from ruamel.yaml import YAML
        from wbfm.utils.general import utils_hardcoded
        snakemake = pytest.importorskip('snakemake')
        prep.update_self_on_disk()
        cfg.update_self_on_disk()
        snake_dir = Path(cfg.project_dir) / 'snakemake'
        monkeypatch.chdir(snake_dir)
        defaults = Path(utils_hardcoded.__file__).parents[1] / 'projects' / 'wbfm_config.yaml'
        monkeypatch.setattr(utils_hardcoded, 'load_hardcoded_neural_network_paths', lambda: YAML().load(defaults))
        assert snakemake.snakemake(str(snake_dir / 'pipeline.smk'), targets=['alt_segmentation'],
                                   cores=1, force_use_threads=True)
    else:
        refseg.segment_video_using_reference(prep, seg, cfg)
    assert all(file.read_bytes() == original for file, original in originals.items())
    assert all(file.is_file() for file in local)
    refseg.write_reference_tracklets_using_config(cfg)
    assert all(file.read_bytes() == original for file, original in originals.items())


def test_single_reference_zip_failure_blocks_step4_until_retry(direct_reference_project, monkeypatch):
    from wbfm.pipeline.traces import full_step_4_make_traces_from_config, _check_reference_step1
    from wbfm.utils.external import utils_zarr
    cfg, seg, prep = direct_reference_project
    refseg.segment_video_using_reference(prep, seg, cfg)
    archive = Path(seg.resolve_relative_path_from_config('output_masks'))
    original = archive.read_bytes()
    seg.config['reference_segmentation_params']['max_number_of_objects'] = 1
    seg.update_self_on_disk()
    labels = refseg.load_reference_labels(refseg.reference_segmentation_dir(seg) / 'masks_ref')
    monkeypatch.setattr(refseg, 'run_reference_segmentation', _fake_run_reference_segmentation(
        np.where(labels == 1, labels, 0)))
    with monkeypatch.context() as failed:
        def fail_zip(*args, **kwargs):
            raise OSError('compression failed')
        failed.setattr(utils_zarr, 'zip_raw_data_zarr', fail_zip)
        with pytest.raises(OSError, match='compression failed'):
            refseg.segment_video_using_reference(prep, seg, cfg)
    assert archive.read_bytes() == original
    tracks = pd.read_hdf(cfg.get_tracking_config().resolve_relative_path_from_config('final_3d_tracks_df'))
    assert list(tracks.columns.unique(level=0)) == ['neuron_001']
    monkeypatch.setattr('wbfm.pipeline.traces.match_segmentation_and_tracks_using_config',
                        lambda *a, **kw: pytest.fail('step 4 reached matching after a failed rerun'))
    with pytest.raises(ValueError, match='rerun step 1'):
        full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True)
    assert not (Path(cfg.project_dir) / '4-traces/all_matches.pickle').exists()
    refseg.segment_video_using_reference(prep, seg, cfg)
    _check_reference_step1(ProjectData.load_final_project_data(cfg))


def test_reference_step1_accepts_missing_bounding_boxes(direct_reference_project):
    cfg, seg, prep = direct_reference_project
    prep.config['bounding_boxes_fname'] = 'dat/bounding_boxes.pickle'
    assert not Path(prep.resolve_relative_path_from_config('bounding_boxes_fname')).exists()
    refseg.segment_video_using_reference(prep, seg, cfg)
    assert Path(seg.resolve_relative_path_from_config('output_masks')).is_file()


@pytest.mark.parametrize('available,select_green', [('green', False), ('red', True)])
def test_step1_one_available_channel_for_reference_and_metadata(direct_reference_project, available, select_green):
    cfg, seg, prep = direct_reference_project
    missing = 'red' if available == 'green' else 'green'
    prep.config[f'preprocessed_{missing}_fname'] = None
    prep.update_self_on_disk()
    cfg.config['dataset_params']['segment_and_track_on_green_channel'] = select_green
    metadata = Path(seg.resolve_relative_path_from_config('output_metadata'))
    metadata.unlink()
    refseg.segment_video_using_reference(prep, seg, cfg)
    assert len(pd.read_pickle(metadata)) == NUM_FRAMES


def test_reference_metadata_respects_one_core(direct_reference_project, monkeypatch):
    import concurrent.futures
    from wbfm.utils.segmentation.util import utils_metadata
    cfg, seg, prep = direct_reference_project
    calculate = utils_metadata.calc_metadata_full_video
    pools = []
    def record(*args, **kwargs):
        executor = concurrent.futures.ThreadPoolExecutor
        def pool(*args, **kwargs):
            pools.append(kwargs['max_workers'])
            return executor(*args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(concurrent.futures, 'ThreadPoolExecutor', pool)
            return calculate(*args, **kwargs)
    monkeypatch.setattr(utils_metadata, 'calc_metadata_full_video', record)
    refseg.segment_video_using_reference(prep, seg, cfg, cpu_limit=1)
    assert pools == [1]
