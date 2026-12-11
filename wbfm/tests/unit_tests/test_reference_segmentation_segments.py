"""Segment-wise reference segmentation: segments, linking by mask overlap, stitched label video / tracks / tracklets."""
import numpy as np
import time
import os
import pytest

from wbfm.utils.segmentation.util.utils_reference_segmentation import load_reference_labels
from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import (
    LABEL_VIDEO_TRACES, link_masks, run_reference_segmentation_in_segments, segment_bounds, segment_split_volumes)


def overlap_iou(masks_a, masks_b, volumes):
    """
    IoU between every label of label video masks_a and every label of masks_b, voxels summed over `volumes`, without
    the gate (as the links were made before gated_overlap_iou; a reference for the tests). Returns (labels_a, labels_b, iou (len(labels_a), len(labels_b))).
    """
    inter, size_a, size_b = {}, {}, {}
    for t in volumes:
        a = np.asarray(masks_a[t]).ravel().astype(np.int64)
        b = np.asarray(masks_b[t]).ravel().astype(np.int64)
        for lab, n in zip(*np.unique(a[a > 0], return_counts=True)):
            size_a[lab] = size_a.get(lab, 0) + n
        for lab, n in zip(*np.unique(b[b > 0], return_counts=True)):
            size_b[lab] = size_b.get(lab, 0) + n
        both = (a > 0) & (b > 0)
        if both.any():
            pairs, n = np.unique(a[both] * 65536 + b[both], return_counts=True)
            for p, c in zip(pairs, n):
                inter[(p // 65536, p % 65536)] = inter.get((p // 65536, p % 65536), 0) + c
    la, lb = np.array(sorted(size_a)), np.array(sorted(size_b))
    ia, ib = {v: i for i, v in enumerate(la)}, {v: i for i, v in enumerate(lb)}
    iou = np.zeros((len(la), len(lb)))
    for (x, y), c in inter.items():
        iou[ia[x], ib[y]] = c / (size_a[x] + size_b[y] - c)
    return la, lb, iou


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


def test_subthreshold_assignments_cannot_displace_a_valid_link():
    iou = np.array([[0.4, 0.25], [0.25, 0.0]])
    assert link_masks([1, 2], [3, 4], iou, 0.3) == [(1, 3, 0.4)]


def test_zero_threshold_requires_some_shared_voxels():
    iou = np.array([[0, .1], [0, 0]])
    assert link_masks([1, 2], [3, 4], iou, 0) == [(1, 4, .1)]


def test_crossfade_rejects_configuration_with_three_concurrent_runs(tmp_path):
    with pytest.raises(ValueError, match='segment_overlap'):
        run_reference_segmentation_in_segments('unused', 0, 21, tmp_path, segment_volumes=5, overlap=9)
    assert segment_bounds(0, 3, segment_volumes=5, overlap=9) == [(0, 3, 0, 3)]


def test_implicit_overlap_follows_configured_segment_length(tmp_path, monkeypatch):
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util import utils_reference_segmentation as refseg
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segments
    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=20)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    seg = cfg.get_segmentation_config()
    prep = cfg.get_preprocessing_config()
    prep.config['bounding_boxes_fname'] = None
    seg.config['reference_segmentation_params'] = dict(segment_volumes=8)
    class SettingsCaptured(Exception):
        pass
    def inspect(*args, **kwargs):
        assert kwargs['overlap'] == 8
        raise SettingsCaptured()
    monkeypatch.setattr(segments, 'run_reference_segmentation_in_segments', inspect)
    with pytest.raises(SettingsCaptured):
        refseg.segment_video_using_reference(prep, seg, cfg)


def test_carried_mask_needs_axial_evidence_at_its_own_location(tmp_path):
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import carried_mask_motion
    centers = [[4, 4], [12, 12]]
    np.savez(tmp_path / 'motion.npz', start=0, end=2, global_offsets=np.zeros((2, 2)),
             centers=centers, active=[True, True], z_shifts=np.zeros((2, 2)), quality=np.ones((2, 2)),
             residual=np.zeros((2, 2, 2)), z_support=[[False, True], [True, True]])
    np.savez(tmp_path / 'flow.npz', slab_flows=[], slabs=[], step=4, window=2,
             window_starts=[0], window_flows=np.zeros((1, 2, 4, 4), dtype=np.float32))
    np.save(tmp_path / 'masks_ref.npy', np.zeros((3, 16, 16), dtype=np.uint16))
    np.savez(tmp_path / 'mask_shifts.npz', centroids=[[12., 12.]], quality=np.ones((2, 1)))
    result = carried_mask_motion(tmp_path, [np.array([[1, 4, 4]])])
    np.testing.assert_equal(result['ok'][:, 0], [False, True])


def _write_empty_first_pass(folder, start, end, total):
    import pandas as pd
    folder.mkdir(parents=True)
    mask = np.zeros((3, 5, 5), np.uint16)
    np.savez_compressed(folder / 'masks_ref.npz', labels=mask)
    np.save(folder / 'ref_mean.npy', np.zeros(mask.shape))
    gate = np.zeros((end - start, 0), bool)
    np.savez(folder / 'mask_shifts.npz', labels=np.array([], int), shifts=np.zeros((*gate.shape, 2)),
             centroids=np.zeros((0, 2)), ok=gate, overlap=gate, quality=gate.astype(float))
    np.savez(folder / 'motion.npz', start=start, end=end, global_offsets=[], z_shifts=[], centers=[], active=[],
             quality=[], residual=[])
    np.savez(folder / 'flow.npz', window_flows=[], slab_flows=[], slabs=[], step=4, window=1, window_starts=[0])
    pd.DataFrame(index=range(total)).to_hdf(folder / 'tracks.h5', key='df')


def test_cached_segment_rescue_reuses_the_configured_stardist_model(tmp_path, monkeypatch):
    from wbfm.utils.segmentation.util import utils_pipeline, utils_reference_segmentation_segments as segments
    store = tmp_path / 'video'
    store.touch()
    out = tmp_path / 'out'
    kw = dict(stardist_model_name='custom')
    for k, (start, end) in enumerate([(0, 7), (4, 8)]):
        d = out / f'segment_{k:02d}'
        _write_empty_first_pass(d, start, end, 8)
        np.savez(d / 'candidates.npz', prob_thresh=.2)
        segments.write_run_provenance(d, segments.run_provenance(str(store), start, end, kw))
    class ModelRequested(Exception):
        pass
    def load_model(model, verbose):
        assert model == 'custom'
        raise ModelRequested()
    monkeypatch.setattr(utils_pipeline, 'initialize_stardist_model', load_model)
    with pytest.raises(ModelRequested):
        run_reference_segmentation_in_segments(str(store), 0, 8, out, segment_volumes=4, overlap=3, carry_runs=1,
                                               carry_kwargs=dict(rescue_prob=.3, gap_links=False), **kw)


@pytest.mark.parametrize('bad_neighbor_kept', [False, True])
def test_gated_neighbor_cannot_erase_a_valid_link(tmp_path, bad_neighbor_kept):
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import gated_overlap_iou
    shape = (1, 1, 6)
    ref = np.array([[[1, 1, 0, 0, 2, 2]]], dtype=np.uint16)
    for name in ('a', 'b'):
        d = tmp_path / name
        d.mkdir()
        shifts = np.zeros((3, 2, 2))
        ok = np.ones((3, 2), dtype=bool)
        if name == 'a':
            shifts[:, 1, 1] = -4
            ok[:, 1] = bad_neighbor_kept
        np.save(d / 'masks_ref.npy', ref)
        np.savez(d / 'motion.npz', start=0)
        np.savez(d / 'mask_shifts.npz', labels=np.array([1, 2]), shifts=shifts, ok=ok)
    _, _, iou = gated_overlap_iou(tmp_path / 'a', tmp_path / 'b', range(3), shape)
    np.testing.assert_array_equal(iou, [[1.0, 0.0], [float(bad_neighbor_kept), 0.0]])


@pytest.mark.parametrize(('overlap', 'link_volumes'), [(2, 30), (10, 2)])
def test_insufficient_link_evidence_reported_before_running(tmp_path, monkeypatch, overlap, link_volumes):
    from wbfm.utils.segmentation.util import utils_reference_segmentation as refseg

    def unexpected_run(*args, **kwargs):
        pytest.fail('A segment was started before the link settings were checked')

    monkeypatch.setattr(refseg, 'run_reference_segmentation', unexpected_run)
    with pytest.raises(ValueError, match='at least 3'):
        run_reference_segmentation_in_segments('unused', 0, 24, tmp_path, segment_volumes=8, overlap=overlap,
                                               link_volumes=link_volumes)


def test_global_labels_above_999_match_the_trace_and_track_names(tmp_path):
    from wbfm.utils.external.utils_neuron_names import int2name_neuron
    from wbfm.utils.visualization.utils_segmentation import reindex_segmentation
    np.savez(tmp_path / 'segments.npz', ranges=[[0, 2], [2, 4]], n_global=1001, neuron_name_width=3)
    splits = segment_split_volumes(tmp_path)
    assert splits[int2name_neuron(1)] == splits[int2name_neuron(1001)] == [2]
    masks = np.array([[[[1, 1000, 1001]]]], dtype=np.uint16)
    corrected = np.zeros_like(masks)
    matches = {0: [[1001, 1], [1, 1001]]}
    reindex_segmentation(False, matches, masks, corrected, min_confidence=None, lut_size=1002)
    np.testing.assert_array_equal(corrected.ravel(), [1001, 0, 1])
    # Older stitched tables padded every name to four digits once they reached 1000 identities.
    np.savez(tmp_path / 'segments.npz', ranges=[[0, 2], [2, 4]], n_global=1001)
    assert segment_split_volumes(tmp_path)['neuron_0001'] == [2]


def test_reindex_uses_manifest_and_preserves_a_new_manual_mask(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from wbfm.pipeline import traces
    seg = SimpleNamespace(config={'segmentation_type': 'reference_propagation', 'output_folder': '.'},
                          resolve_relative_path=lambda *a, **k: tmp_path)
    directory = tmp_path / 'reference_segmentation'
    directory.mkdir()
    np.savez(directory / 'segments.npz', n_global=1001)
    masks = np.array([[[[1000, 1001, 1002]]]], dtype=np.uint16)
    corrected = np.zeros_like(masks)
    matches = {0: [[4, 1000], [1, 1002]]}
    project = SimpleNamespace(project_config=SimpleNamespace(get_segmentation_config=lambda: seg,
                                                             get_traces_config=lambda: None),
                              raw_segmentation=masks)
    monkeypatch.setattr(traces, '_unpack_config_reindexing', lambda *args: (matches, corrected, None, 'test'))
    traces.reindex_segmentation_using_config(project)
    np.testing.assert_array_equal(corrected.ravel(), [4, 0, 1])


def test_cache_detects_changed_video_chunks_at_the_same_path(tmp_path):
    import zarr
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import (
        run_provenance, write_run_provenance, check_cached_run)
    path = str(tmp_path / 'movie.zarr')
    movie = zarr.open(path, mode='w', shape=(4, 1, 2, 2), chunks=(1, 1, 2, 2), dtype='uint16')
    movie[:] = 1

    def provenance():
        return run_provenance(path, 0, 4, {})

    write_run_provenance(tmp_path, provenance())
    check_cached_run(tmp_path, provenance())
    time.sleep(0.05)    # file times have the kernel's coarse clock resolution; a real rewrite is never this fast
    movie[2] = 2
    with pytest.raises(ValueError, match='video'):
        check_cached_run(tmp_path, provenance())


def test_fingerprint_ignores_mount_identity(tmp_path):
    """A copy that keeps file times (rsync -a, cp -p) or a remounted share (new device / inode numbers) has the same
    fingerprint; a changed size or mtime does not (2026-12-10: a /lisc remount made every cached run stale)."""
    import shutil
    import zarr
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import _video_fingerprint
    path = tmp_path / 'movie.zarr'
    movie = zarr.open(str(path), mode='w', shape=(4, 1, 2, 2), chunks=(1, 1, 2, 2), dtype='uint16')
    movie[:] = 1
    copy = tmp_path / 'copy.zarr'
    shutil.copytree(path, copy, copy_function=shutil.copy2)
    assert _video_fingerprint(str(copy)).startswith('v2:')
    assert _video_fingerprint(str(copy)) == _video_fingerprint(str(path))
    assert _video_fingerprint(str(copy), legacy=True) != _video_fingerprint(str(path), legacy=True)   # inode differs
    chunk = next(f for f in sorted(copy.rglob('*')) if f.is_file() and not f.name.startswith('.'))
    st = chunk.stat()
    os.utime(chunk, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
    assert _video_fingerprint(str(copy)) != _video_fingerprint(str(path))


def test_legacy_fingerprint_is_checked_and_upgraded(tmp_path):
    """Caches written with the earlier fingerprint format are reused on the same mount and upgraded to v2."""
    import json
    import zarr
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import (
        run_provenance, write_run_provenance, check_cached_run, _video_fingerprint, _StaleInput)
    path = str(tmp_path / 'movie.zarr')
    movie = zarr.open(path, mode='w', shape=(4, 1, 2, 2), chunks=(1, 1, 2, 2), dtype='uint16')
    movie[:] = 1
    d = tmp_path / 'segment_00'
    d.mkdir()
    write_run_provenance(d, dict(run_provenance(path, 0, 4, {}), video_fingerprint=_video_fingerprint(path, legacy=True)))
    check_cached_run(d, run_provenance(path, 0, 4, {}))
    assert json.loads((d / 'run_params.json').read_text())['video_fingerprint'] == _video_fingerprint(path)
    check_cached_run(d, run_provenance(path, 0, 4, {}))
    # a legacy fingerprint of another input is still refused
    write_run_provenance(d, dict(run_provenance(path, 0, 4, {}), video_fingerprint='0' * 64))
    with pytest.raises(_StaleInput):
        check_cached_run(d, run_provenance(path, 0, 4, {}))
    # summed channels: one fingerprint per file
    write_run_provenance(d, dict(run_provenance(path, 0, 4, {}), video=[path, path],
                                 video_fingerprint=[_video_fingerprint(path, legacy=True)] * 2))
    check_cached_run(d, dict(run_provenance(path, 0, 4, {}), video=[path, path], video_fingerprint=[_video_fingerprint(path)] * 2))
    assert json.loads((d / 'run_params.json').read_text())['video_fingerprint'] == [_video_fingerprint(path)] * 2
    # an old single-channel cache for a run that now sums red + green: recomputed, not a crash
    write_run_provenance(d, dict(run_provenance(path, 0, 4, {}), video_fingerprint=_video_fingerprint(path, legacy=True)))
    with pytest.raises(_StaleInput):     # stale -> recomputed (a plain ValueError would abort step 1)
        check_cached_run(d, dict(run_provenance(path, 0, 4, {}), video=[path, path], video_fingerprint=[_video_fingerprint(path)] * 2))
    # other settings: refused, and the legacy fingerprint is left as it was
    legacy = _video_fingerprint(path, legacy=True)
    write_run_provenance(d, dict(run_provenance(path, 0, 4, dict(flow_chain='tree')), video_fingerprint=legacy))
    with pytest.raises(ValueError, match='flow_chain'):
        check_cached_run(d, run_provenance(path, 0, 4, dict(flow_chain='time')))
    assert json.loads((d / 'run_params.json').read_text())['video_fingerprint'] == legacy


def test_legacy_fingerprint_upgrade_keeps_project_relative_video(tmp_path, monkeypatch):
    """Inside a project the cache stores the video relative to the project (video_root); upgrading a legacy
    fingerprint must keep that path pointing at the same video, whatever the working directory."""
    import json
    import zarr
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import (
        run_provenance, write_run_provenance, check_cached_run, recorded_video_paths, _video_fingerprint)
    project = tmp_path / 'project'
    (project / 'data').mkdir(parents=True)
    (project / 'project_config.yaml').write_text('project_path: ' + str(project / 'project_config.yaml') + '\n')
    path = str(project / 'data' / 'movie.zarr')
    movie = zarr.open(path, mode='w', shape=(4, 1, 2, 2), chunks=(1, 1, 2, 2), dtype='uint16')
    movie[:] = 1
    d = project / '1-segmentation' / 'reference' / 'segment_00'
    d.mkdir(parents=True)
    write_run_provenance(d, dict(run_provenance(path, 0, 4, {}), video_fingerprint=_video_fingerprint(path, legacy=True)))
    saved = json.loads((d / 'run_params.json').read_text())
    assert saved['video'] == 'data/movie.zarr'
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    check_cached_run(d, run_provenance(path, 0, 4, {}))
    saved = json.loads((d / 'run_params.json').read_text())
    assert saved['video_fingerprint'] == _video_fingerprint(path)
    assert recorded_video_paths(d, saved) == path
    check_cached_run(d, run_provenance(path, 0, 4, {}))


def test_stitch_empty_runs_and_recompute_after_input_replacement(tmp_path, monkeypatch):
    import pandas as pd
    import zarr
    from concurrent.futures import ThreadPoolExecutor
    from wbfm.utils.segmentation.util import utils_reference_segmentation as refseg
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segments
    calls = []

    def empty_run(video, start, end, folder, **kwargs):
        calls.append((start, end))
        folder.mkdir(exist_ok=True)
        mask = np.zeros((1, 2, 2), np.uint16)
        np.save(folder / 'masks_ref.npy', mask)
        np.savez(folder / 'mask_shifts.npz', labels=np.zeros(0, int), ok=np.zeros((end - start, 0), bool),
                 shifts=np.zeros((end - start, 0, 2)), overlap=np.zeros((end - start, 0), bool),
                 quality=np.zeros((end - start, 0)))
        np.savez(folder / 'motion.npz', start=start)
        pd.DataFrame(index=range(end - start)).to_hdf(kwargs['tracks_out_fname'], key='df_with_missing')

    def empty_propagation(folder, masks, start, end, n_total, filename, **kwargs):
        zarr.open(filename, mode='w', shape=(n_total,) + masks.shape, chunks=(1,) + masks.shape, dtype=np.uint16)
        return pd.DataFrame(index=range(n_total), columns=pd.MultiIndex.from_arrays([[], []]))

    monkeypatch.setattr(refseg, 'run_reference_segmentation', empty_run)
    monkeypatch.setattr(refseg, 'process_pool', ThreadPoolExecutor)
    monkeypatch.setattr(segments, 'propagate_shared_masks', empty_propagation)
    movie_path = str(tmp_path / 'movie.zarr')
    movie = zarr.open(movie_path, mode='w', shape=(8, 1, 2, 2), chunks=(1, 1, 2, 2), dtype='uint16')
    movie[:] = 1
    args = (movie_path, 0, 8, tmp_path / 'runs')

    def stitch():
        return run_reference_segmentation_in_segments(*args, segment_volumes=4, overlap=3, n_workers=1)

    mask_path, tracks = stitch()
    assert tracks.shape == (8, 0) and tracks.columns.nlevels == 2
    assert not np.any(zarr.open(mask_path, mode='r')[:])
    assert calls == [(0, 7), (4, 8)]
    stitched = args[-1] / 'tracks_stitched.h5'
    stitched.write_bytes(b'interrupted HDF write')
    stitch()
    pd.testing.assert_frame_equal(pd.read_hdf(stitched), tracks)
    assert pd.read_csv(args[-1] / 'qc_runs.csv').cached.all()
    assert len(calls) == 2
    previous = stitched.read_bytes()

    def interrupt(df, path, **kwargs):
        assert path.parent == stitched.parent and kwargs['mode'] == 'w'
        path.write_bytes(b'partial')
        raise OSError('interrupted write')

    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, 'to_hdf', interrupt)
        with pytest.raises(OSError, match='interrupted write'):
            stitch()
    assert stitched.read_bytes() == previous
    # Legacy .npy files suffice even after the per-run stores have been packaged.
    assert not list(args[-1].glob('segment_*/masks_shared.zarr'))
    (args[-1] / 'segment_01' / 'masks_ref.npy').unlink()
    stitch()
    first_build = [(0, 7), (4, 8)]
    assert calls == first_build + [(4, 8)]
    movie[5] = 3
    stitch()
    assert calls == first_build + [(4, 8)] + first_build
    (args[-1] / 'segment_00' / 'mask_shifts.npz').write_bytes(b'truncated')
    (args[-1] / 'segment_01' / 'run_params.json').write_text('{')
    stitch()
    assert calls == first_build + [(4, 8)] + first_build * 2


@pytest.fixture
def fake_stardist(monkeypatch):
    from wbfm.tests.fixtures.reference_detector import install_synthetic_detector
    install_synthetic_detector(monkeypatch)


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
    assert s['segment_masks'].tolist() == [f'segment_{k:02d}/masks_shared.zarr.zip' for k in range(2)]
    assert all((out / str(name)).is_file() for name in s['segment_masks'])
    assert not list(out.glob('segment_*/masks_shared.zarr'))
    assert not list(out.glob('segment_*/ref_wmax.npy'))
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


def test_direct_step1_rerun_reuses_runs_and_replaces_only_verified_masks(tmp_path, fake_stardist, monkeypatch):
    from pathlib import Path
    from zipfile import ZipFile
    import pandas as pd
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util import utils_reference_segmentation as ref

    from wbfm.utils.tracklets.utils_identity_tracklets import reference_tracking_outputs

    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=12)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    prep = cfg.get_preprocessing_config()
    prep.config['bounding_boxes_fname'] = None
    seg = cfg.get_segmentation_config()
    seg.config.update(segmentation_type='reference_propagation',
                      reference_segmentation_params=dict(segment_volumes=6, segment_overlap=4, n_workers=2,
                                                         segment_parallel_runs=2,
                                                         tile_size=32, tile_stride=16, z_block=4))
    seg.update_self_on_disk()
    (tracks, tracklets, matches), _ = reference_tracking_outputs(cfg)
    previous_tracks = Path(tracks).read_bytes()

    def run_step1():
        ref.segment_video_using_reference(prep, seg, cfg, cpu_limit=2, outputs=[tracklets])

    run_step1()
    assert Path(tracks).read_bytes() == previous_tracks
    assert Path(tracklets).is_file()
    assert not Path(matches).exists()
    archive = Path(seg.resolve_relative_path_from_config('output_masks'))
    refdir = ref.reference_segmentation_dir(seg)
    with ZipFile(archive, 'a') as previous:
        previous.writestr('.zattrs', '{"prior_run": true}')
    original = archive.read_bytes()
    seg.config['reference_segmentation_params']['segment_shared_centre'] = 'own'
    seg.update_self_on_disk()

    def unexpected_first_pass(*args, **kwargs):
        pytest.fail('A change to shared centres should reuse both cached runs')
    monkeypatch.setattr(ref, 'run_reference_segmentation', unexpected_first_pass)
    verify = ZipFile.testzip
    def reject_stitched_zip(store):
        path = Path(store.filename)
        if path.name == archive.name + '.partial':
            assert path.parent != archive.parent
            assert archive.read_bytes() == original
            assert not (refdir / 'segments.npz').exists()
            return '.zarray'
        return verify(store)

    with monkeypatch.context() as failed:
        failed.setattr(ZipFile, 'testzip', reject_stitched_zip)
        with pytest.raises(IOError, match='CRC check'):
            run_step1()
    assert archive.read_bytes() == original
    assert (refdir / ref.STEP1_INCOMPLETE).is_file()
    assert Path(cfg.get_segmentation_config().resolve_relative_path_from_config('output_masks')) == archive
    assert not (refdir / 'segments.npz').exists()

    run_step1()
    assert not (refdir / ref.STEP1_INCOMPLETE).exists()
    masks = zarr_reader_folder_or_zipstore(archive)
    try:
        assert 'prior_run' not in masks.attrs
        assert masks.shape == sp.masks.shape and masks[:].any()
    finally:
        masks.store.close()
    with np.load(refdir / 'segments.npz') as manifest:
        assert manifest['shared_centre'] == 'own'
    assert list(pd.read_csv(refdir / 'qc_runs.csv').cached) == [True, True]


def test_direct_step1_rerun_preserves_directory_masks_until_verified(tmp_path, monkeypatch):
    from pathlib import Path
    from zipfile import ZipFile
    import zarr
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util.utils_reference_segmentation import _reference_mask_output

    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=3)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    seg = cfg.get_segmentation_config()
    original = Path(seg.resolve_relative_path_from_config('output_masks'))
    folder = original.with_name('masks-1.zarr')
    original.rename(folder)
    seg.config['output_masks'] = seg.unresolve_absolute_path(str(folder))
    seg.update_self_on_disk()
    archive = folder.with_suffix('.zarr.zip')

    def selected():
        return Path(cfg.get_segmentation_config().resolve_relative_path_from_config('output_masks'))

    with pytest.raises(OSError, match='interrupted stitch'):
        with _reference_mask_output(seg, archive) as destination:
            zarr.open(destination, mode='w', shape=sp.masks.shape, dtype=sp.masks.dtype)
            raise OSError('interrupted stitch')
    assert selected() == folder
    np.testing.assert_array_equal(zarr.open(str(folder), mode='r')[:], sp.masks)

    replacement = sp.masks + 1
    with monkeypatch.context() as failed:
        failed.setattr(ZipFile, 'testzip', lambda store: '.zarray')
        with pytest.raises(IOError, match='CRC check'):
            with _reference_mask_output(seg, archive) as destination:
                zarr.save(destination, replacement)
    assert selected() == folder and not archive.exists()
    np.testing.assert_array_equal(zarr.open(str(folder), mode='r')[:], sp.masks)

    with _reference_mask_output(seg, archive) as destination:
        zarr.save(destination, replacement)
    assert selected() == archive and not folder.exists()
    with zarr.ZipStore(str(archive), mode='r') as store:
        np.testing.assert_array_equal(zarr.open(store, mode='r')[:], replacement)


@pytest.mark.parametrize('segment_volumes', [None, 6])
def test_directory_step1_resolves_default_metadata_for_tracklets(tmp_path, fake_stardist, segment_volumes):
    from pathlib import Path
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util import utils_reference_segmentation as ref
    from wbfm.utils.tracklets.utils_identity_tracklets import reference_tracking_outputs

    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=12)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    prep = cfg.get_preprocessing_config()
    prep.config['bounding_boxes_fname'] = None
    seg = cfg.get_segmentation_config()
    assert Path(seg.resolve_relative_path_from_config('output_masks')).is_dir()
    Path(seg.resolve_relative_path_from_config('output_metadata')).unlink()
    seg.config.update(output_metadata=None, segmentation_type='reference_propagation',
                      reference_segmentation_params=dict(segment_volumes=segment_volumes, n_workers=1, flow_slabs=0))
    seg.update_self_on_disk()

    ref.segment_video_using_reference(prep, seg, cfg, cpu_limit=1)
    saved = cfg.get_segmentation_config()
    assert saved.config['output_metadata'] == '1-segmentation/metadata.pickle'
    assert Path(saved.resolve_relative_path_from_config('output_metadata')).is_file()
    assert Path(saved.resolve_relative_path_from_config('output_masks')).is_file()
    (_, tracklets, matches), _ = reference_tracking_outputs(cfg)
    assert Path(tracklets).is_file() and Path(matches).is_file()


@pytest.mark.parametrize('selected_zip', [False, True])
def test_mask_publication_retry_respects_selected_store(tmp_path, monkeypatch, selected_zip):
    from pathlib import Path
    import zarr
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util import utils_reference_segmentation as ref

    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=3)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    def selected():
        return Path(cfg.get_segmentation_config().resolve_relative_path_from_config('output_masks'))

    folder = selected()
    archive = folder.with_suffix('.zarr.zip')
    # A previous attempt stopped after installing the ZIP, on either side of the config save.
    with zarr.ZipStore(str(archive), mode='w') as store:
        zarr.save(store, sp.masks + 1)
    seg = cfg.get_segmentation_config()
    seg.config['output_metadata'] = None
    if selected_zip:
        seg.config['output_masks'] = seg.unresolve_absolute_path(str(archive))
    seg.update_self_on_disk()

    def publish():
        pending = cfg.get_segmentation_config()
        pending.config['output_metadata'] = '1-segmentation/metadata.pickle'
        with ref._reference_mask_output(pending, archive) as destination:
            zarr.save(destination, sp.masks + 2)

    replace = Path.replace
    def fail_install(source, target):
        if target == archive:
            raise OSError('final rename failed')
        return replace(source, target)
    with monkeypatch.context() as failed:
        failed.setattr(Path, 'replace', fail_install)
        with pytest.raises(OSError, match='final rename failed'):
            publish()
    assert selected() == (archive if selected_zip else folder)
    assert cfg.get_segmentation_config().config['output_metadata'] is None
    np.testing.assert_array_equal(zarr.open(str(folder), mode='r')[:], sp.masks)
    with zarr.ZipStore(str(archive), mode='r') as store:
        np.testing.assert_array_equal(zarr.open(store, mode='r')[:], sp.masks + 1)

    publish()
    assert selected() == archive and not folder.exists()
    assert cfg.get_segmentation_config().config['output_metadata'] == '1-segmentation/metadata.pickle'
    with zarr.ZipStore(str(archive), mode='r') as store:
        np.testing.assert_array_equal(zarr.open(store, mode='r')[:], sp.masks + 2)


def test_segments_through_steps_1_and_4(tmp_path, fake_stardist, monkeypatch):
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
    # Until metadata, zipped masks and automatic tracks are finalized, step 4 must see an incomplete project.
    from wbfm.utils.segmentation.util import utils_pipeline
    zip_masks = utils_pipeline.zip_mask_folder_and_update_config
    refdir = Path(sp.project_dir) / '1-segmentation' / 'reference_segmentation'

    def finish_masks(*args):
        assert (refdir / 'segments.pending.npz').is_file() and not (refdir / 'segments.npz').exists()
        return zip_masks(*args)
    monkeypatch.setattr(utils_pipeline, 'zip_mask_folder_and_update_config', finish_masks)
    refseg.segment_video_using_reference(cfg.get_preprocessing_config(), cfg.get_segmentation_config(), cfg)
    full_step_4_make_traces_from_config(ModularProjectConfig(str(sp.project_config_fname)))

    assert not (refdir / 'segments.pending.npz').exists()
    import pandas as pd
    qc = pd.read_csv(refdir / 'qc_runs.csv')
    assert list(qc.run) == [1, 2] and not qc.cached.any()
    assert (qc.detections_before_cap >= qc.detections_after_cap).all()
    assert (qc.linked_previous + qc.new_identities == qc.detections_after_cap).all()
    assert qc.mean_presence.between(0, 1).all() and (qc.active_tiles >= 0).all()
    assert not qc.carried.any()
    blend = pd.read_csv(sp.project_dir / '4-traces/qc_blend.csv')
    assert list(blend.placement) == ['subpixel'] and list(blend.voxels) == ['fixed']
    assert (refdir / 'segments.npz').exists() and (refdir / 'segment_01').exists()
    p = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
    mask_path = Path(p.project_config.get_segmentation_config().resolve_relative_path_from_config('output_masks'))
    assert mask_path.name == 'masks.zarr.zip' and mask_path.is_file()
    assert not mask_path.with_suffix('').exists()
    assert p.raw_segmentation.read_only
    assert p.has_tracklets()
    tracks = p.final_tracks
    names = sorted({c[0] for c in tracks.columns})
    # final tracks = tracklets + matches; every neuron present on both sides of the boundary has >= 2 tracklets
    df_rebuilt = tracks_from_tracklets_and_matches(p.df_all_tracklets, p.global2tracklet)
    pd_cols = df_rebuilt.columns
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
    # shared masks of every run over its whole run (for the crossfade of the traces), not only its stitched range
    assert bool(s['blend_traces']) and int(s['n_total']) == 40
    m1 = zarr.open(str(out / str(s['segment_masks'][1])), mode='r')
    assert all(np.asarray(m1[t]).max() > 0 for t in (10, 14, 25, 29))
    # the runs' own label videos are not written (every run is propagated again with the shared shapes)
    assert not (out / 'segment_00' / 'masks.zarr').exists() and (out / 'segment_00' / 'tracks.h5').exists()


def test_shared_mask_shapes():
    """One shape per global neuron (median size), centred on each segment's own mask; conflicts go to the owner."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import shared_mask_shapes
    shape = (5, 30, 30)
    a, b, c = (np.zeros(shape, np.uint16) for _ in range(3))
    a[1:4, 2:6, 2:6] = 1        # neuron 1: 3x4x4 in segment 0
    b[1:4, 3:9, 4:10] = 4       # neuron 1 in segment 1: 3x6x6, moved
    c[2:4, 12:14, 12:14] = 2    # neuron 1 in segment 2: 2x2x2 (median of 48, 108, 8 is 48: segment 0's shape)
    a[1:3, 20:24, 20:24] = 2    # neuron 2: only in segment 0, keeps its own mask
    b[2:4, 20:22, 20:22] = 5    # neuron 3: only in segment 1, next to a larger shape of a linked neuron
    b[1:4, 10:14, 20:26] = 6    # neuron 4 in segment 1 (3x4x6 = 72) ...
    c[2:4, 20:22, 21:23] = 3    # ... and in segment 2 (2x2x2 = 8)
    labels_of = [np.array([1, 2]), np.array([4, 5, 6]), np.array([2, 3])]
    g = lambda d: np.array([d.get(i, 0) for i in range(max(d) + 1)])
    global_of = [g({1: 1, 2: 2}), g({4: 1, 5: 3, 6: 4}), g({2: 1, 3: 4})]
    out, _ = shared_mask_shapes([a, b, c], labels_of, global_of)
    sizes = [[int((o == lab).sum()) for lab in labs] for o, labs in zip(out, labels_of)]
    assert sizes[0][0] == sizes[1][0] == sizes[2][0] == 48       # neuron 1: segment 0's shape everywhere
    assert sizes[0][1] == 32 and sizes[1][1] == 8                # unlinked neurons keep their own masks
    # neuron 4 (72 and 8 voxels: median of two = the smaller one, 8) in segment 1, centred on its own mask
    assert sizes[1][2] == 8 and sizes[2][1] == 8
    zz, yy, xx = np.nonzero(out[1] == 6)
    assert abs(yy.mean() - 11.5) <= 1 and abs(xx.mean() - 22.5) <= 1
    # where a shape overlaps another neuron's shape, the shared voxels go to neither
    d = np.zeros(shape, np.uint16)
    d[1:4, 2:8, 2:8] = 1
    e = np.zeros(shape, np.uint16)
    e[1:4, 2:5, 2:5] = 1
    e[1:4, 5:8, 2:5] = 2        # neighbour inside the area segment 0's large shape would cover
    f = np.zeros(shape, np.uint16)
    f[1:4, 2:8, 2:8] = 1
    out, _ = shared_mask_shapes([d, e, f], [np.array([1]), np.array([1, 2]), np.array([1])],
                             [g({1: 1}), g({1: 1, 2: 2}), g({1: 1})])
    assert (out[1] == 2).sum() == 27 - 9 and (out[1] == 1).sum() == 108 - 9 and set(np.unique(out[1])) == {0, 1, 2}
    # the full placed shapes (return_shapes, for carrying neurons), before any conflict rule
    out2, shapes, _ = shared_mask_shapes([d, e, f], [np.array([1]), np.array([1, 2]), np.array([1])],
                                         [g({1: 1}), g({1: 1, 2: 2}), g({1: 1})], return_shapes=True)
    assert all(np.array_equal(o, o2) for o, o2 in zip(out, out2))
    assert len(shapes[1][1]) == 108 and len(shapes[1][2]) == 27 and len(shapes[0][1]) == 108
    assert len(set(map(tuple, shapes[1][2])) & set(map(tuple, shapes[1][1]))) == 9


def test_shared_shapes_placed_continuously_at_the_switch():
    """With the shifts at the switch, a linked neuron lands on the same voxels in both segments there, unless that is
    more than max_dev from the segment's own mask."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import shared_mask_shapes
    shape = (6, 30, 30)
    a, b = np.zeros(shape, np.uint16), np.zeros(shape, np.uint16)
    a[1:4, 9:12, 9:12] = 1      # neuron 1, centre (2, 10, 10)
    b[1:4, 9:12, 10:13] = 1     # neuron 1 in segment 1: own centre (2, 10, 11)
    a[1:4, 20:23, 20:23] = 2    # neuron 2, centre (2, 21, 21)
    b[1:4, 23:26, 20:23] = 2    # own centre (2, 24, 21): 3 px away from the continuous placement
    g = np.array([0, 1, 2])
    # segment 0 at the switch is moved by (0, 1, 0), segment 1 by (0, 1, 0) as well: same position in both frames
    sw = [None, ({1: (0, 1, 0), 2: (0, 1, 0)}, {1: (0, 1, 0), 2: (0, 1, 0)})]
    out, (n_chained, n_own) = shared_mask_shapes([a, b], [np.array([1, 2]), np.array([1, 2])], [g, g],
                                                 switch_shifts=sw)
    assert np.array_equal(np.argwhere(out[1] == 1), np.argwhere(a == 1))      # continuous: segment 0's voxels
    assert np.array_equal(np.argwhere(out[1] == 2), np.argwhere(b == 2))      # too far: its own mask
    assert (n_chained, n_own) == (1, 3)
    # without shifts at the switch: own masks
    out, (n_chained, _) = shared_mask_shapes([a, b], [np.array([1, 2]), np.array([1, 2])], [g, g],
                                             switch_shifts=[None, ({}, {})])
    assert n_chained == 0 and np.array_equal(np.argwhere(out[1] == 1), np.argwhere(b == 1))


def test_shared_shapes_keep_mask_sizes_across_switches(tmp_path, fake_stardist):
    """With shared shapes, a linked neuron has the same number of voxels on both sides of every segment switch."""
    from wbfm.tests.unit_tests.test_reference_segmentation_z import _volumes
    import zarr
    vols = _volumes(n_t=40, jump_at=1000, activity=0.6)
    video = str(tmp_path / 'video.zarr')
    z = zarr.open(video, mode='w', shape=vols.shape, chunks=(1,) + vols.shape[1:], dtype=np.uint16)
    z[:] = vols.astype(np.uint16)
    out = tmp_path / 'shared'
    masks_fname, tracks = run_reference_segmentation_in_segments(
        video, 0, 40, out, segment_volumes=10, overlap=10, n_workers=2, motion_model='flow', anchor='middle',
        link_volumes=4, flow_slabs=0)
    cuts = [int(r[0]) for r in np.load(out / 'segments.npz')['ranges'][1:]]
    vol = tracks.xs('volume', axis=1, level=1)
    changes = np.concatenate([np.abs(vol.iloc[t] - vol.iloc[t - 1]).dropna() for t in cuts])
    # voxels of each neuron present on both sides (the tracks' x / y are continuous and can differ by the
    # rounding of the two runs' shifts even where the voxels are identical)
    m = zarr.open(masks_fname, mode='r')
    moved = []
    for t in cuts:
        a, b = np.asarray(m[t - 1]), np.asarray(m[t])
        for lab in set(np.unique(a)) & set(np.unique(b)) - {0}:
            moved.append(not np.array_equal(np.flatnonzero(a == lab), np.flatnonzero(b == lab)))
    # (a few still change, as within a segment: the overlap check with neighbours differs from volume to volume)
    assert len(changes) > 100 and np.mean(changes > 0) < 0.03
    # the fake segmentation's own masks differ between segments (each its own reference) ...
    own = [load_reference_labels(out / f'segment_{k:02d}' / 'masks_ref') for k in range(2)]
    assert not np.array_equal(own[0] > 0, own[1] > 0)
    # ... but the shared shapes stay on the same voxels at the switches (a static synthetic worm; the few that move:
    # re-anchored on their own mask, more than max_dev from the continuous placement)
    assert np.mean(moved) < 0.06


def test_shared_shapes_overlaps_cut_in_all_segments():
    """cut_overlaps_all_segments: the voxels two shapes share in one segment's layout are cut from both in every
    segment, so each keeps one voxel count everywhere (touching is allowed)."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import shared_mask_shapes
    shape = (3, 20, 30)
    a, b = np.zeros(shape, np.uint16), np.zeros(shape, np.uint16)
    a[1, 4:8, 2:8] = 1           # wide masks in segments 0 and 2 (the median shapes) ...
    a[1, 4:8, 12:18] = 2
    b[1, 4:8, 4:8] = 1           # ... narrow and closer in segment 1, where the wide shapes overlap by 1 column
    b[1, 4:8, 9:13] = 2
    g = np.array([0, 1, 2])
    labs = [np.array([1, 2])] * 3
    out0, _ = shared_mask_shapes([a, b, a.copy()], labs, [g, g, g])
    out1, _ = shared_mask_shapes([a, b, a.copy()], labs, [g, g, g], cut_overlaps_all_segments=True)
    n = lambda out, lab: [int((o == lab).sum()) for o in out]
    assert n(out0, 1) == [24, 20, 24] and n(out0, 2) == [24, 20, 24]     # per segment: the count changes
    assert n(out1, 1) == [20, 20, 20] and n(out1, 2) == [20, 20, 20]


def test_shared_shapes_with_the_gap_at_the_source():
    """With contact_gap, every shared shape is its source mask minus the voxels touching another mask there, and the
    same voxel count in every segment, whatever the neighbours' layout in that segment."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import shared_mask_shapes
    shape = (3, 20, 20)
    a, b = np.zeros(shape, np.uint16), np.zeros(shape, np.uint16)
    a[1, 4:8, 4:8] = 1
    a[1, 4:8, 8:12] = 2          # touching in segment 0
    b[1, 4:8, 4:8] = 1
    b[1, 4:8, 9:13] = 2          # 1 px apart in segment 1
    g = np.array([0, 1, 2])
    out, _ = shared_mask_shapes([a, b], [np.array([1, 2]), np.array([1, 2])], [g, g], contact_gap=True)
    # median of two equal sizes: segment 0's (gapped) shapes in both segments
    assert [(o == 1).sum() for o in out] == [12, 12] and [(o == 2).sum() for o in out] == [12, 12]
    assert not np.any(out[0][1, 4:8, 7]) and not np.any(out[0][1, 4:8, 8])


def test_gated_link_iou_ignores_volumes_a_run_has_lost(tmp_path):
    """Link IoU only over volumes where both masks pass their gate: where run b has lost the neuron (gate off), its
    misplaced mask does not dilute the IoU."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import gated_overlap_iou, ungated_masks
    shape = (3, 20, 20)
    ref = np.zeros(shape, np.uint16)
    ref[1, 5:9, 5:9] = 1
    n_t = 10
    for name, lost in (('a', False), ('b', True)):
        d = tmp_path / name
        d.mkdir()
        np.save(d / 'masks_ref.npy', ref)
        shifts = np.zeros((n_t, 1, 2))
        ok = np.ones((n_t, 1), bool)
        if lost:
            shifts[5:, 0] = 8       # misplaced in the second half ...
            ok[5:] = False          # ... where its gate is off
        np.savez(d / 'mask_shifts.npz', labels=np.array([1]), shifts=shifts, ok=ok)
        np.savez(d / 'motion.npz', start=0)
    vols = list(range(n_t))
    _, _, iou = overlap_iou(ungated_masks(tmp_path / 'a', vols, shape), ungated_masks(tmp_path / 'b', vols, shape), vols)
    la, lb, giou = gated_overlap_iou(tmp_path / 'a', tmp_path / 'b', vols, shape)
    assert iou[0, 0] < 0.4 and giou[0, 0] == 1.0 and list(la) == [1] and list(lb) == [1]
    _, _, g2 = gated_overlap_iou(tmp_path / 'a', tmp_path / 'b', vols, shape, min_volumes=6)
    assert g2[0, 0] == 0


def test_segment_blend_weights():
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import segment_blend_weights, stitch_ranges
    for args, anchor in (((0, 40, 10, 10), 'middle'), ((0, 30, 15, 3), 'start'), ((0, 937, 150, 150), 'middle')):
        b = segment_bounds(*args)
        r = stitch_ranges(b, anchor)
        w = segment_blend_weights(b, r, args[1])
        assert np.allclose(w.sum(0), 1)
        for k, bb in enumerate(b):   # 0 outside the run, so no step at a run's end
            assert (w[k, :bb[2]] == 0).all() and (w[k, bb[3]:] == 0).all()
        if anchor == 'middle':   # where one run clearly dominates, it is the run of the stitched output
            hard = np.concatenate([[k] * (cb - ca) for k, (ca, cb) in enumerate(r)])
            clear = np.abs(np.sort(w, 0)[-1] - np.sort(w, 0)[-2]) > 0.25
            assert (w.argmax(0)[clear] == hard[clear]).all()
    w = segment_blend_weights(segment_bounds(0, 40, 10, 10), stitch_ranges(segment_bounds(0, 40, 10, 10), 'middle'), 40)
    # crossfade from the middle of run 0 (10) to the last volume run 0 covers (19)
    assert np.allclose(w[:2, 12], [7 / 9, 2 / 9]) and w[0, 9] == 1 and w[0, 19] == 0 and w[1, 20] == 1


def _blend_fixture(tmp_path, gap=1):
    """Two middle-anchored runs over 20 volumes; neuron 1 sits 1 px apart in the two runs, neuron 2 `gap` px apart
    (neuron 3 only in run 0)."""
    import zarr
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import stitch_ranges
    T, shape = 20, (2, 20, 20)
    rng = np.random.default_rng(0)
    red = rng.uniform(100, 200, (T,) + shape)
    b = segment_bounds(0, T, 10, 10)    # runs 0-20 and 10-20
    r = stitch_ranges(b, 'middle')
    d = tmp_path / 'refseg'
    names = []
    for k, (_, _, ra, rb) in enumerate(b):
        m = zarr.open(str(d / f'segment_{k:02d}' / 'masks_shared.zarr'), mode='w', shape=(T,) + shape,
                      chunks=(1,) + shape, dtype=np.uint16)
        v = np.zeros(shape, np.uint16)
        v[:, 2:5, 2 + k:5 + k] = 1          # neuron 1
        v[:, 10:13, 10 + k * gap:13 + k * gap] = 2   # neuron 2
        if k == 0:
            v[:, 16:18, 16:18] = 3
        for t in range(ra, rb):
            m[t] = v
        names.append(f'segment_{k:02d}/masks_shared.zarr')
    np.savez(d / 'segments.npz', bounds=np.array(b), ranges=np.array(r), n_total=T, n_global=3,
             global_of_00=np.array([0, 1, 2, 3]), global_of_01=np.array([0, 1, 2]), segment_masks=np.array(names),
             blend_traces=True)
    import pandas as pd
    cols = pd.MultiIndex.from_product([[f'neuron_{g:03d}' for g in (1, 2, 3)],
                                       ['area', 'z', 'x', 'y', 'intensity_image', 'label']])
    df = pd.DataFrame(0.0, index=np.arange(T), columns=cols)
    for g in (1, 2, 3):
        df[(f'neuron_{g:03d}', 'label')] = float(g)
    # step 4 measured the stitched label video first: neurons 1 and 2 are displayed everywhere, neuron 3 only up to
    # the switch to run 1 (which lacks it)
    df[('neuron_001', 'area')] = df[('neuron_002', 'area')] = 18.0
    df.loc[:r[0][1] - 1, ('neuron_003', 'area')] = 8.0
    return d, red, df, b, r


def test_blend_segment_traces(tmp_path):
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import (blend_segment_traces,
                                                                                   segment_blend_weights)
    d, red, df, b, r = _blend_fixture(tmp_path, gap=1)
    w = segment_blend_weights(b, r, 20)
    df_red, df_green = blend_segment_traces(d, df.copy(), None, red, None, max_dist=3.0, n_workers=2,
                                            **LABEL_VIDEO_TRACES)
    s0 = red[:, :, 2:5, 2:5].sum((1, 2, 3))
    s1 = red[:, :, 2:5, 3:6].sum((1, 2, 3))
    blended = (w[0] >= 0) & ((w > 0).sum(0) >= 2)
    exp = w[0] * s0 + w[1] * s1
    got = df_red[('neuron_001', 'intensity_image')].to_numpy()
    assert np.allclose(got[blended], exp[blended])
    assert (got[~blended] == 0).all()     # volumes with one run: the step-4 values stay
    assert np.allclose(df_red[('neuron_001', 'area')].to_numpy()[blended], 18)
    # x centroid (array axis 2 -> coords[2] = 'y' in the traces step naming) moves smoothly from run 0 to run 1
    yc = df_red[('neuron_001', 'y')].to_numpy()[blended]
    assert (np.diff(yc) >= -0.05).all() and yc[0] < yc[-1]
    # neuron 3 only in run 0: kept from run 0 alone (weights renormalised) up to the switch to run 1, where its
    # displayed mask ends; after it no trace, although run 0 still covers those volumes (as the GUI shows no mask)
    s3 = red[:, :, 16:18, 16:18].sum((1, 2, 3))
    got3, area3 = df_red[('neuron_003', 'intensity_image')].to_numpy(), df_red[('neuron_003', 'area')].to_numpy()
    shown = np.arange(20) < r[0][1]
    assert np.allclose(got3[blended & shown], s3[blended & shown]) and (blended & shown).any()
    assert (got3[~shown] == 0).all() and (area3[~shown] == 0).all() and (blended & ~shown).any()
    assert df_green.equals(df_red)        # single channel


def test_blend_segment_traces_gate(tmp_path):
    """Runs that place a neuron far apart are not mixed: the run of the stitched output is kept."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import blend_segment_traces
    d, red, df, b, r = _blend_fixture(tmp_path, gap=5)
    green = red[:, :, ::-1, :].copy()
    qc = []
    df_red, df_green = blend_segment_traces(d, df.copy(), df.copy(), red, green, max_dist=3.0, n_workers=2,
                                            qc=qc, **LABEL_VIDEO_TRACES)
    assert len(qc) == 1 and qc[0]['neurons_not_blended'] == 1 and qc[0]['switch_volume'] == r[1][0]
    assert qc[0]['placement'] == 'rounded' and qc[0]['voxels'] == 'per_volume'
    s0 = red[:, :, 10:13, 10:13].sum((1, 2, 3))
    s1 = red[:, :, 10:13, 15:18].sum((1, 2, 3))
    got = df_red[('neuron_002', 'intensity_image')].to_numpy()
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import segment_blend_weights
    w = segment_blend_weights(b, r, 20)
    vol = np.flatnonzero((w > 0).sum(0) >= 2)    # the blended volumes (others: the step-4 values stay)
    assert len(vol) == 4 and np.allclose(got[vol], np.where(w[0, vol] > w[1, vol], s0[vol], s1[vol]))
    assert (df_red[('neuron_002', 'area')].to_numpy()[vol] == 18).all()   # never dropped (3 x 3 x 2 planes)
    g0, g1 = green[:, :, 2:5, 2:5].sum((1, 2, 3)), green[:, :, 2:5, 3:6].sum((1, 2, 3))
    assert not df_green.equals(df_red)
    assert np.allclose(df_green[('neuron_001', 'intensity_image')].to_numpy()[vol], (w[0] * g0 + w[1] * g1)[vol])
    # without the flag (older outputs) nothing changes
    s = dict(np.load(d / 'segments.npz'))
    s['blend_traces'] = False
    np.savez(d / 'segments.npz', **s)
    for opts in (LABEL_VIDEO_TRACES, {}):
        out, _ = blend_segment_traces(d, df.copy(), None, red, None, **opts)
        assert out.equals(df)


@pytest.mark.parametrize('blend_gate', ['xy_median', 'xy_median_and_z', '3d_per_volume'])
def test_blend_gate_is_per_neuron_and_boundary(tmp_path, blend_gate):
    """A transient jump gates that neuron in that volume only with the per-volume gate ('3d_per_volume'), while the
    other volumes still blend; the median gates (default) keep blending it."""
    import zarr
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import (blend_segment_traces,
                                                                                   segment_blend_weights)
    d, red, df, b, r = _blend_fixture(tmp_path, gap=1)
    w = segment_blend_weights(b, r, 20)
    vol = np.flatnonzero((w > 0).sum(0) >= 2)
    m = zarr.open(str(d / 'segment_01' / 'masks_shared.zarr'), mode='r+')
    v = np.asarray(m[vol[1]]).copy()
    v[v == 1] = 0
    v[:, 2:5, 9:12] = 1                     # neuron 1 of run 1 is 7 px off in this one volume
    m[vol[1]] = v
    df_red, _ = blend_segment_traces(d, df.copy(), None, red, None, max_dist=3.0, n_workers=2,
                                     blend_gate=blend_gate, **LABEL_VIDEO_TRACES)
    s0 = red[:, :, 2:5, 2:5].sum((1, 2, 3))
    s1 = red[:, :, 2:5, 3:6].sum((1, 2, 3))
    s1[vol[1]] = red[vol[1], :, 2:5, 9:12].sum()
    got = df_red[('neuron_001', 'intensity_image')].to_numpy()
    expected = w[0] * s0 + w[1] * s1
    if blend_gate == '3d_per_volume':
        expected[vol[1]] = s0[vol[1]] if w[0, vol[1]] > w[1, vol[1]] else s1[vol[1]]
    assert np.allclose(got[vol], expected[vol])


def _flow_run(d, start, end, field, nz=4, ny=32, nx=32, window=5, offsets=None, labels=(), centroids=None,
              saved=None):
    """A run's saved motion with a field constant in space: field(w) -> (dy, dx) of window w."""
    d.mkdir(parents=True, exist_ok=True)
    n_t = end - start
    starts = np.arange(0, n_t, window)
    wf = np.stack([np.broadcast_to(np.asarray(field(w), np.float32)[:, None, None], (2, ny // 4, nx // 4))
                   for w in range(len(starts))]).astype(np.float16)
    np.savez(d / 'flow.npz', window_flows=wf, step=4, window_starts=starts, window=window, slabs=np.zeros((0, 2), int),
             slab_flows=np.zeros(0, np.float16))
    centers = np.array([[8.0, 8.0], [8.0, 24.0], [24.0, 8.0], [24.0, 24.0]])
    np.savez(d / 'motion.npz', start=start, end=end, global_offsets=np.zeros((n_t, 2), np.float32) if offsets is None
             else offsets, z_shifts=np.zeros((n_t, 4), np.float32), centers=centers, active=np.ones(4, bool),
             quality=np.ones((n_t, 4), np.float32), residual=np.zeros((n_t, 4, 2), np.float32))
    np.save(d / 'masks_ref.npy', np.zeros((nz, ny, nx), np.uint16))
    n = len(labels)
    wc = starts + (window - 1) / 2
    sh = np.stack([np.stack([np.interp(np.arange(n_t), wc, [field(w)[c] for w in range(len(starts))])
                             for c in range(2)], -1)] * n, 1) if n else np.zeros((n_t, 0, 2))
    np.savez(d / 'mask_shifts.npz', labels=np.asarray(labels, int), shifts=sh if saved is None else saved,
             shifts_z=np.zeros((n_t, n), np.float32), ok=np.ones((n_t, n), bool), overlap=np.zeros((n_t, n), bool),
             quality=np.ones((n_t, n), np.float32), centroids=np.zeros((n, 2)) if centroids is None else centroids)
    return d


def test_run_flow_shifts_and_carry_hop(tmp_path):
    """Carried masks move with the run's saved flow (linear between window middles, plus the jump offsets); a hop from
    run a to run b displaces a mask by a's shift minus b's at the same place."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import RunFlow, carry_hop
    off = np.zeros((20, 2), np.float32)
    off[12:] = (3, 0)
    a = RunFlow(_flow_run(tmp_path / 'a', 0, 20, lambda w: (w, -1.0), offsets=off))
    c = np.array([[1, 10, 10], [1, 11, 10], [2, 10, 11]])
    sxy, sz = a.shifts([c, c + 5], [2, 4, 14, 19])
    # window middles 2, 7, 12, 17: dy = w at the middles, linear between, constant beyond; dx = -1; offsets from 12
    np.testing.assert_allclose(sxy[:, 0, 0], [0, 0.4, 2.4 + 3, 3 + 3], atol=1e-3)
    np.testing.assert_allclose(sxy[:, :, 1], -1, atol=1e-3)
    np.testing.assert_allclose(sxy[:, 0], sxy[:, 1])
    assert np.all(sz == 0)
    b = RunFlow(_flow_run(tmp_path / 'b', 10, 30, lambda w: (0.5, 0.5)))
    d = carry_hop(a, b, [c], [12, 13])
    np.testing.assert_allclose(d[0], [0, np.median([2 + 3 - 0.5, 2.2 + 3 - 0.5]), -1.5], atol=1e-3)


def test_carry_unlinked_masks(tmp_path):
    """A neuron only the first run segmented is carried into the next runs (up to max_runs hops), where the landmarks
    (neurons both runs segmented) agree with the flow; not where a segmented mask already sits."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import carry_unlinked_masks
    bounds = [(0, 10, 0, 20), (10, 20, 10, 30), (20, 30, 20, 40)]
    ranges = [(0, 15), (15, 25), (25, 40)]
    shape = (4, 32, 32)
    # landmarks: 4 neurons (globals 1-4) at the four corners in every run, 2x2x2 boxes; neuron 5 only in run 0
    corners = [(5, 5), (5, 25), (25, 5), (25, 25)]
    box = lambda z, y, x: np.array([(z + i, y + j, x + k) for i in range(2) for j in range(2) for k in range(2)])
    lm = [box(1, y, x) for y, x in corners]
    lone = box(1, 14, 14)

    def setup(with_blocker=False, saved_off=0.0):
        seg_dirs, labels_of, global_of, placed, refs = [], [], [], [], []
        for k, (_, _, ra, rb) in enumerate(bounds):
            labs = [1, 2, 3, 4] + ([5] if k == 0 or (with_blocker and k == 1) else [])
            n_t = rb - ra
            saved = np.zeros((n_t, len(labs), 2))
            if k == 0:
                saved[:, :4] = saved_off   # run 0's own shifts of the landmarks disagree with run 1's flow
            seg_dirs.append(_flow_run(tmp_path / f'{with_blocker}{saved_off}' / f's{k}', ra, rb, lambda w: (0.0, 0.0),
                                      labels=labs, centroids=np.array([[y, x] for y, x in corners] + [[14, 14]] *
                                                                      (len(labs) - 4), float), saved=saved))
            pl = {i + 1: lm[i] for i in range(4)}
            if 5 in labs:
                pl[5] = lone if k == 0 else box(1, 14, 14) + [0, 0, 0]   # run 1 segmented another neuron there
            ref = np.zeros(shape, np.uint16)
            for lab, cc in pl.items():
                ref[tuple(cc.T)] = lab
            g = np.zeros(6, np.int64)
            g[1:5] = [1, 2, 3, 4]
            if 5 in labs:
                g[5] = 5 if k == 0 else 6
            labels_of.append(np.array(labs))
            global_of.append(g)
            placed.append(pl)
            refs.append(ref)
        return seg_dirs, labels_of, global_of, placed, refs

    args = setup()
    out, stats = carry_unlinked_masks(args[0], bounds, ranges, *args[1:], max_runs=2)
    assert [c['globals'] for c in out] == [[], [5], [5]] and [c['hops'] for c in out] == [[], [1], [2]]
    assert out[1]['labels'] == [5] and np.array_equal(np.sort(out[1]['coords'][0], 0), np.sort(lone, 0))
    assert (args[4][1][tuple(lone.T)] == 5).all() and stats['carried'] == 2
    out, _ = carry_unlinked_masks(args[0], bounds, ranges, *setup()[1:], max_runs=1)
    assert [c['globals'] for c in out] == [[], [5], []]
    # a segmented mask (unlinked, its own neuron) on the spot: not placed there (nor carried on from there)
    args = setup(with_blocker=True)
    out, stats = carry_unlinked_masks(args[0], bounds, ranges, *args[1:], max_runs=2)
    assert out[1]['globals'] == [] and stats['crowded'] >= 1
    # the landmarks disagree with the flow by 2 px: no hop from run 0
    args = setup(saved_off=2.0)
    out, stats = carry_unlinked_masks(args[0], bounds, ranges, *args[1:], max_runs=2)
    assert out[1]['globals'] == [] and stats['refused'] >= 1
    # rescue: a candidate object (StarDist below its threshold) 1 px from the carried place in run 1 is placed
    # instead of the carried shape; one 4 px away is not used
    args = setup()
    obj = box(1, 15, 14)
    far = box(1, 14, 18)
    cands = [None, dict(prob=np.array([0.4]), cent=obj.mean(0)[None], coords=[obj]),
             dict(prob=np.array([0.4]), cent=far.mean(0)[None], coords=[far])]
    out, stats = carry_unlinked_masks(args[0], bounds, ranges, *args[1:], max_runs=2, candidates=cands)
    assert out[1]['rescued'] == [True] and np.array_equal(np.sort(out[1]['coords'][0], 0), np.sort(obj, 0))
    assert out[2]['rescued'] == [False] and stats['rescued'] == 1


def test_link_across_gaps(tmp_path):
    """A neuron with one identity in run 0 and another in run 2, missing from run 1, is joined into one identity when
    each, carried with the flow, lands on the other (and only on it); not when it lands > 2 px away, nor when two
    candidates are that close."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import link_across_gaps
    bounds = [(0, 10, 0, 20), (10, 20, 10, 30), (20, 30, 20, 40)]
    ranges = [(0, 15), (15, 25), (25, 40)]
    box = lambda z, y, x: np.array([(z + i, y + j, x + k) for i in range(2) for j in range(2) for k in range(2)])
    corners = [(5, 5), (5, 25), (25, 5), (25, 25)]

    def setup(name, late_at=(14, 14), extra=None):
        seg_dirs, labels_of, global_of, placed = [], [], [], []
        for k, (_, _, ra, rb) in enumerate(bounds):
            pl = {i + 1: box(1, y, x) for i, (y, x) in enumerate(corners)}
            g = [0, 1, 2, 3, 4]
            if k == 0:
                pl[5] = box(1, 14, 14); g.append(5)
            if k == 2:
                pl[5] = box(1, *late_at); g.append(6)
                if extra is not None:
                    pl[6] = box(1, *extra); g.append(7)
            labs = sorted(pl)
            seg_dirs.append(_flow_run(tmp_path / name / f's{k}', ra, rb, lambda w: (0.0, 0.0), labels=labs,
                                      centroids=np.array([pl[l][:, 1:].mean(0) for l in labs])))
            labels_of.append(np.array(labs))
            global_of.append(np.array(g, np.int64))
            placed.append(pl)
        return seg_dirs, labels_of, global_of, placed

    args = setup('same')
    joined = link_across_gaps(args[0], bounds, ranges, *args[1:], max_runs=2)
    assert joined == [(5, 6)] and args[2][2][5] == 5 and list(args[2][0]) == [0, 1, 2, 3, 4, 5]
    # carried over one run only: run 2 is out of reach
    args = setup('reach')
    assert link_across_gaps(args[0], bounds, ranges, *args[1:], max_runs=1) == []
    args = setup('far', late_at=(14, 17))
    assert link_across_gaps(args[0], bounds, ranges, *args[1:], max_runs=2) == [] and args[2][2][5] == 6
    args = setup('two', extra=(14, 16))
    assert link_across_gaps(args[0], bounds, ranges, *args[1:], max_runs=2) == []


def test_gap_linked_detections_keep_constant_crossfaded_fluorescence(tmp_path):
    import pandas as pd
    import zarr
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segments

    movie = np.full((20, 4, 32, 32), 100, np.uint16)
    movie[:, 1:3, 13:20, 13:20] += 1
    video = str(tmp_path / 'video.zarr')
    zarr.save(video, movie)
    out = tmp_path / 'runs'
    params = dict(motion_model='flow', anchor='middle')
    for k, (_, _, start, end) in enumerate(segment_bounds(0, 20, 10, 10)):
        d = _flow_run(out / f'segment_{k:02d}', start, end, lambda w: (0, 0), labels=[1], centroids=[[16, 16]])
        # Concentric 18- and 98-voxel detections have IoU below 0.3.
        radius = (1, 3)[k]
        mask = np.zeros(movie.shape[1:], np.uint16)
        span = slice(16 - radius, 17 + radius)
        mask[1:3, span, span] = 1
        np.save(d / 'masks_ref.npy', mask)
        pd.DataFrame(index=range(20)).to_hdf(d / 'tracks.h5', key='df')
        segments.write_run_provenance(d, segments.run_provenance(video, start, end, params))

    _, tracks = run_reference_segmentation_in_segments(video, 0, 20, out, segment_volumes=10, overlap=10,
                                                       carry_runs=2, n_workers=1, **params)
    with np.load(out / 'segments.npz') as manifest:
        assert not len(manifest['links_01']) and manifest['gap_links'].tolist() == [1]
        assert not any(key.startswith('carried_') for key in manifest)
    df = tracks.rename(columns={'volume': 'area'}, level=1)
    red, _ = segments.blend_segment_traces(out, df, None, movie, None, n_workers=1, **segments.DEFAULT_REFERENCE_TRACES)
    np.testing.assert_allclose(red[('neuron_001', 'intensity_image')], 18)
    for k in range(2):
        assert np.count_nonzero(load_reference_labels(out / f'segment_{k:02d}' / 'masks_ref_shared')) == 18


def _cached_mask_runs(tmp_path, masks):
    import pandas as pd
    import zarr
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segments

    movie = np.full((10 * len(masks), *masks[0].shape), 100, np.uint16)
    movie[:, :, 3:29, 4:29] += 1
    video = str(tmp_path / 'video.zarr')
    zarr.save(video, movie)
    out = tmp_path / 'runs'
    params = dict(motion_model='flow', anchor='middle', contact_gap=True)
    for k, (_, _, start, end) in enumerate(segment_bounds(0, len(movie), 10, 10)):
        mask = masks[k]
        labels = np.unique(mask[mask > 0])
        centres = [np.argwhere(mask == lab).mean(0)[1:] for lab in labels]
        d = _flow_run(out / f'segment_{k:02d}', start, end, lambda w: (0, 0), labels=labels, centroids=centres)
        np.save(d / 'masks_ref.npy', mask)
        pd.DataFrame(index=range(len(movie))).to_hdf(d / 'tracks.h5', key='df')
        segments.write_run_provenance(d, segments.run_provenance(video, start, end, params))

    def stitch(**kwargs):
        return run_reference_segmentation_in_segments(video, 0, len(movie), out, segment_volumes=10, overlap=10,
                                                      n_workers=1, **params, **kwargs)
    return movie, out, stitch


@pytest.mark.parametrize('layout', ['axial', 'crowded'])
def test_gap_links_use_common_voxels_or_keep_separate_traces(tmp_path, layout, caplog):
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segments

    a, b = np.zeros((2, 4, 32, 32), np.uint16)
    if layout == 'axial':
        a[:3, 15:18, 15:18] = 1
        b[0, 15:18, 12:21] = 1
    else:
        a[1:3, 13:16, 8:21] = 1
        a[1:3, 17:20, 12:25] = 2
        b[1:3, 6:27, 13:16] = 1
        b[1:3, 6:27, 17:20] = 2
    movie, out, stitch = _cached_mask_runs(tmp_path, [a, b])
    _, tracks = stitch(carry_runs=2)
    df = tracks.rename(columns={'volume': 'area'}, level=1)
    red, _ = segments.blend_segment_traces(out, df, None, movie, None, n_workers=1, **segments.DEFAULT_REFERENCE_TRACES)
    shared = [load_reference_labels(out / f'segment_{k:02d}' / 'masks_ref_shared') for k in range(2)]
    with np.load(out / 'segments.npz') as manifest:
        assert not len(manifest['links_01']) and not any(key.startswith('carried_') for key in manifest)
        if layout == 'axial':
            # The bottom plane of the template falls outside the second run. Cut it in both.
            assert manifest['gap_links'].tolist() == [1]
            np.testing.assert_allclose(red['neuron_001', 'intensity_image'], 18)
            np.testing.assert_array_equal(np.argwhere(shared[0] == 1) - [1, 0, 0], np.argwhere(shared[1] == 1))
        else:
            assert len(manifest['gap_links']) == 0 and manifest['n_global'] == 4
            np.testing.assert_array_equal(shared, [a, b])
            assert 'gap link' in caplog.text.lower()
            for g, size in enumerate([78, 78, 126, 126], 1):
                name = f'neuron_{g:03d}'
                present = tracks[name, 'raw_segmentation_id'].notna()
                assert present.any() and not present.all()
                np.testing.assert_allclose(red[name, 'intensity_image'], np.where(present, size, 0))


def test_gap_link_cannot_claim_overlap_released_by_a_larger_neighbour(tmp_path):
    a, b = np.zeros((2, 4, 32, 32), np.uint16)
    a[1:3, 15:18, 10:23] = 1
    b[1:3, 6:27, 15:18] = 1
    # The neighbour can afford to lose its disputed voxels. For the proposed gap link
    # those same voxels are more than half of its horizontal template.
    b[1:3, 11:27, 19:31] = 2
    b[1:3, 10:22, 6:14] = 2
    _, out, stitch = _cached_mask_runs(tmp_path, [a, b])
    stitch(carry_runs=2)
    with np.load(out / 'segments.npz') as manifest:
        assert not len(manifest['gap_links']) and manifest['n_global'] == 3
    for k, mask in enumerate([a, b]):
        np.testing.assert_array_equal(load_reference_labels(out / f'segment_{k:02d}' / 'masks_ref_shared'), mask)


def test_only_incompatible_boundary_of_gap_link_chain_is_split(tmp_path):
    a, b, c = np.zeros((3, 3, 32, 32), np.uint16)
    a[0, 15:18, 13:20] = 1
    b[:, 15:18, 15:18] = 1
    c[2, 15:18, 11:22] = 1
    _, out, stitch = _cached_mask_runs(tmp_path, [a, b, c])
    stitch(carry_runs=2)
    # Opposite axial edges leave one common plane out of three. The first pair still fits.
    with np.load(out / 'segments.npz') as manifest:
        assert manifest['gap_links'].tolist() == [1]
        assert [manifest[f'global_of_{k:02d}'][1] for k in range(3)] == [1, 1, 2]
    first, middle, last = [load_reference_labels(out / f'segment_{k:02d}' / 'masks_ref_shared') for k in range(3)]
    np.testing.assert_array_equal(np.argwhere(first) + [1, 0, 0], np.argwhere(middle))
    np.testing.assert_array_equal(last, c)


@pytest.mark.parametrize('rescue', [False, True])
def test_carried_gap_link_keeps_the_common_voxels(tmp_path, rescue):
    masks = np.zeros((3, 4, 32, 32), np.uint16)
    for lab, (y, x) in enumerate([(5, 5), (5, 26), (26, 5), (26, 26)], 1):
        masks[:, 1:3, y-1:y+2, x-1:x+2] = lab
    masks[0, 1:3, 14:19, 14:19] = 5
    masks[2, 1:3, 13:20, 13:20] = 5
    # The middle run misses neuron 5. Its neighbour blocks the right edge of the carried template.
    masks[1, 1:3, 15:18, 19:22] = 5
    _, out, stitch = _cached_mask_runs(tmp_path, masks)
    options = {}
    if rescue:
        candidate = np.zeros_like(masks[1])
        candidate[1:3, 14:19, 15:18] = 1
        coords = np.argwhere(candidate)
        options['candidates'] = [None, dict(prob=[.4], cent=np.array([coords.mean(0)]), coords=[coords]), None]
    stitch(carry_runs=2, carry_kwargs=options)
    with np.load(out / 'segments.npz') as manifest:
        assert manifest['gap_links'].tolist() == [5]
        carried_label, g, hops, rescued = manifest['carried_01'][0]
        assert (g, hops, rescued) == (5, 1, rescue)
    expected = np.zeros_like(masks[0], dtype=bool)
    expected[1:3, 14:19, (15 if rescue else 14):18] = True
    for k, lab in enumerate([5, carried_label, 5]):
        shared = load_reference_labels(out / f'segment_{k:02d}' / 'masks_ref_shared')
        np.testing.assert_array_equal(shared == lab, expected)


@pytest.mark.parametrize('product', ['per_run', 'stitched', 'per_run_crc'])
def test_interrupted_restitch_keeps_finished_directory_masks(tmp_path, monkeypatch, product):
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from zipfile import ZipFile
    import zarr
    from wbfm.utils.external.utils_zarr import unzip_zarr
    from wbfm.utils.segmentation.util import utils_reference_segmentation as ref
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segments

    mask = np.zeros((4, 32, 32), np.uint16)
    mask[1:3, 10:15, 10:15] = 1
    _, out, stitch = _cached_mask_runs(tmp_path, [mask])
    stitched, _ = stitch()
    folder = Path(stitched)
    if product.startswith('per_run'):
        with np.load(out / 'segments.npz') as manifest:
            data = dict(manifest)
        archive = out / data['segment_masks'][0]
        folder = Path(unzip_zarr(str(archive)))
        archive.unlink()
        data['segment_masks'][0] = str(folder.relative_to(out))
        np.savez(out / 'segments.npz', **data)
    segments.validate_segment_manifest(out, 10)
    # Distinguish the prior store from the replacement even when all new frames are written.
    previous = zarr.open(str(folder), mode='r+')
    previous[0] = 7
    expected = previous[:]

    def interrupt(*args):
        raise InterruptedError('before first frame')

    with monkeypatch.context() as failed:
        if product == 'per_run_crc':
            verify = ZipFile.testzip
            def reject_mask_zip(archive):
                return '.zarray' if archive.filename.endswith('.zarr.zip.partial') else verify(archive)
            failed.setattr(ZipFile, 'testzip', reject_mask_zip)
        else:
            failed.setattr(ref, 'process_pool', ThreadPoolExecutor)
            if product == 'per_run':
                failed.setattr(ref, '_propagate_chunk', interrupt)
            else:
                failed.setattr(segments, '_relabel_chunk', interrupt)
        with pytest.raises(OSError, match='CRC check|before first frame'):
            stitch()
    np.testing.assert_array_equal(zarr.open(str(folder), mode='r')[:], expected)
    stitch()
    if product.startswith('per_run'):
        assert not folder.exists()
        with zarr.ZipStore(str(archive), mode='r') as store:
            np.testing.assert_array_equal(zarr.open(store, mode='r')[0], mask)
    else:
        np.testing.assert_array_equal(zarr.open(str(folder), mode='r')[0], mask)


def test_carry_through_the_segment_runner(tmp_path, fake_stardist):
    """With carry_runs, carried masks (if any) get their own labels in their run, with the neuron's global label in the
    stitched label video and tracks; the run's other outputs are as without."""
    import zarr
    from wbfm.tests.unit_tests.test_reference_segmentation_z import _volumes
    vols = _volumes(n_t=40, jump_at=1000, activity=0.6)
    video = str(tmp_path / 'video.zarr')
    z = zarr.open(video, mode='w', shape=vols.shape, chunks=(1,) + vols.shape[1:], dtype=np.uint16)
    z[:] = vols.astype(np.uint16)
    out = tmp_path / 'refseg'
    masks_fname, tracks = run_reference_segmentation_in_segments(
        video, 0, 40, out, segment_volumes=10, overlap=10, n_workers=2, motion_model='flow', anchor='middle',
        link_volumes=4, flow_slabs=0, carry_runs=2)
    s = np.load(out / 'segments.npz')
    n_global = int(s['n_global'])
    names = sorted({c[0] for c in tracks.columns})
    assert len(names) == n_global
    m = zarr.open(masks_fname, mode='r')
    for t in (0, 14, 15, 25, 39):
        assert set(np.unique(np.asarray(m[t]))) - {0} <= set(range(1, n_global + 1))
    for k in range(len(s['bounds'])):
        if f'carried_{k:02d}' in s.files:
            c = s[f'carried_{k:02d}']
            labs = load_reference_labels(out / f'segment_{k:02d}' / 'masks_ref_shared')
            assert set(c[:, 0]) <= set(np.unique(labs)) and np.array_equal(s[f'global_of_{k:02d}'][c[:, 0]], c[:, 1])
            assert set(c[:, 2]) <= {1, 2}


def test_cached_runs_are_checked(tmp_path):
    """A cached segment run is reused only with the same settings (run_params.json), not silently with others."""
    import zarr
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import (run_provenance, check_cached_run,
                                                                                     write_run_provenance)
    d = tmp_path / 'segment_00'
    d.mkdir()
    video = str(tmp_path / 'v.zarr')
    zarr.open(video, mode='w', shape=(1, 1, 1, 1), dtype='uint16')

    def provenance(start, end, params):
        return run_provenance(video, start, end, params)

    with pytest.raises(ValueError, match='video'):
        check_cached_run(d, provenance(0, 300, dict(motion_model='flow')))
    p = provenance(0, 300, dict(motion_model='flow', n_workers=4, flow_chain='tree'))
    write_run_provenance(d, p)
    check_cached_run(d, provenance(0, 300, dict(motion_model='flow', n_workers=12, flow_chain='tree')))
    with pytest.raises(ValueError, match='flow_chain'):
        check_cached_run(d, provenance(0, 300, dict(motion_model='flow', flow_chain='time')))
    with pytest.raises(ValueError, match='end'):
        check_cached_run(d, provenance(0, 250, dict(motion_model='flow', flow_chain='tree')))
    # runs saved before an option was removed: reused where the saved value is today's behaviour
    write_run_provenance(d, provenance(0, 300, dict(motion_model='flow', epoch_volumes=None, epoch_step=100)))
    check_cached_run(d, provenance(0, 300, dict(motion_model='flow')))
    write_run_provenance(d, provenance(0, 300, dict(motion_model='flow', epoch_volumes=200)))
    with pytest.raises(ValueError, match='epoch_volumes'):
        check_cached_run(d, provenance(0, 300, dict(motion_model='flow')))


def test_removed_params_are_refused():
    from wbfm.utils.segmentation.util.utils_reference_segmentation import check_removed_params
    check_removed_params(dict(epoch_volumes=None, motion_model='flow'))
    with pytest.raises(ValueError, match='epoch_volumes'):
        check_removed_params(dict(epoch_volumes=200))
    check_removed_params(dict(segment_mask_shapes='shared', segment_link_gated=True, segment_blend_traces=None))
    for bad in (dict(segment_mask_shapes='per_segment'), dict(segment_shared_overlap='volume'),
                dict(segment_link_gated=False), dict(segment_blend_traces=False)):
        with pytest.raises(ValueError, match=next(iter(bad))):
            check_removed_params(bad)


@pytest.mark.parametrize('product', ['motion.npz', 'mask_shifts.npz', 'tracks.h5', 'masks_ref.npz',
                                     'flow.npz', 'ref_mean.npy'])
def test_reuse_plan_recomputes_damaged_first_pass(tmp_path, product):
    import zarr
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import (
        plan_reference_runs, run_provenance, write_run_provenance)
    movie = str(tmp_path / 'movie.zarr')
    zarr.save(movie, np.ones((4, 1, 2, 2), np.uint16))
    folder = tmp_path / 'segment_00'
    _write_empty_first_pass(folder, 0, 4, 4)
    carry = product == 'flow.npz'
    reid = product == 'ref_mean.npy'
    write_run_provenance(folder, run_provenance(movie, 0, 4, {}))
    args = (movie, 0, 4, tmp_path, 4, 3, 3, carry, reid, None, {})
    assert plan_reference_runs(*args)[1][0][2]
    (folder / product).write_bytes(b'truncated')
    assert not plan_reference_runs(*args)[1][0][2]
