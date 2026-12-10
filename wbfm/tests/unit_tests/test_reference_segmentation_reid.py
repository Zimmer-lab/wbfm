"""Re-ID check of the segment links (utils_reference_segmentation_reid): the combination rule, and the segment-wise
run with stand-in matchers (the SuperGlue / Barlow networks are not needed)."""
import numpy as np
import pytest

from wbfm.utils.segmentation.util.utils_reference_segmentation_reid import combine_links, segment_frames


def test_combine_links_rule():
    iou = [(1, 11, 0.8), (2, 12, 0.7), (3, 13, 0.6)]
    # both methods confirm 1 and 2, one contradicts 3 (flag only), both link the IoU-unlinked 4 to the free 14
    reid = {'sg': {(1, 11): 6, (2, 12): 5, (3, 19): 6, (4, 14): 5},
            'bt': {(1, 11): 7, (2, 12): 7, (4, 14): 6}}
    links, source, flagged = combine_links(iou, reid, {'sg': 4, 'bt': 5})
    assert links == [(1, 11, 0.8), (2, 12, 0.7), (3, 13, 0.6), (4, 14, -1.0)]
    assert source == {1: 'iou', 2: 'iou', 3: 'iou', 4: 'reid'}
    assert set(flagged) == {3} and 'sg' in flagged[3]
    # too few votes: no re-ID link
    links, source, _ = combine_links(iou, {'sg': {(4, 14): 3}, 'bt': {(4, 14): 7}}, {'sg': 4, 'bt': 5})
    assert 4 not in source
    # the methods disagree with each other: no re-ID link
    links, source, _ = combine_links(iou, {'sg': {(4, 14): 6}, 'bt': {(4, 15): 7}}, {'sg': 4, 'bt': 5})
    assert 4 not in source
    # a free partner only: 4 -> 13 is held by the IoU link of 3 (which re-ID does not contest) -> not added
    links, source, _ = combine_links(iou, {'sg': {(4, 13): 6}, 'bt': {(4, 13): 7}}, {'sg': 4, 'bt': 5})
    assert 4 not in source and (3, 13, 0.6) in links


def test_combine_links_overrides_a_swap():
    iou = [(1, 11, 0.5), (2, 12, 0.4), (3, 13, 0.9)]
    reid = {'sg': {(1, 12): 6, (2, 11): 6, (3, 13): 6}, 'bt': {(1, 12): 7, (2, 11): 7, (3, 13): 7}}
    links, source, flagged = combine_links(iou, reid, {'sg': 4, 'bt': 5})
    assert {(a, b) for a, b, _ in links} == {(1, 12), (2, 11), (3, 13)}
    assert source[3] == 'iou' and source[1] in ('reid_override', 'reid') and source[2] in ('reid_override', 'reid')
    assert 3 not in flagged and {1, 2} <= set(flagged)
    # one method only, contradicting: kept and flagged
    links, source, flagged = combine_links(iou, {'sg': {(1, 12): 6}}, {'sg': 4})
    assert links == iou and set(source.values()) == {'iou'} and set(flagged) == {1}


@pytest.mark.parametrize('order', [(1, 2, 3), (3, 1, 2)])
def test_unanimous_reid_permutation_is_independent_of_vote_order(order):
    partners = {1: 12, 2: 13, 3: 11}
    votes = {(a, partners[a]): 5 for a in order}
    iou = [(a, a + 10, 0.6) for a in order]
    links, source, flagged = combine_links(iou, {'sg': votes, 'bt': votes}, {'sg': 4, 'bt': 5})
    assert {a: b for a, b, _ in links} == partners
    assert set(source.values()) == {'reid_override'} and set(flagged) == set(partners)


def test_ambiguous_votes_cannot_override_a_valid_iou_partner():
    iou = [(1, 11, 0.7)]
    methods = {'sg': {(1, 12): 3, (1, 13): 3}, 'bt': {(1, 13): 7}}
    links, source, _ = combine_links(iou, methods, {'sg': 3, 'bt': 4})
    assert links == iou and source == {1: 'iou'}


def test_short_run_does_not_duplicate_frame_votes(tmp_path):
    shape = (3, 5, 5)
    mask = np.ones(shape, np.uint16)
    np.save(tmp_path / 'masks_ref.npy', mask)
    np.save(tmp_path / 'ref_mean.npy', np.zeros(shape))
    np.savez(tmp_path / 'motion.npz', start=0)
    np.savez(tmp_path / 'mask_shifts.npz', labels=[1], shifts=np.zeros((3, 1, 2)))
    movie = [np.full(shape, t) for t in (1, 2, 3)]
    frames = segment_frames(tmp_path, movie)
    raw = [float(vol.flat[0]) for vol, _ in frames[1:]]
    assert len(set(raw)) == len(raw) and len(raw) <= len(movie)


@pytest.mark.parametrize('gain,expected_gain', [(0.0236, 255), (200, 200)])
def test_superglue_preserves_normalized_contrast(monkeypatch, gain, expected_gain):
    from types import SimpleNamespace
    from wbfm.utils.neuron_matching.class_reference_frame import ReferenceFrame
    from wbfm.utils.segmentation.util.utils_reference_segmentation_reid import superglue_votes

    volume = np.linspace(0, 1, 64, dtype=np.float32).reshape(1, 8, 8)
    frames = [(volume, np.array([[0, 3, 3]]))]
    images = []

    def encode(frame):
        images.append(frame.get_uint8_data())
        frame.all_features = np.ones((1, 4))

    monkeypatch.setattr(ReferenceFrame, 'encode_neurons_using_2d_network', encode)
    model = SimpleNamespace(eval=lambda: None, superglue=SimpleNamespace(match_and_output_list=lambda _: [(0, 0, 1)]))
    assert superglue_votes(frames, frames, model=model, alpha=gain) == {(0, 0): 1}
    for image in images:
        assert image.dtype == np.uint8
        np.testing.assert_array_equal(image, (expected_gain * volume).astype(np.uint8))
    # A dim integer recording and its fractional reference still use the camera-count scale.
    images.clear()
    superglue_votes(frames, frames, model=model, alpha=gain, source_dtype=np.uint16)
    np.testing.assert_array_equal(images[0], (gain * volume.astype(np.uint16)).astype(np.uint8))


def test_small_barlow_ensemble_can_confirm_a_link(tmp_path, monkeypatch):
    from wbfm.utils.segmentation.util import utils_reference_segmentation_reid as reid
    np.savez(tmp_path / 'mask_shifts.npz', labels=[11, 12])
    monkeypatch.setattr(reid, 'segment_frames', lambda *args: [])
    matchers = {'barlow': lambda *_: {(0, 0): 3, (1, 1): 2},
                'superglue': lambda *_: {(0, 0): 6, (1, 1): 6}}
    links, _, _, _ = reid.reid_links_between_segments(tmp_path, tmp_path, None, [], matchers=matchers,
                                                       networks=['one', 'two', 'three'])
    assert links == [(11, 11, -1.0)]


@pytest.fixture
def fake_stardist(monkeypatch):
    from wbfm.tests.fixtures.reference_detector import install_synthetic_detector
    install_synthetic_detector(monkeypatch)


def _nearest(frames_a, frames_b, swap=False):
    """Stand-in matcher: mask rows matched by nearest reference centroid (all frame pairs agree); optionally the
    partners of the first two matched rows of A are swapped."""
    ca, cb = frames_a[0][1], frames_b[0][1]
    d = np.linalg.norm(ca[:, None] - cb[None], axis=2)
    pairs = [(i, int(d[i].argmin())) for i in range(len(ca)) if d[i].min() < 2]
    if swap:
        (i0, j0), (i1, j1) = pairs[0], pairs[1]
        pairs[0], pairs[1] = (i0, j1), (i1, j0)
    return {p: len(frames_a) for p in pairs}


def test_segments_with_reid_check(tmp_path, fake_stardist):
    import zarr
    from wbfm.tests.unit_tests.test_reference_segmentation_z import _volumes
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import \
        run_reference_segmentation_in_segments
    vols = _volumes(n_t=40, jump_at=1000, activity=0.2)
    video = str(tmp_path / 'video.zarr')
    z = zarr.open(video, mode='w', shape=vols.shape, chunks=(1,) + vols.shape[1:], dtype=np.uint16)
    z[:] = vols.astype(np.uint16)
    res = {}
    for name, swap in (('agree', False), ('swap', True)):
        out = tmp_path / name
        matchers = {'a': lambda x, y, s=swap: _nearest(x, y, s), 'b': lambda x, y, s=swap: _nearest(x, y, s)}
        run_reference_segmentation_in_segments(video, 0, 40, out, segment_volumes=20, overlap=4, n_workers=2,
                                               link_reid=['a', 'b'],
                                               reid_kwargs=dict(matchers=matchers, min_votes={'a': 4, 'b': 4}))
        res[name] = np.load(out / 'segments.npz')
    s = res['agree']
    n0 = len(np.load(tmp_path / 'agree' / 'segment_00' / 'mask_shifts.npz')['labels'])
    assert len(s['links_01']) >= 0.9 * n0
    assert np.all(s['link_source_01'][:, 1] <= 1) and len(s['link_flagged_01']) == 0   # no override, no conflict
    s2 = res['swap']
    assert (s2['link_source_01'][:, 1] > 0).sum() >= 1 and len(s2['link_flagged_01']) >= 2
    # the swapped pair is linked the re-ID way round
    l1 = {int(a): int(b) for a, b, _ in s['links_01']}
    l2 = {int(a): int(b) for a, b, _ in s2['links_01']}
    changed = [a for a in l1 if l2.get(a) != l1[a]]
    assert len(changed) == 2
    a0, a1 = changed
    assert l2[a0] == l1[a1] and l2[a1] == l1[a0]
    # segment_frames: reference + 5 volumes, rows = mask labels
    fr = segment_frames(tmp_path / 'agree' / 'segment_00', zarr.open(video, mode='r'))
    assert len(fr) == 6 and all(p.shape == (n0, 3) for _, p in fr) and fr[0][0].shape == vols.shape[1:]


@pytest.mark.parametrize('channel', ['summed', 'green', 'red'])
def test_project_superglue_encodes_selected_signal(tmp_path, monkeypatch, fake_stardist, channel):
    from concurrent.futures import ThreadPoolExecutor
    from functools import partial
    from types import SimpleNamespace
    import zarr
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.neuron_matching.class_reference_frame import ReferenceFrame
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util import utils_reference_segmentation as ref
    from wbfm.utils.segmentation.util import utils_reference_segmentation_reid as reid

    sp = make_synthetic_project(tmp_path, num_frames=12, shape_xy=(48, 48))
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    seg, prep = cfg.get_segmentation_config(), cfg.get_preprocessing_config()
    seg.config.update(segmentation_type='reference_propagation',
                      reference_segmentation_params=dict(segment_volumes=6, segment_overlap=4, segment_parallel_runs=1,
                                                         n_workers=1, track_z=False, flow_slabs=0, min_tile_quality=-1,
                                                         segment_link_reid=['superglue'], write_identity_tracks=False))
    cfg.config['dataset_params']['segment_and_track_on_green_channel'] = channel == 'green'
    seg.config['segmentation_params']['sum_red_and_green_channels'] = channel == 'summed'
    prep.config.update(alpha_red={'green': 5080, 'summed': 0.0236, 'red': 1.0}[channel], alpha_green=200)
    volume = zarr.open(str(sp.project_dir / 'dat' / 'green.zarr'), mode='r')[0].astype(np.float32)
    movie = np.stack([volume / volume.max()] * 12)
    movie[6:] *= 0.5
    for color, scale in [('red', 0.75 if channel == 'summed' else 1), ('green', 1)]:
        zarr.save(str(sp.project_dir / 'dat' / f'{color}.zarr'), scale * movie)

    peaks, levels = set(), set()

    def compute(image, keypoints):
        assert image.dtype == np.uint8
        peaks.add(int(image.max()))
        levels.add(np.unique(image).size)
        return keypoints, np.ones((len(keypoints), 4), dtype=np.float32)

    model = SimpleNamespace(eval=lambda: None, superglue=SimpleNamespace(match_and_output_list=lambda _: []))
    monkeypatch.setattr(ReferenceFrame, 'get_default_base_2d_encoder', lambda _: SimpleNamespace(compute=compute))
    monkeypatch.setattr(reid, 'superglue_votes', partial(reid.superglue_votes, model=model))
    monkeypatch.setattr(ref, 'process_pool', lambda *args, **kw: ThreadPoolExecutor(1))
    ref.segment_video_using_reference(prep, seg, cfg, cpu_limit=1)
    # A two-fold difference in the original frames must survive the shared 8-bit conversion.
    peak = max(peaks)
    assert max(levels) > 16
    assert peak >= 150 and any(abs(2 * p - peak) <= 2 for p in peaks)
    if channel == 'green':
        assert peak == pytest.approx(200, abs=1)
