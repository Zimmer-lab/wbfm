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


@pytest.fixture
def fake_stardist(monkeypatch):
    from scipy import ndimage
    from wbfm.utils.segmentation.util import utils_model, utils_pipeline
    monkeypatch.setattr(utils_pipeline, 'initialize_stardist_model', lambda *a, **k: None)
    monkeypatch.setattr(utils_model, 'segment_with_stardist_3d',
                        lambda vol, model: ndimage.label(vol > np.percentile(vol, 99.3))[0])
    monkeypatch.setattr(utils_pipeline, 'perform_post_processing_3d', lambda masks, *a, **k: masks)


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
