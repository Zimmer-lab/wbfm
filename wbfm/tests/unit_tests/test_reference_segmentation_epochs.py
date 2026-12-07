"""
Epoch templates of the reference segmentation: masks are matched against references of parts of the recording,
placed where each mask's neighbourhood is in that part (mask_offsets_per_epoch), so that slowly deforming worms are
followed. Without deformation the result must equal matching against the full reference.
"""
import numpy as np
from scipy import ndimage

from wbfm.utils.segmentation.util.utils_reference_segmentation import (
    EPOCH_CHAINED, EPOCH_DIRECT, EPOCH_KEPT, epoch_reference_mips, epoch_split_volumes, mask_offsets_per_epoch,
    mask_shifts_per_window)

SHAPE = (160, 200)


def _blobs(seed=0, n=40):
    rng = np.random.default_rng(seed)
    img = np.zeros(SHAPE, dtype=np.float32)
    pts = np.stack([rng.integers(20, SHAPE[0] - 20, n), rng.integers(20, SHAPE[1] - 20, n)], 1)
    img[pts[:, 0], pts[:, 1]] = 100
    return ndimage.gaussian_filter(img, 2.0) + 5, pts.astype(float)


def _move_right_half(img, dy, dx):
    out = img.copy()
    moved = ndimage.shift(img, (dy, dx), order=1, mode='nearest')
    out[:, 100:] = moved[:, 100:]
    return out


def _tiles():
    centers = np.array([[80.0, 50.0], [80.0, 150.0]])
    return centers, np.array([True, True])


def test_epoch_mips_from_chunks():
    chunks = []
    for t0 in range(0, 400, 50):
        acc = np.full((2, 4, 4), float(t0), dtype=np.float32)
        acc[1] += 1   # max over z: plane 1
        chunks.append((t0, t0 + 50, acc * 50, np.full((2, 4, 4), 50.0, dtype=np.float32)))
    starts, ends, mips = epoch_reference_mips(chunks, 0, 400, epoch_volumes=200, epoch_step=100)
    assert list(starts) == [0, 100, 200] and list(ends) == [200, 300, 400]
    np.testing.assert_allclose(mips[:, 0, 0], [np.mean([0, 50, 100, 150]) + 1, np.mean([100, 150, 200, 250]) + 1,
                                               np.mean([200, 250, 300, 350]) + 1])


def test_offsets_follow_deformation():
    ref, pts = _blobs()
    epochs = np.array([ref, _move_right_half(ref, 2, -1), _move_right_half(ref, 5, -3)])
    off, q, link = mask_offsets_per_epoch(ref, epochs, pts, patch=32, search_radius=4)
    left, right = pts[:, 1] < 84, pts[:, 1] > 116
    np.testing.assert_allclose(off[:, left], 0)
    np.testing.assert_allclose(off[2, right], np.broadcast_to([5, -3], off[2, right].shape))
    np.testing.assert_allclose(off[1, right], np.broadcast_to([2, -1], off[1, right].shape))
    assert (link[:, left | right] == EPOCH_DIRECT).all()   # rigid moves: the full-reference patch still matches


def test_no_deformation_gives_the_full_reference_result():
    ref, pts = _blobs(1)
    centers, active = _tiles()
    n_w, window = 6, 5
    mips = np.stack([ndimage.shift(ref, (1, 2), order=1, mode='nearest')] * (n_w * window))
    starts = np.arange(0, n_w * window, window)
    tws = np.zeros((n_w, 2, 2))
    a, qa = mask_shifts_per_window(mips, starts, window, ref, pts, tws, centers, active, patch=32)
    b, qb = mask_shifts_per_window(mips, starts, window, ref, pts, tws, centers, active, patch=32,
                                   epoch_mips=np.stack([ref, ref]), epoch_centers=np.array([5.0, 25.0]),
                                   epoch_offsets=np.zeros((2, len(pts), 2)))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(qa, qb)
    np.testing.assert_allclose(np.nanmedian(a[-1], axis=0), [1, 2])


def test_deformed_part_is_found_with_epoch_templates():
    """The right half of the worm moves 7 px late in the recording while the tiles see nothing; with the epoch
    templates, its masks end at the moved place (offset included once, not twice)."""
    ref0, pts = _blobs(2)
    late = _move_right_half(ref0, 0, 7)
    n_w, window = 8, 5
    mips = np.stack([ref0] * (4 * window) + [late] * (4 * window))
    starts = np.arange(0, n_w * window, window)
    centers, active = _tiles()
    tws = np.zeros((n_w, 2, 2))
    ep = np.stack([ref0, late])
    off, _, _ = mask_offsets_per_epoch(ref0, ep, pts, patch=32, search_radius=8)
    s, q = mask_shifts_per_window(mips, starts, window, ref0, pts, tws, centers, active, patch=32,
                                  search_radius=8, epoch_mips=ep, epoch_centers=np.array([10.0, 30.0]),
                                  epoch_offsets=off)
    right = pts[:, 1] > 120
    np.testing.assert_allclose(s[-1, right], np.broadcast_to([0, 7], s[-1, right].shape))
    np.testing.assert_allclose(s[0, right], 0)
    assert np.nanmin(q[-1, right]) > 0.9


def test_changed_neighbourhood_is_chained_then_unmatched():
    """A neighbourhood that changes gradually is followed epoch by epoch (chained); one that disappears is kept."""
    ref, pts = _blobs(3)
    rng = np.random.default_rng(0)
    other, _ = _blobs(4)
    # epochs drift away from the full reference: mix in another blob pattern step by step
    epochs = np.array([ref, 0.75 * ref + 0.25 * other, 0.45 * ref + 0.55 * other, 0.2 * ref + 0.8 * other])
    off, q, link = mask_offsets_per_epoch(ref, epochs, pts, patch=32, search_radius=4)
    assert (link[0] == EPOCH_DIRECT).all()
    assert (link[-1] != EPOCH_DIRECT).mean() > 0.5
    gone = mask_offsets_per_epoch(ref, np.array([ref, np.full_like(ref, 5.0) + rng.normal(0, 1, ref.shape)]),
                                  pts, patch=32)[2]
    assert (gone[1] == EPOCH_KEPT).mean() > 0.9


def test_split_volumes_at_uncertain_boundaries():
    link = np.array([[EPOCH_DIRECT, EPOCH_DIRECT],
                     [EPOCH_DIRECT, EPOCH_CHAINED],
                     [EPOCH_DIRECT, EPOCH_DIRECT]])
    # epochs of 200 volumes every 100: middles 99.5, 199.5, 299.5 -> boundaries 150, 250
    out = epoch_split_volumes(link, np.array([0, 100, 200]), np.array([200, 300, 400]))
    assert out == [[], [150, 250]]


def test_tracklets_split_before():
    import pandas as pd
    from wbfm.utils.tracklets.utils_identity_tracklets import tracklets_from_identity_tracks
    n = 12
    cols = pd.MultiIndex.from_product([['neuron_001', 'neuron_002'],
                                       ['z', 'x', 'y', 'likelihood', 'raw_segmentation_id', 'volume']])
    df = pd.DataFrame(1.0, index=np.arange(n), columns=cols)
    df.loc[5, ('neuron_002', 'z')] = np.nan   # absent in volume 5
    tr, g2t = tracklets_from_identity_tracks(df, split_before={'neuron_001': [4, 8], 'neuron_002': [5, 9]})
    assert len(g2t['neuron_001']) == 3 and len(g2t['neuron_002']) == 3   # 0-3, 4-7, 8-11 / 0-4, 6-8, 9-11
    runs = [tuple(np.flatnonzero(tr[t]['z'].notna().to_numpy())[[0, -1]]) for t in g2t['neuron_002']]
    assert runs == [(0, 4), (6, 8), (9, 11)]


def _fake_stardist(monkeypatch):
    """StarDist replaced by thresholding the reference (the pipeline wiring is tested, not the segmentation)."""
    from wbfm.utils.segmentation.util import utils_model, utils_pipeline
    monkeypatch.setattr(utils_pipeline, 'initialize_stardist_model', lambda *a, **k: None)
    monkeypatch.setattr(utils_model, 'segment_with_stardist_3d',
                        lambda vol, model: ndimage.label(vol > np.percentile(vol, 99.3))[0])
    monkeypatch.setattr(utils_pipeline, 'perform_post_processing_3d', lambda masks, *a, **k: masks)


def test_pipeline_with_and_without_epochs(tmp_path, monkeypatch):
    import zarr
    from wbfm.tests.unit_tests.test_reference_segmentation_z import _volumes
    from wbfm.utils.segmentation.util.utils_reference_segmentation import run_reference_segmentation
    _fake_stardist(monkeypatch)
    vols = _volumes(n_t=40, jump_at=1000, activity=0.2)
    video = str(tmp_path / 'video.zarr')
    z = zarr.open(video, mode='w', shape=vols.shape, chunks=(1,) + vols.shape[1:], dtype=np.uint16)
    z[:] = vols.astype(np.uint16)
    out = {}
    for name, kw in [('off', {}), ('on', dict(epoch_volumes=20, epoch_step=10))]:
        d = tmp_path / name
        run_reference_segmentation(video, 0, 40, d, n_workers=2, **kw)
        out[name] = np.load(d / 'mask_shifts.npz')
        assert (d / 'epoch_references.npz').exists() == (name == 'on')
    on, off = out['on'], out['off']
    assert on['epoch_link'].shape == (3, len(on['labels'])) and off['epoch_link'].shape == (0, len(off['labels']))
    assert list(on['epoch_starts']) == [0, 10, 20]
    # a static worm: the epoch templates give the same placement
    np.testing.assert_array_equal(on['labels'], off['labels'])
    assert np.nanmax(np.abs(on['shifts'] - off['shifts'])) <= 1.0
