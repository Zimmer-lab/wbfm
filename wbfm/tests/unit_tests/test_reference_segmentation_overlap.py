"""
Overlap check of the propagated masks (place_masks_without_overlap / propagate_masks_to_zarr): moved masks that land
on each other must not share voxels, and masks that mostly overlap are left out of that volume.
"""
import numpy as np
import zarr

from wbfm.utils.segmentation.util.utils_reference_segmentation import place_masks_without_overlap, \
    propagate_masks_to_zarr, tracks_from_propagation

SHAPE = (4, 40, 40)


def _two_masks():
    m = np.zeros(SHAPE, dtype=np.uint16)
    m[1:3, 5:11, 5:11] = 1      # 72 voxels
    m[1:3, 5:11, 25:31] = 2     # 72 voxels, 20 px to the right
    return m


def _coords(m):
    from skimage.measure import regionprops
    props = regionprops(m)
    return [p.coords for p in props], [p.label for p in props]


def test_no_overlap_leaves_masks_unchanged():
    m = _two_masks()
    coords, labels = _coords(m)
    vol, dropped, n_vox = place_masks_without_overlap(coords, labels, np.zeros((2, 2)), np.ones(2, bool), SHAPE)
    np.testing.assert_array_equal(vol, m)
    assert not dropped.any()
    np.testing.assert_array_equal(n_vox, [72, 72])


def test_partial_overlap_removes_shared_voxels_from_both():
    m = _two_masks()
    coords, labels = _coords(m)
    shifts = np.array([[0.0, 0.0], [0.0, -24.0]])   # mask 2 now covers x 1-6: x 5-6 shared with mask 1 (x 5-10)
    vol, dropped, n_vox = place_masks_without_overlap(coords, labels, shifts, np.ones(2, bool), SHAPE)
    shared = (m[1:3, 5:11, 5:7] > 0)
    assert not dropped.any()
    assert (vol[1:3, 5:11, 5:7] == 0).all()                 # shared voxels belong to no mask
    np.testing.assert_array_equal(n_vox, [72 - shared.sum()] * 2)
    assert set(np.unique(vol)) == {0, 1, 2}


def test_mostly_overlapping_masks_are_left_out():
    m = _two_masks()
    coords, labels = _coords(m)
    shifts = np.array([[0.0, 0.0], [0.0, -20.0]])   # mask 2 lands exactly on mask 1
    vol, dropped, n_vox = place_masks_without_overlap(coords, labels, shifts, np.ones(2, bool), SHAPE)
    assert dropped.all()
    assert (vol == 0).all()
    np.testing.assert_array_equal(n_vox, [0, 0])


def test_dropping_one_mask_gives_its_overlap_back_to_the_other():
    m = np.zeros(SHAPE, dtype=np.uint16)
    m[1:3, 5:21, 5:21] = 1      # large: 512 voxels
    m[1:3, 30:34, 30:34] = 2    # small: 32 voxels
    coords, labels = _coords(m)
    shifts = np.array([[0.0, 0.0], [-20.0, -20.0]])   # the small mask lands inside the large one
    vol, dropped, n_vox = place_masks_without_overlap(coords, labels, shifts, np.ones(2, bool), SHAPE)
    np.testing.assert_array_equal(dropped, [False, True])
    np.testing.assert_array_equal(vol, m * (m == 1))  # the large mask keeps all its voxels
    np.testing.assert_array_equal(n_vox, [512, 0])


def test_masks_left_out_by_ok_do_not_count():
    m = _two_masks()
    coords, labels = _coords(m)
    shifts = np.array([[0.0, 0.0], [0.0, -20.0]])
    vol, dropped, n_vox = place_masks_without_overlap(coords, labels, shifts, np.array([True, False]), SHAPE)
    assert not dropped.any()
    np.testing.assert_array_equal(vol, m * (m == 1))


def test_propagation_returns_overlap_flags_and_tracks_use_them(tmp_path):
    m = _two_masks()
    n_t = 6
    shifts = np.zeros((n_t, 2, 2))
    shifts[3:, 1] = [0.0, -20.0]                      # from volume 3 on, mask 2 lands on mask 1
    ok = np.ones((n_t, 2), bool)
    out = str(tmp_path / 'masks.zarr')
    overlap, n_vox = propagate_masks_to_zarr(m, shifts, ok, out, 0, n_t, n_workers=2, chunk=2)
    assert not overlap[:3].any() and overlap[3:].all()
    z = zarr.open(out, mode='r')
    assert (np.asarray(z[4]) == 0).all() and (np.asarray(z[0]) == m).all()
    df = tracks_from_propagation(m, np.array([1, 2]), shifts, ok & ~overlap, np.ones((n_t, 2)), 0, n_t,
                                 n_voxels=n_vox)
    assert df[('neuron_001', 'x')].iloc[3:].isna().all() and df[('neuron_001', 'x')].iloc[:3].notna().all()
    np.testing.assert_array_equal(df[('neuron_002', 'volume')].iloc[:3], [72.0] * 3)


def test_mask_moved_mostly_out_of_the_volume_is_left_out():
    m = _two_masks()
    coords, labels = _coords(m)
    # mask 2 (x 25-30) moved 12 px right: x 37-42, only x 37-39 (half) inside -> 36 voxels kept, exactly 0.5: kept
    vol, dropped, n_vox = place_masks_without_overlap(coords, labels, np.array([[0.0, 0.0], [0.0, 12.0]]),
                                                      np.ones(2, bool), SHAPE)
    assert not dropped[1] and n_vox[1] == 36
    # 13 px: x 38-43, only x 38-39 inside -> 24 of 72 voxels: left out, the volume has no label 2
    vol, dropped, n_vox = place_masks_without_overlap(coords, labels, np.array([[0.0, 0.0], [0.0, 13.0]]),
                                                      np.ones(2, bool), SHAPE)
    assert dropped[1] and n_vox[1] == 0 and not (vol == 2).any()
    assert not dropped[0] and n_vox[0] == 72
    # the rule can be switched off
    _, dropped, n_vox = place_masks_without_overlap(coords, labels, np.array([[0.0, 0.0], [0.0, 13.0]]),
                                                    np.ones(2, bool), SHAPE, min_kept_fraction=0.0)
    assert not dropped[1] and n_vox[1] == 24
