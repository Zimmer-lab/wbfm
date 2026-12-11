"""Seed footprints (wbfm/utils/traces/seed_footprints.py): blur kernel, footprint fits, carrying and tracking seeds."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')

from wbfm.utils.traces import seed_footprints as sf  # noqa: E402

FAST = sf.SeedTrackingOptions(iterations=300, learning_rate=0.05)


def _blob(shape, centre, radii, amplitude, kernel=sf.BlurKernel()):
    """An ellipsoidal Gaussian (axis-aligned) blurred with the kernel, peak = amplitude."""
    from scipy.signal import fftconvolve
    zz, yy, xx = np.meshgrid(*[np.arange(s, dtype=float) for s in shape], indexing='ij')
    g = np.exp(-(((zz - centre[0]) / radii[0]) ** 2 + ((yy - centre[1]) / radii[1]) ** 2
                 + ((xx - centre[2]) / radii[2]) ** 2))
    g = fftconvolve(g, kernel.array(), mode='same')
    return amplitude * g / g.max()


def test_blur_kernel_is_normalised_and_separable():
    k = sf.BlurKernel().array()
    assert k.shape == (13, 25, 25)
    assert k.sum() == pytest.approx(1.0, rel=1e-5)
    assert np.unravel_index(np.argmax(k), k.shape) == (6, 12, 12)
    # separable: every plane is the same xy profile scaled
    ratio = k[4] / k[6]
    assert np.allclose(ratio, ratio[12, 12], rtol=1e-5)
    # a heavier tail puts more weight far from the centre
    heavy = sf.BlurKernel(tail_weight_z=0.9).array()
    assert heavy[0].sum() > k[0].sum()


def test_ellipsoid_from_points_follows_the_major_axis():
    yy, xx = np.meshgrid(np.arange(-6, 7), np.arange(-2, 3), indexing='ij')
    pts = np.c_[np.zeros(yy.size), yy.ravel(), xx.ravel()]
    radii, theta = sf.ellipsoid_from_points(pts)
    assert radii[1] > radii[2]                                 # major before minor
    assert abs(np.cos(theta)) == pytest.approx(1.0, abs=1e-6)  # major axis along y
    assert radii[0] == pytest.approx(np.sqrt(0.5))            # a single plane: the minimum
    # rotated by 90 degrees: major axis along x
    _, theta = sf.ellipsoid_from_points(pts[:, [0, 2, 1]])
    assert abs(np.sin(theta)) == pytest.approx(1.0, abs=1e-6)


def test_mask_shapes_reads_each_label():
    labels = np.zeros((3, 20, 20), np.int32)
    labels[1, 2:12, 4:7] = 1
    labels[0:3, 14:17, 10:19] = 2
    radii, theta = sf.mask_shapes(labels, [1, 2])
    assert radii.shape == (2, 3)
    assert abs(np.cos(theta[0])) > 0.99 and abs(np.sin(theta[1])) > 0.99
    assert radii[1, 0] > radii[0, 0]


def test_fit_recovers_overlapping_footprints():
    shape = (12, 60, 60)
    truth = np.array([[5.3, 20.4, 22.7], [5.8, 25.2, 26.1], [6.1, 42.6, 38.3]])
    amps = np.array([400., 250., 300.])
    radii = np.array([1.2, 2.5, 2.0])
    image = 100 + sum(_blob(shape, c, radii, a) for c, a in zip(truth, amps))
    start = truth + np.array([[0.4, -1.0, 0.8], [-0.3, 0.9, -0.7], [0.3, 1.1, 1.0]])
    fit = sf.fit_footprints(image, start, np.tile(radii, (3, 1)) * 1.2, np.zeros(3), (1.5, 2.5),
                            options=FAST, device='cpu')
    err = np.hypot(*(fit['c'][:, 1:] - truth[:, 1:]).T)
    assert err.max() < 0.3, err
    assert np.abs(fit['c'][:, 0] - truth[:, 0]).max() < 0.3
    assert fit['unexplained'] < 1e-3
    assert fit['S'].shape == (3, 13, 29, 29)
    assert np.allclose(fit['S'].max(axis=(1, 2, 3)), 1.0)
    assert (fit['box'] == np.round(start).astype(int)).all()
    assert np.allclose(fit['a'] / amps, 1, atol=0.15)


def test_fit_respects_the_limits():
    shape = (10, 50, 50)
    image = 50 + _blob(shape, (5, 25, 25), (1.2, 2.5, 2.5), 300)
    # starts 4 px away, may move only 1 px (per-footprint limits)
    fit = sf.fit_footprints(image, [[5, 25, 21]], [[1.2, 2.5, 2.5]], [0.0], np.array([[0.5, 1.0, 1.0]]),
                            options=FAST, device='cpu')
    assert np.abs(fit['c'][0] - [5, 25, 21]).max() <= 1.0 + 1e-4
    assert fit['c'][0, 2] > 21.9          # pulled towards the object, up to the limit


def test_fit_footprints_needs_footprints():
    with pytest.raises(ValueError, match='at least one'):
        sf.fit_footprints(np.zeros((4, 10, 10)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), (1, 1),
                          device='cpu')


def test_carry_seeds_fills_unusable_seeds_from_neighbours(monkeypatch):
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segs
    centres = np.array([[2, 10, 10], [2, 12, 10], [2, 10, 13], [2, 40, 40], [2, 11, 11.]])
    hops = np.array([[0, 1, 2], [0, 1, 2], [0, 1, 4], [1, 9, 9], [np.nan] * 3])
    monkeypatch.setattr(segs, 'carry_hop', lambda a, b, coords, vols: hops.copy())
    d = sf.carry_seeds(centres, None, None, [0], n_neighbours=3)
    assert np.allclose(d[:4], hops[:4])
    assert np.allclose(d[4], [0, 1, 2])        # median of the 3 nearest, not the far seed
    monkeypatch.setattr(segs, 'carry_hop', lambda a, b, coords, vols: np.full((len(coords), 3), np.nan))
    with pytest.raises(ValueError, match='No seed'):
        sf.carry_seeds(centres, None, None, [0])


def test_reacquire_mutual_nearest_within_the_radius():
    o = sf.SeedTrackingOptions(reacquire_radius=3.0)
    start = np.array([[2., 10, 10], [2., 30, 30], [2., 50, 50]])
    anchored = np.array([True, False, False])
    offsets = np.zeros((3, 3))
    centroids = np.array([[2., 10, 10], [2., 31.5, 30], [2., 50, 55]])  # seed 2's candidate is 5 px away
    own_index = {7: 0, 8: 1, 9: 2}
    adopted, last = {}, np.zeros(3, int)
    found = sf._reacquire(start, anchored, offsets, centroids, own_index, np.array([7, 8, 9]), np.array([7, 1, 2]),
                          adopted, last, 3, o)
    assert found == {1: (8, 'spatial')}
    assert anchored.tolist() == [True, True, False]
    assert np.allclose(start[1], [2, 31.5, 30]) and last[1] == 3 and adopted == {1: 8}
    # next run: the adopted identity anchors again, unless it jumped away from the flow prediction
    start = np.array([[2., 10, 10], [2., 31, 30], [2., 50, 50]])
    anchored = np.array([True, False, False])
    found = sf._reacquire(start, anchored, offsets, np.array([[2., 10, 10], [2., 31.2, 30]]), {7: 0, 8: 1},
                          np.array([7, 8]), np.array([7, 1, 2]), adopted, last, 4, o)
    assert found == {1: (8, 'adopt')}
    start = np.array([[2., 10, 10], [2., 31, 30], [2., 50, 50]])
    anchored = np.array([True, False, False])
    found = sf._reacquire(start, anchored, offsets, np.array([[2., 10, 10], [2., 60, 60]]), {7: 0, 8: 1},
                          np.array([7, 8]), np.array([7, 1, 2]), adopted, last, 5, o)
    assert found == {} and adopted == {}


def test_reacquire_skips_a_detection_closer_to_an_anchored_seed():
    o = sf.SeedTrackingOptions(reacquire_radius=3.0)
    start = np.array([[2., 10, 10], [2., 10, 12.5]])
    anchored = np.array([True, False])
    centroids = np.array([[2., 30, 30], [2., 10, 11]])         # detection 1: 1 px from seed 0, 1.5 px from seed 1
    found = sf._reacquire(start, anchored, np.zeros((2, 3)), centroids, {5: 0, 6: 1}, np.array([5, 6]),
                          np.array([1, 2]), {}, np.zeros(2, int), 1, o)
    assert found == {}


def _fake_refseg(tmp_path, shift):
    """Two runs of one recording; in run 1 the worm moved by shift (z, y, x); seed 3 is not detected in run 1 and
    a new object (identity 9) appears."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation import save_reference_labels
    shape = (10, 64, 64)
    cells = {1: (4.2, 15.3, 16.1), 2: (5.1, 18.6, 20.4), 3: (4.6, 44.2, 40.7), 4: (5.4, 30.2, 50.3)}
    new = (4.8, 52.0, 14.0)
    radii = (1.2, 2.4, 2.2)

    def labels(centres):
        L = np.zeros(shape, np.int32)
        zz, yy, xx = np.meshgrid(*[np.arange(s) for s in shape], indexing='ij')
        for lab, c in centres.items():
            inside = ((zz - c[0]) / 1.5) ** 2 + ((yy - c[1]) / 2.5) ** 2 + ((xx - c[2]) / 2.5) ** 2 <= 1
            L[inside & (L == 0)] = lab
        return L

    moved = {g: tuple(np.add(c, shift)) for g, c in cells.items()}
    images = [100 + sum(_blob(shape, c, radii, 300) for c in cells.values()),
              100 + sum(_blob(shape, c, radii, 300) for c in moved.values()) + _blob(shape, new, radii, 300)]
    runs = [labels(cells), labels({1: moved[1], 2: moved[2], 4: moved[4], 5: new})]
    for k, L in enumerate(runs):
        d = tmp_path / f'segment_{k:02d}'
        d.mkdir()
        save_reference_labels(d / 'masks_ref', L)
    lut1 = np.zeros(6, np.int64)
    lut1[[1, 2, 4, 5]] = [1, 2, 4, 9]
    np.savez(tmp_path / 'segments.npz', ranges=np.array([[0, 150], [150, 300]]),
             bounds=np.array([[0, 150, 0, 200], [150, 300, 100, 300]]),
             global_of_00=np.arange(5), global_of_01=lut1)
    return images, cells, moved


def test_track_seeds_follows_anchors_and_keeps_undetected_seeds(tmp_path, monkeypatch):
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segs
    shift = np.array([0.0, 1.5, -2.0])
    images, cells, moved = _fake_refseg(tmp_path, shift)
    monkeypatch.setattr(segs, 'RunFlow', lambda path: path)
    monkeypatch.setattr(segs, 'carry_hop', lambda a, b, coords, vols: np.tile(shift, (len(coords), 1)))
    out = tmp_path / 'out'
    seen = []
    footprints, qc = sf.track_seeds(tmp_path, lambda k: dict(red=images[k] / 2, green=images[k] / 2), out_dir=out,
                                    options=FAST, device='cpu',
                                    after_run=lambda k, fp, means: seen.append((k, fp['n_seed'], sorted(means))))
    assert seen == [(0, 4, ['green', 'red']), (1, 4, ['green', 'red'])]
    assert list(footprints) == [0, 1]
    f0, f1 = footprints[0], footprints[1]
    assert f0['gids'].tolist() == [1, 2, 3, 4] and f0['n_seed'] == 4
    truth0 = np.array([cells[g] for g in (1, 2, 3, 4)])
    assert np.hypot(*(f0['c'][:4, 1:] - truth0[:, 1:]).T).max() < 0.4
    truth1 = np.array([moved[g] for g in (1, 2, 3, 4)])
    assert np.hypot(*(f1['c'][:4, 1:] - truth1[:, 1:]).T).max() < 0.4
    # identity 9 is no seed: it gets a nuisance footprint (label 5 of run 1)
    assert f1['nuis_labels'].tolist() == [5] and len(f1['c']) == 5
    assert qc[1]['anchored'] == 3 and qc[1]['nuisance'] == 1 and qc[1]['merged_pairs'] == 0
    tracks = np.load(out / 'seed_tracks.npz')
    assert tracks['anchored_01'].tolist() == [True, True, False, True]
    saved = np.load(out / 'footprints_k01.npz')
    assert saved['S'].dtype == np.float16 and saved['S'].shape == (5, 13, 29, 29)
    assert (saved['shape'] == [10, 64, 64]).all()


def test_track_seeds_starts_at_run_zero(tmp_path):
    np.savez(tmp_path / 'segments.npz', ranges=np.zeros((2, 2)), bounds=np.zeros((2, 4)))
    with pytest.raises(ValueError, match='run 0'):
        sf.track_seeds(tmp_path, lambda k: {}, runs=[1])


def test_run_mean_images_leaves_out_voxels_outside_the_volume(tmp_path, monkeypatch):
    from wbfm.utils.traces import cnmf_demixing
    np.savez(tmp_path / 'motion.npz', start=10, end=17)
    vols = {t: np.full((2, 3, 3), float(t)) for t in range(10, 17)}
    vols[11][0, 0, 0] = np.nan
    for t in range(10, 17):
        vols[t][1, 2, 2] = np.nan

    def fake(run_dir, video, start=None, end=None):
        for t in range(start, end):
            yield vols[t]

    monkeypatch.setattr(cnmf_demixing, 'registered_run_volumes', fake)
    means = sf.run_mean_images(tmp_path, dict(red=np.zeros(1), green=np.zeros(1)), chunk=3)
    assert means['red'].dtype == np.float32
    assert means['red'][0, 1, 1] == pytest.approx(13.0)
    assert means['red'][0, 0, 0] == pytest.approx(np.mean([10, 12, 13, 14, 15, 16]))
    assert np.isnan(means['red'][1, 2, 2])


def test_options_from_dict():
    o = sf.SeedTrackingOptions.from_dict(dict(iterations=10, limit=[1, 2], kernel=dict(sigma_xy=2.0)))
    assert o.iterations == 10 and o.limit == (1.0, 2.0) and o.kernel.sigma_xy == 2.0
    assert sf.SeedTrackingOptions.from_dict(None) == sf.SeedTrackingOptions()
    with pytest.raises(ValueError, match='Unknown seed tracking options'):
        sf.SeedTrackingOptions.from_dict(dict(iters=10))
    for bad in (dict(iterations='abc'), dict(iterations=2.5), dict(anchor=1), dict(limit=[1, 2, 3]),
                dict(kernel=dict(sigma=1.0)), dict(learning_rate='fast')):
        with pytest.raises(ValueError, match='Invalid seed tracking options'):
            sf.SeedTrackingOptions.from_dict(bad)


def test_summed_video_sources_are_opened_as_such(monkeypatch):
    from wbfm.utils.external import utils_zarr
    summed = utils_zarr.SummedZarrVideos('/x/red.zarr', '/x/green.zarr')
    opened = []
    monkeypatch.setattr(utils_zarr, 'zarr_reader_folder_or_zipstore', lambda v: opened.append(v) or 'video')
    assert sf.is_video_source(summed) and sf.is_video_source('/x/red.zarr') and not sf.is_video_source(np.zeros(1))
    assert sf.open_video(summed) == 'video' and opened == [summed]        # the source itself, not its repr
    assert sf.open_video('/x/red.zarr') == 'video' and opened[-1] == '/x/red.zarr'
    array = np.zeros(3)
    assert sf.open_video(array) is array
