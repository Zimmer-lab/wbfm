import json

import numpy as np
import pytest
from scipy import ndimage

from wbfm.utils.traces.cnmf_demixing import (cnmf_demix, prepare_mask_supports, registered_run_volumes,
                                             resolve_device)


def _overlapping_neurons(T=400, seed=0):
    """Three neurons whose blurred footprints overlap strongly (centres 4 px apart, sigma 2 px); per-neuron masks
    (footprint > 0.1) overlap too. Independent sparse traces, a slow background, noise."""
    rng = np.random.default_rng(seed)
    shape = (5, 40, 40)
    zz, yy, xx = np.meshgrid(*[np.arange(n) for n in shape], indexing='ij')
    centres = [(2, 20, 17), (2, 20, 21), (2, 16, 19)]
    fps = [np.exp(-((zz - c[0]) ** 2 / (2 * 0.8 ** 2) + ((yy - c[1]) ** 2 + (xx - c[2]) ** 2) / 8)) for c in centres]
    masks = np.stack([f > 0.1 for f in fps])
    truth = np.stack([np.convolve(rng.gamma(0.3, 3, T), np.exp(-np.arange(20) / 5))[:T] for _ in centres], 1) + 1
    bg = 1 + 0.3 * np.sin(np.arange(T) / 30)
    movie = np.stack([10 + 2 * bg[t] + sum(f * truth[t, k] * 10 for k, f in enumerate(fps))
                      + rng.normal(0, 0.5, shape) for t in range(T)]).astype(np.float32)
    return movie, masks, truth


def _corr(X, truth):
    return np.array([np.corrcoef(X[:, k], truth[:, k])[0, 1] for k in range(truth.shape[1])])


def test_recovers_overlapping_footprints_better_than_mask_sums():
    movie, masks, truth = _overlapping_neurons()
    assert (masks[0] & masks[1]).sum() > 20
    r = cnmf_demix(movie, masks, device='cpu', n_iter=30)
    r_sums, r_cnmf = _corr(r.mask_sums, truth), _corr(r.traces, truth)
    assert r_sums.max() < 0.95                       # the sums mix the neighbours
    assert r_cnmf.min() > 0.98
    assert np.all(r_cnmf > r_sums + 0.05)
    assert r.residual < 0.01
    assert not r.dropped.any() and np.isfinite(r.traces).all()
    # the footprints stay where the masks are (dilated)
    for j in range(3):
        fp = r.footprint_volume(j)
        assert fp[ndimage.binary_dilation(masks[j], iterations=2)].sum() > 0.99 * fp.sum()
    # more background components, also fine with refined footprints
    r2 = cnmf_demix(movie, masks, device='cpu', n_iter=30, n_background=2)
    assert r2.background.shape[1] == r2.background_traces.shape[1] == 2
    assert _corr(r2.traces, truth).min() > 0.97


def test_fixed_footprints_fit_also_beats_the_sums_here():
    movie, masks, truth = _overlapping_neurons()
    r = cnmf_demix(movie, masks, device='cpu', refine_footprints=False)
    assert np.all(_corr(r.traces, truth) > _corr(r.mask_sums, truth))


@pytest.mark.parametrize('refine', [True, False])
@pytest.mark.parametrize('neuropil', [50., 100.])
def test_transient_in_mask_dimmer_than_neuropil(refine, neuropil):
    mask = np.zeros((1, 16, 16), bool)
    mask[:, 7:9, 7:9] = True
    movie = np.full((10,) + mask.shape, neuropil, np.float32)
    movie[:, mask] = 25.
    movie[5, mask] = 95.
    r = cnmf_demix(movie, mask.astype(np.uint16), dark_level=10., refine_footprints=refine, device='cpu')
    np.testing.assert_array_equal(r.mask_sums[[0, 5], 0], [60., 340.])
    assert not r.dropped.any()
    assert r.traces[5, 0] > r.traces[:, 0].mean()


def test_all_zero_fit_of_varying_mask_is_flagged():
    mask = np.zeros((1, 16, 16), bool)
    mask[:, 7:9, 7:9] = True
    movie = np.full((10, *mask.shape), 100., np.float32)
    movie[:, mask] = 5.
    movie[5, mask] = 9.  # below the dark level, so the nonnegative fit cannot follow it
    r = cnmf_demix(movie, mask.astype(np.uint16), dark_level=10., device='cpu')
    assert r.dropped[:, 0].all()
    assert np.isnan(r.traces[:, 0]).all()


def _full_volume_supports(masks, dilate_xy=2, dilate_z=1, ring=(3, 6), ring_exclusion=2):
    """prepare_mask_supports without bounding boxes: every dilation on the whole volume."""
    sq = lambda r: np.ones((1, 2 * r + 1, 2 * r + 1), bool)
    labels = np.unique(masks)
    labels = labels[labels > 0]
    near_any = ndimage.binary_dilation(masks > 0, structure=sq(ring_exclusion))
    parts = []
    for lab in labels:
        m = masks == lab
        d = ndimage.binary_dilation(m, structure=np.ones((2 * dilate_z + 1, 1, 1), bool))
        d = ndimage.binary_dilation(d, structure=sq(dilate_xy))
        r = ndimage.binary_dilation(m, structure=sq(ring[1])) & ~ndimage.binary_dilation(m, structure=sq(ring[0]))
        parts.append((d, m, r & ~near_any))
    union = np.any([d | r for d, _, r in parts], axis=0)
    voxels = np.nonzero(union)
    cols = lambda i: np.stack([p[i][voxels] for p in parts], 1)
    return voxels, cols(0), cols(1), cols(2)


def test_bounding_box_supports_equal_the_full_volume_version():
    rng = np.random.default_rng(3)
    shape = (6, 50, 60)
    masks = np.zeros(shape, np.uint16)
    centres = [(0, 1, 1), (5, 48, 58), (3, 25, 30), (3, 25, 35), (2, 10, 50), (4, 40, 8)]   # edges, touching
    for lab, (z, y, x) in enumerate(centres, start=1):
        sl = tuple(slice(max(c - h, 0), c + h + 1) for c, h in zip((z, y, x), (1, 2, 2)))
        masks[sl] = np.where(rng.random(masks[sl].shape) < 0.9, lab, masks[sl])
    masks[masks == 4] = 0
    masks[3, 25, 33:36] = 4        # a thin neuron next to neuron 3
    for kw in (dict(), dict(dilate_xy=1, dilate_z=0, ring=(2, 4), ring_exclusion=1)):
        sup = prepare_mask_supports(masks, **kw)
        voxels, support, in_mask, in_ring = _full_volume_supports(masks, **kw)
        assert all(np.array_equal(a, b) for a, b in zip(sup.voxels, voxels))
        assert np.array_equal(sup.support, support)
        assert np.array_equal(sup.in_mask, in_mask)
        assert np.array_equal(sup.in_ring, in_ring)
    # the same neurons as per-neuron masks (labels 1..K in their order)
    labels = np.unique(masks)[1:]
    per = prepare_mask_supports(np.stack([masks == lab for lab in labels]))
    sup0 = prepare_mask_supports(masks)
    assert all(np.array_equal(a, b) for a, b in zip(per.voxels, sup0.voxels))
    assert np.array_equal(per.support, sup0.support) and np.array_equal(per.in_ring, sup0.in_ring)
    assert list(per.labels) == list(range(1, len(labels) + 1))


def test_inputs_and_frames_outside_the_volume():
    movie, masks, truth = _overlapping_neurons(T=120)
    label_volume = np.zeros(masks.shape[1:], np.uint16)
    for k in range(3):
        label_volume[masks[k] & (label_volume == 0)] = k + 1
    a = cnmf_demix(movie, label_volume, device='cpu')
    b = cnmf_demix((v for v in movie), label_volume, device='cpu')     # a generator of volumes
    np.testing.assert_array_equal(a.traces, b.traces)
    assert list(a.labels) == [1, 2, 3]
    # part of neuron 1's mask outside the volume in two frames (NaN): those frames are dropped for it only
    m = movie.copy()
    m[10:12, :, :, :15] = np.nan
    c = cnmf_demix(m, label_volume, device='cpu')
    assert c.dropped[10:12, 0].all() and c.dropped.sum() == 2
    assert np.isnan(c.traces[10:12, 0]).all() and np.isnan(c.mask_sums[10:12, 0]).all()
    assert np.isfinite(np.delete(c.traces, [10, 11], axis=0)).all()
    with pytest.raises(ValueError):
        cnmf_demix(movie, label_volume, device='cpu', n_background=0)


def _has_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


@pytest.mark.skipif(not _has_cuda(), reason="needs torch with CUDA")
def test_cpu_and_gpu_give_the_same_results():
    movie, masks, _ = _overlapping_neurons(T=200)
    assert resolve_device('cuda') == 'cuda'
    for kw in (dict(refine_footprints=True), dict(refine_footprints=False), dict(n_background=2)):
        c = cnmf_demix(movie, masks, device='cpu', **kw)
        g = cnmf_demix(movie, masks, device='cuda', **kw)
        assert g.device == 'cuda'
        np.testing.assert_allclose(g.traces, c.traces, rtol=0, atol=1e-4 * np.abs(c.traces).max())
        np.testing.assert_allclose(g.footprints, c.footprints, rtol=0, atol=1e-4)
        np.testing.assert_allclose(g.background_traces, c.background_traces, rtol=0,
                                   atol=1e-4 * np.abs(c.background_traces).max())


def test_device_from_the_environment(monkeypatch):
    monkeypatch.setenv('CNMF_DEVICE', 'cpu')
    assert resolve_device('auto') == 'cpu'
    with pytest.raises(ValueError):
        resolve_device('tpu')


def test_registered_run_volumes_undo_a_known_motion(tmp_path):
    """A fake run folder as run_reference_segmentation writes it (flow model, per-volume fields every 4th px): volume
    t is the reference moved by a constant field (2 px in y, -1 px in x) plus a whole-field jump offset; warped back,
    it equals the reference away from the edges."""
    rng = np.random.default_rng(0)
    shape, T = (4, 48, 64), 3
    ref = ndimage.gaussian_filter(rng.random(shape).astype(np.float32), (0, 2, 2))
    offsets = np.array([[0, 0], [3, 0], [0, -2]], dtype=np.float64)
    field = np.array([2.0, -1.0])
    video = np.stack([ndimage.shift(ref, (0, field[0] + o[0], field[1] + o[1]), order=0, mode='nearest')
                      for o in offsets])
    coarse = np.broadcast_to(field[None, :, None, None], (T, 2, 12, 16)).astype(np.float16)
    centers = np.array([[24.0, 16.0], [24.0, 48.0]])
    np.savez(tmp_path / 'motion.npz', start=0, end=T, global_offsets=offsets, z_shifts=np.zeros((T, 2), np.float32),
             centers=centers)
    np.savez_compressed(tmp_path / 'flow.npz', window_flows=coarse, step=4, window_starts=np.arange(T), window=1,
                        slabs=np.array([]), slab_flows=np.zeros(0, np.float16))
    json.dump({'params': {'flow_z_interp': "'nearest'"}}, open(tmp_path / 'run_params.json', 'w'))
    out = list(registered_run_volumes(tmp_path, video))
    assert len(out) == T
    inner = (slice(None), slice(8, -8), slice(8, -8))
    for w in out:
        np.testing.assert_allclose(w[inner], ref[inner], atol=1e-4)
        assert np.isfinite(w[inner]).all()
    # sampled outside the volume: NaN (the field reads 2 px below the last row)
    assert np.isnan(out[0][:, -1, :]).all()


def test_hals_reports_residual_of_returned_factors():
    from wbfm.utils.traces.cnmf_demixing import hals
    Y = np.array([[1., 10., 4.], [2., 20., 8.]], dtype=np.float32)
    A = np.ones((3, 1), dtype=np.float32)
    C = np.ones((1, 2), dtype=np.float32)
    B = np.empty((3, 0), dtype=np.float32)
    F = np.empty((0, 2), dtype=np.float32)
    A, C, _, _, (objective, _) = hals(Y, A, C, B, F, np.ones_like(A, dtype=bool), n_iter=1)
    assert objective == pytest.approx(np.sum((Y - C.T @ A.T)**2) / np.sum(Y**2), abs=1e-6)
