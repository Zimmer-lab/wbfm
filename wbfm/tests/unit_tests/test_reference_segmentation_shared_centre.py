"""Where the shared mask shapes are placed in each run (shared_mask_shapes centre, reference_segmentation_params
segment_shared_centre): 'chain' is the final pipeline (95a50337) exactly; 'own' centres every shape on its run's own
mask; 'chain_tight' chains only within a z tolerance of the own mask."""
from typing import List, Optional, Tuple

import numpy as np
import pytest
from skimage.measure import regionprops

from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as S
from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import shared_mask_shapes


def _segments(seed: int, n_seg: int = 6, spacing: int = 7, shape=(12, 44, 44)):
    """Runs of a static worm: every neuron has the same true position in all runs, but each run's own (StarDist) mask
    of it differs by a partial plane above or below (sub-plane centroid offsets) and by up to 1 px in y, x, and the
    rounded shifts at the switches disagree by up to a plane / pixel (the rounding of the propagation). A few neurons
    are missing in some runs, and a few have no shift at a switch."""
    rng = np.random.default_rng(seed)
    grid = [(y, x) for y in range(6, shape[1] - 6, spacing) for x in range(6, shape[2] - 6, spacing)]
    z0 = rng.integers(3, shape[0] - 6, len(grid))
    refs, labels_of, global_of, switch = [], [], [], [None]
    for k in range(n_seg):
        ref = np.zeros(shape, np.uint16)
        for n, (y, x) in enumerate(grid):
            if rng.random() < 0.05:
                continue
            lab = n + 1
            y, x = y + rng.integers(-1, 2), x + rng.integers(-1, 2)
            ref[z0[n]:z0[n] + 3, y - 1:y + 2, x - 1:x + 2] = lab
            m = rng.integers(0, 9)          # partial plane: m of its 9 voxels
            zp = z0[n] + 3 if rng.random() < 0.5 else z0[n] - 1
            yy, xx = np.unravel_index(rng.permutation(9)[:m], (3, 3))
            ref[zp, y - 1 + yy, x - 1 + xx] = lab
        labs = np.unique(ref[ref > 0]).astype(np.int64)
        refs.append(ref)
        labels_of.append(labs)
        global_of.append(np.arange(len(grid) + 1))
        if k:
            err = lambda p: int(rng.choice([-1, 0, 1], p=[p / 2, 1 - p, p / 2]))
            prev = {int(lab): (err(0.5), err(0.2), err(0.2)) for lab in labels_of[k - 1] if rng.random() > 0.05}
            cur = {int(lab): (0, 0, 0) for lab in labs}
            switch.append((prev, cur))
    return refs, labels_of, global_of, switch


def _offsets(refs, labels_of, shapes):
    """Placed shape centroid - own mask centroid (z, y, x) of every label in every run (shapes: return_shapes)."""
    out = []
    for k, ref in enumerate(refs):
        own = {p.label: np.asarray(p.centroid) for p in regionprops(ref)}
        out.append({int(lab): shapes[k][int(lab)].mean(axis=0) - own[int(lab)] for lab in labels_of[k]})
    return out


@pytest.mark.parametrize('seed', [0, 1, 2])
@pytest.mark.parametrize('contact_gap, cut', [(False, False), (True, True), (False, True)])
def test_chain_reproduces_the_parent(seed, contact_gap, cut):
    """Explicit 'chain' gives the masks, placed shapes and counts of 95a50337, also with touching neurons."""
    args = _segments(seed, spacing=4)
    refs, labels_of, global_of, switch = args
    kw = dict(switch_shifts=switch, contact_gap=contact_gap, cut_overlaps_all_segments=cut, return_shapes=True)
    old, old_shapes, old_n = _parent_shared_mask_shapes(refs, labels_of, global_of, **kw)
    new, new_shapes, new_n = shared_mask_shapes(refs, labels_of, global_of, **kw, centre='chain')
    assert new_n == old_n and old_n[0] > 0
    for a, b, sa, sb in zip(old, new, old_shapes, new_shapes):
        np.testing.assert_array_equal(a, b)
        assert sa.keys() == sb.keys() and all(np.array_equal(sa[l], sb[l]) for l in sa)
    # without switch shifts, too
    old, old_n = _parent_shared_mask_shapes(refs, labels_of, global_of)
    new, new_n = shared_mask_shapes(refs, labels_of, global_of, centre='chain')
    assert old_n == new_n and all(np.array_equal(a, b) for a, b in zip(old, new))


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_own_centres_every_shape_on_its_runs_own_mask(seed):
    refs, labels_of, global_of, switch = _segments(seed)
    _, shapes, (n_chained, n_own) = shared_mask_shapes(refs, labels_of, global_of, switch_shifts=switch,
                                                       return_shapes=True, centre='own')
    assert n_chained == 0 and n_own == sum(len(l) for l in labels_of)
    off = np.array([v for d in _offsets(refs, labels_of, shapes) for v in d.values()])
    assert np.abs(off).max() <= 0.5 + 1e-9


@pytest.mark.parametrize('tol', [0.3, 0.75, 1.0])
@pytest.mark.parametrize('seed', [0, 1, 2])
def test_chain_tight_respects_its_tolerance(seed, tol):
    """A chained placement is within tol planes (z) of the own mask centroid and within max_dev of the 'own'
    placement (y, x); every other label has the 'own' placement."""
    refs, labels_of, global_of, switch = _segments(seed)
    _, own_shapes, _ = shared_mask_shapes(refs, labels_of, global_of, switch_shifts=switch, return_shapes=True,
                                          centre='own')
    _, shapes, (n_chained, _) = shared_mask_shapes(refs, labels_of, global_of, switch_shifts=switch,
                                                   return_shapes=True, centre='chain_tight', centre_tol=tol)
    assert n_chained > 0
    off = _offsets(refs, labels_of, shapes)
    n_differ = 0
    for k in range(len(refs)):
        for lab in labels_of[k]:
            moved = shapes[k][int(lab)].mean(axis=0) - own_shapes[k][int(lab)].mean(axis=0)
            if np.any(moved != 0):
                n_differ += 1
                assert abs(off[k][int(lab)][0]) <= tol + 1e-9
                assert np.all(np.abs(moved[1:]) <= 1 + 1e-9)
    assert 0 < n_differ <= n_chained
    # every chained candidate (the previous run's actual placement moved by the switch shifts) is taken if it is
    # within the tolerances, else the 'own' placement; some are refused, and a run after a refusal chains from the
    # 'own' placement of the refusing run
    own_c = [{int(p.label): np.asarray(p.centroid) for p in regionprops(ref)} for ref in refs]
    mean = lambda sh, k, lab: sh[k][lab].mean(axis=0)
    n_fallback, n_chain_after_fallback = 0, 0
    fell_back = set()
    for k in range(1, len(refs)):
        prev_lab = {int(global_of[k - 1][lab]): int(lab) for lab in labels_of[k - 1]}
        fell_back_k = set()
        for lab in map(int, labels_of[k]):
            g = int(global_of[k][lab])
            s_prev = switch[k][0].get(prev_lab.get(g, -1))
            s_cur = switch[k][1].get(lab)
            if g not in prev_lab or s_prev is None or s_cur is None:
                continue
            cand = mean(shapes, k - 1, prev_lab[g]) + np.asarray(s_prev) - np.asarray(s_cur)
            own = mean(own_shapes, k, lab)
            dz = abs(cand[0] - own_c[k][lab][0])
            if abs(dz - tol) < 1e-6:
                continue        # at the tolerance: decided by rounding errors of the centroids
            ok = dz <= tol and np.all(np.abs(cand[1:] - own[1:]) <= 1 + 1e-9)
            np.testing.assert_allclose(mean(shapes, k, lab), cand if ok else own, atol=1e-9)
            if not ok:
                n_fallback += 1
                fell_back_k.add(g)
            elif g in fell_back:
                n_chain_after_fallback += 1
        fell_back = fell_back_k
    assert n_fallback > 0 and n_chain_after_fallback > 0


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_a_drifting_chain(seed):
    """Rounding errors of the switch shifts and sub-plane offsets of the own masks: chained from run to run, the
    old placement ends up more than a plane from the run's own mask; 'own' and 'chain_tight' do not."""
    refs, labels_of, global_of, switch = _segments(seed, n_seg=8)

    def max_dz(**kw):
        _, shapes, _ = shared_mask_shapes(refs, labels_of, global_of, switch_shifts=switch, return_shapes=True, **kw)
        return max(abs(v[0]) for d in _offsets(refs, labels_of, shapes) for v in d.values())
    assert max_dz(centre='chain') > 1.2
    assert max_dz() == max_dz(centre='chain_tight')
    assert max_dz(centre='own') <= 0.5 + 1e-9
    assert max_dz(centre='chain_tight', centre_tol=0.75) <= 0.75 + 1e-9


def test_unknown_centre_is_refused(tmp_path, monkeypatch):
    refs, labels_of, global_of, switch = _segments(0, n_seg=2)
    with pytest.raises(ValueError, match='centre'):
        shared_mask_shapes(refs, labels_of, global_of, switch_shifts=switch, centre='middle')
    from wbfm.utils.segmentation.util import utils_reference_segmentation as R

    def no_run(*args, **kwargs):
        raise AssertionError('must be refused before any run')
    monkeypatch.setattr(R, 'run_reference_segmentation', no_run)
    out = tmp_path / 'refseg'
    with pytest.raises(ValueError, match='segment_shared_centre'):
        S.run_reference_segmentation_in_segments('unused', 0, 40, out, segment_volumes=20, overlap=10,
                                                 shared_centre='middle')
    for tol in (-0.1, float('nan'), float('inf')):
        with pytest.raises(ValueError, match='segment_shared_centre_tol'):
            S.run_reference_segmentation_in_segments('unused', 0, 40, out, segment_volumes=20, overlap=10,
                                                     shared_centre='chain_tight', shared_centre_tol=tol)
    assert not out.exists()      # refused before anything is written


def test_option_reaches_the_runner_outside_the_runs_cache_key(tmp_path, monkeypatch):
    """segment_video_using_reference passes segment_shared_centre / _tol (defaults 'chain_tight', 0.75) as arguments of the
    segment runner, not as run arguments (which are the runs' cache key, run_params.json)."""
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util import utils_reference_segmentation as R
    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=20)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    seg = cfg.get_segmentation_config()
    prep = cfg.get_preprocessing_config()
    prep.config['bounding_boxes_fname'] = None
    captured = []

    class SettingsCaptured(Exception):
        pass

    def inspect(*args, **kwargs):
        captured.append(kwargs)
        raise SettingsCaptured()
    monkeypatch.setattr(S, 'run_reference_segmentation_in_segments', inspect)
    for params in (dict(segment_volumes=8), dict(segment_volumes=8, segment_shared_centre='chain_tight',
                                                 segment_shared_centre_tol=0.5)):
        seg.config['reference_segmentation_params'] = params
        with pytest.raises(SettingsCaptured):
            R.segment_video_using_reference(prep, seg, cfg)
    default, changed = captured
    assert (default['shared_centre'], default['shared_centre_tol']) == ('chain_tight', 0.75)
    assert (changed['shared_centre'], changed['shared_centre_tol']) == ('chain_tight', 0.5)


def test_changing_the_centre_reuses_the_cached_runs(tmp_path, monkeypatch, fake_stardist, caplog):
    """Only the shared shapes, their propagation and the stitching are recomputed; segments.npz records the mode."""
    import logging
    import pandas as pd
    import zarr
    caplog.set_level(logging.INFO)
    from wbfm.tests.unit_tests.test_reference_segmentation_z import _volumes
    from wbfm.utils.segmentation.util import utils_reference_segmentation as R
    vols = _volumes(n_t=40, jump_at=1000, activity=0.2)
    video = str(tmp_path / 'video.zarr')
    z = zarr.open(video, mode='w', shape=vols.shape, chunks=(1,) + vols.shape[1:], dtype=np.uint16)
    z[:] = vols.astype(np.uint16)
    out = tmp_path / 'refseg'
    kw = dict(segment_volumes=10, overlap=10, n_workers=2, motion_model='flow', anchor='middle', link_volumes=4,
              flow_slabs=0, max_objects=1)
    S.run_reference_segmentation_in_segments(video, 0, 40, out, **kw)
    s = np.load(out / 'segments.npz')
    assert str(s['shared_centre']) == 'chain_tight'
    qc = pd.read_csv(out / 'qc_runs.csv')
    assert qc.cap_hit.all() and (qc.detections_after_cap == 1).all() and (qc.detections_before_cap > 1).any()
    assert 'run 1/4 (volumes 0-19): computing' in caplog.text
    for stage in ('motion estimation', 'StarDist detection', 'mask propagation', 'stitching masks and tracks'):
        assert f'{stage} complete (' in caplog.text
    assert 'first-pass ETA' in caplog.text and 'Reference runs complete: 4 runs' in caplog.text
    n_runs = len(s['bounds'])
    before = {(k, f): (out / f'segment_{k:02d}' / f).stat().st_mtime_ns
              for k in range(n_runs) for f in ('tracks.h5', 'mask_shifts.npz', 'masks_ref.npz')}

    def no_run(*args, **kwargs):
        raise AssertionError('the cached runs must be reused')
    monkeypatch.setattr(R, 'run_reference_segmentation', no_run)
    for centre in ('own', 'chain'):
        _, tracks = S.run_reference_segmentation_in_segments(video, 0, 40, out, shared_centre=centre, **kw)
        s = np.load(out / 'segments.npz')
        assert str(s['shared_centre']) == centre and len(tracks.columns)
    assert 'run 1/4 (volumes 0-19): cached' in caplog.text
    assert before == {(k, f): (out / f'segment_{k:02d}' / f).stat().st_mtime_ns
                      for k in range(n_runs) for f in ('tracks.h5', 'mask_shifts.npz', 'masks_ref.npz')}


@pytest.fixture
def fake_stardist(monkeypatch):
    from scipy import ndimage
    from wbfm.utils.segmentation.util import utils_model, utils_pipeline
    monkeypatch.setattr(utils_pipeline, 'initialize_stardist_model', lambda *a, **k: None)
    monkeypatch.setattr(utils_model, 'segment_with_stardist_3d',
                        lambda vol, model: ndimage.label(vol > np.percentile(vol, 99.3))[0])


def _parent_shared_mask_shapes(refs: List[np.ndarray], labels_of: List[np.ndarray], global_of: List[np.ndarray],
                       switch_shifts: Optional[list] = None, max_dev: Tuple[int, int, int] = (1, 1, 1),
                       contact_gap: bool = False, return_shapes: bool = False, max_gap_loss: float = 0.5,
                       cut_overlaps_all_segments: bool = False):
    """shared_mask_shapes of 95a50337 (before the centre option), verbatim apart from this docstring."""
    from skimage.measure import regionprops
    if contact_gap:
        from wbfm.utils.segmentation.util.utils_reference_segmentation import remove_contact_voxels
        refs = [remove_contact_voxels(r) for r in refs]
    props = [{p.label: p for p in regionprops(r)} for r in refs]
    cand = {}
    for k, labs in enumerate(labels_of):
        for lab in labs:
            p = props[k][int(lab)]
            cand.setdefault(int(global_of[k][lab]), []).append((p.area, k, int(lab)))
    shape_of = {}
    for g, c in cand.items():
        _, k, lab = sorted(c)[(len(c) - 1) // 2]
        p = props[k][lab]
        shape_of[g] = p.coords - np.round(p.centroid).astype(int)
    # placement of every label in every segment (centre of its shape)
    centres = []
    n_chained, n_own = 0, 0
    centre_prev = {}    # global neuron -> (label, centre) in the previous segment
    for k, labs in enumerate(labels_of):
        centre_cur, cen_k = {}, {}
        for lab in labs:
            g = int(global_of[k][lab])
            own = np.round(props[k][int(lab)].centroid).astype(int)
            centre = own
            if switch_shifts is not None and k > 0 and g in centre_prev:
                lab_prev, c_prev = centre_prev[g]
                s_prev, s_cur = switch_shifts[k][0].get(lab_prev), switch_shifts[k][1].get(int(lab))
                if s_prev is not None and s_cur is not None:
                    chained = c_prev + np.asarray(s_prev) - np.asarray(s_cur)
                    if np.all(np.abs(chained - own) <= np.asarray(max_dev)):
                        centre = chained
            if centre is own:
                n_own += 1
            else:
                n_chained += 1
            centre_cur[g] = (int(lab), centre)
            cen_k[int(lab)] = centre
        centres.append(cen_k)
        centre_prev = centre_cur

    def placed(k):
        """flat indices (inside the volume) and shape-row indices of every label's shape in segment k"""
        shape = refs[k].shape
        idx, rows = {}, {}
        for lab in labels_of[k]:
            g = int(global_of[k][lab])
            c = shape_of[g] + centres[k][int(lab)]
            keep = np.all((c >= 0) & (c < np.array(shape)), axis=1)
            idx[int(lab)] = np.ravel_multi_index(tuple(c[keep].T), shape)
            rows[int(lab)] = np.flatnonzero(keep)
        return idx, rows

    if cut_overlaps_all_segments:
        # cut from each shape the voxels it shares with another shape in any segment's layout: the same shape
        # everywhere
        over = {g: np.zeros(len(sh), dtype=bool) for g, sh in shape_of.items()}
        for k, labs in enumerate(labels_of):
            idx, rows = placed(k)
            claims = np.zeros(refs[k].size, dtype=np.uint16)
            for ii in idx.values():
                claims[ii] += 1
            for lab, ii in idx.items():
                over[int(global_of[k][lab])][rows[lab][claims[ii] > 1]] = True
        for g in shape_of:
            if over[g].sum() <= max_gap_loss * len(shape_of[g]):
                shape_of[g] = shape_of[g][~over[g]]

    out, full = [], []
    for k, labs in enumerate(labels_of):
        ref = refs[k]
        flat_ref = ref.ravel()
        idx, _ = placed(k)
        claims = np.zeros(ref.size, dtype=np.uint16)
        for ii in idx.values():
            claims[ii] += 1
        full.append({lab: np.stack(np.unravel_index(ii, ref.shape), axis=1) for lab, ii in idx.items()})
        new = np.zeros(ref.size, dtype=ref.dtype)
        for lab, ii in idx.items():
            new[ii[claims[ii] == 1]] = lab
        for lab, ii in idx.items():
            g = int(global_of[k][lab])
            if (new[ii] == lab).sum() < 0.5 * len(shape_of[g]):
                new[ii[new[ii] == lab]] = 0
                own = np.flatnonzero(flat_ref == lab)
                free = own[new[own] == 0]
                new[free if len(free) else own] = lab
        out.append(new.reshape(ref.shape))
    if return_shapes:
        return out, full, (n_chained, n_own)
    return out, (n_chained, n_own)
