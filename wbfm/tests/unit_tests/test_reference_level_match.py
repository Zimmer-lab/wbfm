"""
Level matching of the segment runs in step 4 (blend_segment_traces level_match, opt-in): runs whose shared shapes
differ measure the same neuron at different levels, and the crossfade turns each difference into a ramp. With
matching, every run is scaled to the middle run's level per neuron, gated neuron x boundaries and factors beyond
LEVEL_MATCH_MAX_RATIO stay unmatched, and each factor is reported (level_qc).
"""
import numpy as np
import pandas as pd
import pytest

from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import (
    blend_segment_traces, propagate_shared_masks, segment_bounds, stitch_ranges)

SHAPE = (4, 24, 24)
OFFSET = 100.0
T = 68


def _write_run(d, ref, shifts, start):
    d.mkdir(parents=True, exist_ok=True)
    n_t, n = shifts.shape[:2]
    np.save(d / 'masks_ref_shared.npy', ref)
    np.savez(d / 'mask_shifts.npz', labels=np.arange(1, n + 1), shifts=shifts,
             shifts_z=np.zeros((n_t, n), np.float32), ok=np.ones((n_t, n), bool), overlap=np.zeros((n_t, n), bool),
             quality=np.ones((n_t, n), np.float32))
    np.savez(d / 'motion.npz', start=start)


@pytest.fixture
def runs_with_different_shapes(tmp_path):
    """Three middle-anchored runs. Neuron 1 (stationary): a bright 2 x 2 core in a dimmer ring; each run's shared
    shape is larger (core; 4 x 4; 6 x 6), so the offset-subtracted sums are 800, 920 and 1020 times the activity.
    Neuron 2: run 1 places it 4 px away from runs 0 and 2 (gated at both boundaries)."""
    b = segment_bounds(0, T, 20, 20)     # crossfades of 18 and 13 volumes
    r = stitch_ranges(b, 'middle')
    assert len(b) == 3
    d = tmp_path / 'refseg'
    names = []
    for k, (_, _, ra, rb) in enumerate(b):
        ref = np.zeros(SHAPE, np.uint16)
        half = (1, 2, 3)[k]
        ref[1:2, 10 - half + 1:12 + half - 1, 10 - half + 1:12 + half - 1] = 1
        ref[1:2, 2:5, 2:5] = 2
        shifts = np.zeros((rb - ra, 2, 2))
        if k == 1:
            shifts[:, 1, 1] = 4.0
        _write_run(d / f'segment_{k:02d}', ref, shifts, start=ra)
        propagate_shared_masks(d / f'segment_{k:02d}', ref, ra, rb, T,
                               str(d / f'segment_{k:02d}' / 'masks_shared.zarr'), n_workers=1)
        names.append(f'segment_{k:02d}/masks_shared.zarr')
    np.savez(d / 'segments.npz', bounds=np.array(b), ranges=np.array(r), n_total=T, n_global=2,
             **{f'global_of_{k:02d}': np.arange(3) for k in range(len(b))}, segment_masks=np.array(names),
             blend_traces=True, shared_overlap='reference')
    activity = 1 + 0.5 * np.sin(np.arange(T) / 3)
    red = np.full((T,) + SHAPE, OFFSET)
    a = activity[:, None, None]
    red[:, 1, 8:14, 8:14] += 5 * a      # outer ring (only in run 2's shape)
    red[:, 1, 9:13, 9:13] += 5 * a      # inner ring: 10 per voxel in total
    red[:, 1, 10:12, 10:12] += 190 * a  # core: 200 per voxel
    red[:, 1, 2:5, 2:9] += 50 * a       # neuron 2 and where run 1 places it
    cols = pd.MultiIndex.from_product([['neuron_001', 'neuron_002'],
                                       ['area', 'z', 'x', 'y', 'intensity_image', 'label']])
    df = pd.DataFrame(0.0, index=np.arange(T), columns=cols)
    df.loc[:, (slice(None), 'area')] = 1.0     # step 4's stitched measurement: both masks displayed in every volume
    return d, red, df, activity


def _trace(df):
    return df[('neuron_001', 'intensity_image')].to_numpy()


def test_matched_trace_follows_the_activity_at_the_middle_runs_level(runs_with_different_shapes):
    d, red, df, activity = runs_with_different_shapes
    level_qc = []
    out, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=1, offset=OFFSET, level_match=True,
                                  level_qc=level_qc)
    # middle run (4 x 4: 4 * 200 + 12 * 10 = 920) everywhere, no ramp at either crossfade
    np.testing.assert_allclose(_trace(out), 920 * activity, rtol=1e-6)
    assert out.attrs['subtracted_offset'] == OFFSET
    rows = pd.DataFrame(level_qc)
    n1 = rows[rows.stitched_neuron == 'neuron_001'].sort_values('switch_volume')
    assert list(n1.status) == ['matched', 'matched']
    np.testing.assert_allclose(n1.factor_red, [800 / 920, 920 / 1020], rtol=1e-6)
    assert (n1.common_volumes > 0).all()


def test_without_matching_the_crossfade_ramps(runs_with_different_shapes):
    d, red, df, activity = runs_with_different_shapes
    out, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=1, offset=OFFSET, level_match=False)
    level = _trace(out) / activity
    assert level.min() == pytest.approx(800, rel=1e-5) and level.max() == pytest.approx(1020, rel=1e-5)


def test_gated_neuron_is_not_matched(runs_with_different_shapes):
    d, red, df, _ = runs_with_different_shapes
    level_qc, qc = [], []
    matched, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=1, offset=OFFSET, level_match=True,
                                      level_qc=level_qc, qc=qc)
    unmatched, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=1, offset=OFFSET, level_match=False)
    rows = pd.DataFrame(level_qc)
    assert set(rows[rows.stitched_neuron == 'neuron_002'].status) == {'gated'}
    pd.testing.assert_series_equal(matched[('neuron_002', 'intensity_image')],
                                   unmatched[('neuron_002', 'intensity_image')])
    assert [row['neurons_level_matched'] for row in qc] == [1, 1]
    assert all(row['level_match'] for row in qc)


def test_auto_offset_and_two_channels(runs_with_different_shapes):
    d, red, df, activity = runs_with_different_shapes
    green = OFFSET + 2 * (red - OFFSET)
    r, g = blend_segment_traces(d, df.copy(), df.copy(), red, green, n_workers=1, offset='auto', level_match=True)
    assert r.attrs['subtracted_offset'] == g.attrs['subtracted_offset'] == pytest.approx(OFFSET)
    np.testing.assert_allclose(_trace(r), 920 * activity, rtol=1e-6)
    np.testing.assert_allclose(_trace(g), 2 * 920 * activity, rtol=1e-6)


def test_sparse_request_has_the_factors_of_a_full_request(runs_with_different_shapes):
    d, red, df, _ = runs_with_different_shapes
    full, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=1, offset=OFFSET, level_match=True)
    rows = [3, 35, 66]
    sparse, _ = blend_segment_traces(d, df.loc[rows].copy(), None, red, None, n_workers=1, offset=OFFSET,
                                     level_match=True)
    pd.testing.assert_frame_equal(sparse, full.loc[rows], check_exact=False, rtol=1e-12)


def test_no_offset_no_matching(runs_with_different_shapes):
    """Without an offset the sums keep the camera offset (subtracted later per voxel), so they are not matched."""
    d, red, df, _ = runs_with_different_shapes
    level_qc, qc = [], []
    a, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=1, level_match=True, level_qc=level_qc,
                                qc=qc)
    b, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=1, level_match=False)
    pd.testing.assert_frame_equal(a, b)
    assert level_qc == [] and not any(row['level_match'] for row in qc)



def test_off_by_default(runs_with_different_shapes):
    """The default keeps each run's level (the crossfade ramps between them) and reports no factors."""
    d, red, df, activity = runs_with_different_shapes
    level_qc = []
    default, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=1, offset=OFFSET, level_qc=level_qc)
    off, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=1, offset=OFFSET, level_match=False)
    pd.testing.assert_frame_equal(default, off)
    assert level_qc == []


def test_factor_beyond_the_maximum_is_left_unmatched(runs_with_different_shapes, monkeypatch):
    """A level ratio beyond LEVEL_MATCH_MAX_RATIO (runs that may follow different cells) keeps its visible step."""
    from wbfm.utils.segmentation.util import utils_reference_segmentation_segments as segs
    d, red, df, activity = runs_with_different_shapes
    monkeypatch.setattr(segs, 'LEVEL_MATCH_MAX_RATIO', 1.12)    # 920 / 800 = 1.15 is beyond; 1020 / 920 = 1.11 is not
    level_qc = []
    out, _ = blend_segment_traces(d, df.copy(), None, red, None, n_workers=1, offset=OFFSET, level_match=True,
                                  level_qc=level_qc)
    rows = pd.DataFrame(level_qc)
    n1 = rows[rows.stitched_neuron == 'neuron_001'].sort_values('switch_volume')
    assert list(n1.status) == ['out_of_range', 'matched']
    level = _trace(out) / activity
    assert level.min() == pytest.approx(800, rel=1e-5)             # run 0 keeps its own level
    np.testing.assert_allclose(level[-5:], 920, rtol=1e-6)          # run 2 matched to the middle run
