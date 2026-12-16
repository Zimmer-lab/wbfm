"""Behavior inputs that differ slightly between exports: duplicate centerline files and short annotations.

Both cases come from paper recordings whose NWB export failed: a behavior folder holding a prefixed and an
unprefixed copy of the centerline (different column counts), and centerline-derived annotations that end a few frames
before the behavior video.
"""
import itertools
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wbfm.utils.external.custom_errors import DataSynchronizationError
from wbfm.utils.general.postures import centerline_classes as cc
from wbfm.utils.general.postures.centerline_classes import (WormFullVideoPosture, _choose_centerline_pair,
                                                            _pad_short_annotation)
from wbfm.utils.general.utils_behavior_annotation import BehaviorCodes, annotate_turns_from_reversal_ends

PREFIX = '2022-12-05_17-41_ZIM2165_worm9_Ch0-BHbigtiff_'


def _name(prefix, axis, avg=True):
    return f'{prefix}skeleton_spline_{axis}_coords{"_avg" if avg else ""}.csv'


def _write(folder, name, n_cols):
    pd.DataFrame(np.zeros((5, n_cols))).to_csv(folder / name, header=False, index=False)


def _pair_names(x, y):
    return None if x is None else Path(x).name, None if y is None else Path(y).name


# ---- centerline X/Y pairing

def test_folder_with_two_exports_gives_a_matching_pair(tmp_path):
    # Prefixed copy with an extra column next to the unprefixed one, as in Zimmer worm9 2022-12-05
    for axis in 'XY':
        _write(tmp_path, _name(PREFIX, axis), 101)
        _write(tmp_path, _name('', axis), 100)
        _write(tmp_path, _name('', axis, avg=False), 100)
    files = WormFullVideoPosture._check_ulises_pipeline_files_in_subfolder(str(tmp_path))
    x, y = files['filename_x'], files['filename_y']
    assert _pair_names(x, y) == (_name('', 'X'), _name('', 'Y'))
    assert pd.read_csv(x, header=None).shape == pd.read_csv(y, header=None).shape


def test_pair_does_not_depend_on_listing_order():
    files = [Path(_name(p, a, avg)) for p in (PREFIX, '') for a in 'XY' for avg in (True, False)]
    chosen = set()
    for order in itertools.permutations(files):
        xs = [f for f in order if '_X_' in f.name]
        ys = [f for f in order if '_Y_' in f.name]
        chosen.add(_pair_names(*_choose_centerline_pair(xs, ys)))
    assert chosen == {(_name('', 'X'), _name('', 'Y'))}


@pytest.mark.parametrize('x_files, y_files, expected', [
    # an orphan X (no Y partner) must not displace a complete pair
    ([_name(PREFIX, 'X'), _name('zzz_', 'X')], [_name(PREFIX, 'Y')], (_name(PREFIX, 'X'), _name(PREFIX, 'Y'))),
    # an orphan Y that sorts after the pair
    ([_name(PREFIX, 'X')], [_name(PREFIX, 'Y'), _name('zzz_', 'Y')], (_name(PREFIX, 'X'), _name(PREFIX, 'Y'))),
    # averaged pairs are preferred over raw ones
    ([_name('', 'X', False), _name(PREFIX, 'X')], [_name('', 'Y', False), _name(PREFIX, 'Y')],
     (_name(PREFIX, 'X'), _name(PREFIX, 'Y'))),
    # raw pair when no averaged pair is complete
    ([_name('', 'X', False), _name(PREFIX, 'X')], [_name('', 'Y', False)], (_name('', 'X', False), _name('', 'Y', False))),
    # missing axes
    ([_name('', 'X')], [], (_name('', 'X'), None)),
    ([], [_name('', 'Y')], (None, _name('', 'Y'))),
    ([], [], (None, None)),
])
def test_pair_choice(x_files, y_files, expected):
    assert _pair_names(*_choose_centerline_pair([Path(f) for f in x_files], [Path(f) for f in y_files])) == expected


def test_no_complete_pair_falls_back_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING):
        pair = _choose_centerline_pair([Path(_name(PREFIX, 'X'))], [Path(_name('', 'Y'))])
    assert _pair_names(*pair) == (_name(PREFIX, 'X'), _name('', 'Y'))
    assert 'No centerline Y file matches' in caplog.text


# ---- short centerline-derived annotations

def _vector(n, code):
    return pd.Series([code] * n, index=pd.RangeIndex(n))


def test_short_annotation_is_padded_and_keeps_the_main_annotation(caplog):
    # Centerline-derived annotation 9 frames shorter than the behavior video, as in the gcy mutant worm4
    cc._warned_short_annotations.clear()
    main = _vector(1000, BehaviorCodes.REV)
    short = _vector(991, BehaviorCodes.SELF_COLLISION)
    with caplog.at_level(logging.WARNING):
        padded = _pad_short_annotation(short, main.index, 'self_collision')
        _pad_short_annotation(short, main.index, 'self_collision')
    assert padded.index.equals(main.index)
    assert (padded.iloc[991:] == BehaviorCodes.NOT_ANNOTATED).all()
    combined = main + padded
    assert (combined.iloc[991:] == BehaviorCodes.REV).all()
    assert (combined.iloc[:991] == (BehaviorCodes.REV | BehaviorCodes.SELF_COLLISION)).all()
    assert caplog.text.count('9 fewer') == 1  # warned once per source and shortfall


@pytest.mark.parametrize('n_main, n_short, ok', [
    (1000, 990, True),       # exactly 1%
    (1000, 989, False),      # just over 1%
    (50000, 49900, True),    # exactly the 100-frame cap
    (50000, 49899, False),   # over the cap, although under 1%
])
def test_short_annotation_limits(n_main, n_short, ok):
    short, index = _vector(n_short, BehaviorCodes.SELF_COLLISION), pd.RangeIndex(n_main)
    if ok:
        assert len(_pad_short_annotation(short, index, 'turn_annotation')) == n_main
    else:
        with pytest.raises(DataSynchronizationError):
            _pad_short_annotation(short, index, 'turn_annotation')


@pytest.mark.parametrize('short, name', [
    # sources not derived from the centerline may be missing frames anywhere, so they are not padded
    (_vector(995, BehaviorCodes.SELF_COLLISION), 'head_cast_annotation'),
    (_vector(995, BehaviorCodes.SELF_COLLISION), 'stimulus'),
    # not a prefix of the main index
    (pd.Series([BehaviorCodes.SELF_COLLISION] * 995, index=pd.RangeIndex(5, 1000)), 'self_collision'),
])
def test_annotation_that_cannot_be_padded_still_raises(short, name):
    with pytest.raises(DataSynchronizationError):
        _pad_short_annotation(short, pd.RangeIndex(1000), name)


def test_reversal_ending_after_the_curvature_does_not_crash():
    # Curvature stops a few frames before the video; a reversal that ends in that missing tail is skipped
    y_curvature = pd.Series(np.sin(np.linspace(0, 20, 991)))
    vec = annotate_turns_from_reversal_ends([100, 995], y_curvature)
    assert len(vec) == 991
