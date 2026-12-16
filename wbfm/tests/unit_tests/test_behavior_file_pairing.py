"""Behavior inputs that differ slightly between exports: duplicate centerline files and short annotations.

Both cases come from paper recordings whose NWB export failed: a behavior folder holding a prefixed and an
unprefixed copy of the centerline (different column counts), and centerline-derived annotations that end a few frames
before the behavior video.
"""
import logging

import numpy as np
import pandas as pd
import pytest

from wbfm.utils.external.custom_errors import DataSynchronizationError
from wbfm.utils.general.postures.centerline_classes import WormFullVideoPosture, _pad_short_annotation
from wbfm.utils.general.utils_behavior_annotation import BehaviorCodes

PREFIX = '2022-12-05_17-41_ZIM2165_worm9_Ch0-BHbigtiff_'


def _write(folder, name, n_cols):
    pd.DataFrame(np.zeros((5, n_cols))).to_csv(folder / name, header=False, index=False)


def test_centerline_x_and_y_come_from_the_same_export(tmp_path):
    # Prefixed copy with an extra column next to the unprefixed one, as in Zimmer worm9 2022-12-05
    for axis in 'XY':
        _write(tmp_path, f'{PREFIX}skeleton_spline_{axis}_coords_avg.csv', 101)
        _write(tmp_path, f'skeleton_spline_{axis}_coords_avg.csv', 100)
        _write(tmp_path, f'skeleton_spline_{axis}_coords.csv', 100)
    files = WormFullVideoPosture._check_ulises_pipeline_files_in_subfolder(str(tmp_path))
    x, y = files['filename_x'], files['filename_y']
    assert x.endswith('_coords_avg.csv') and y.endswith('_coords_avg.csv')
    assert x.replace('_X_', '_Y_') == y
    assert pd.read_csv(x, header=None).shape == pd.read_csv(y, header=None).shape


def test_centerline_y_kept_when_x_has_no_partner(tmp_path, caplog):
    _write(tmp_path, f'{PREFIX}skeleton_spline_X_coords_avg.csv', 100)
    _write(tmp_path, 'skeleton_spline_Y_coords_avg.csv', 100)
    with caplog.at_level(logging.WARNING):
        files = WormFullVideoPosture._check_ulises_pipeline_files_in_subfolder(str(tmp_path))
    assert files['filename_y'].endswith('/skeleton_spline_Y_coords_avg.csv')
    assert 'No Y centerline file matches' in caplog.text


def _vector(n, code):
    return pd.Series([code] * n, index=pd.RangeIndex(n))


def test_short_annotation_is_padded_and_keeps_the_main_annotation(caplog):
    # Centerline-derived annotation 9 frames shorter than the behavior video, as in the gcy mutant worm4
    main = _vector(1000, BehaviorCodes.REV)
    short = _vector(991, BehaviorCodes.SELF_COLLISION)
    with caplog.at_level(logging.WARNING):
        padded = _pad_short_annotation(short, main.index, 'self_collision')
    assert padded.index.equals(main.index)
    assert (padded.iloc[991:] == BehaviorCodes.NOT_ANNOTATED).all()
    combined = main + padded
    assert (combined.iloc[991:] == BehaviorCodes.REV).all()
    assert (combined.iloc[:991] == (BehaviorCodes.REV | BehaviorCodes.SELF_COLLISION)).all()
    assert '9 fewer' in caplog.text


@pytest.mark.parametrize('short', [
    _vector(900, BehaviorCodes.SELF_COLLISION),  # 10% missing: too many to pad silently
    pd.Series([BehaviorCodes.SELF_COLLISION] * 995, index=pd.RangeIndex(5, 1000)),  # not a prefix
])
def test_annotation_that_cannot_be_padded_still_raises(short):
    with pytest.raises(DataSynchronizationError):
        _pad_short_annotation(short, pd.RangeIndex(1000), 'self_collision')
