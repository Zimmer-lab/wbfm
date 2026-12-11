"""
NWB export metadata: segmentation loading edge cases, recording identity, physical units per lab.

Everything is synthetic and tiny; no cluster data.
"""
import numpy as np
import pytest

from wbfm.utils.projects.finished_project_data import _nwb_segmentation_to_tzxy


@pytest.mark.parametrize('lazy', [True, False])
@pytest.mark.parametrize('shape', [(1, 4, 5, 3), (6, 4, 5, 1), (1, 4, 5, 1), (1, 4, 5, 1, 1), (6, 4, 5, 3, 1)])
def test_nwb_segmentation_keeps_singleton_time_and_z(shape, lazy):
    rng = np.random.default_rng(0)
    dat = rng.integers(0, 5, shape).astype(np.uint16)
    out = _nwb_segmentation_to_tzxy(dat, lazy=lazy)
    t, x, y, z = shape[:4]
    assert out.shape == (t, z, x, y)
    np.testing.assert_array_equal(np.asarray(out), dat.reshape(shape[:4]).transpose((0, 3, 1, 2)))


def test_nwb_segmentation_rejects_multichannel():
    with pytest.raises(ValueError, match='single-channel'):
        _nwb_segmentation_to_tzxy(np.zeros((2, 4, 5, 3, 2)), lazy=True)
