"""The reference diagnostics must find a known residual shift between two references, and none between equal ones."""
import numpy as np
from scipy import ndimage

from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import tile_residuals


def _blobs(seed=0, shape=(12, 128, 128), n=60):
    rng = np.random.default_rng(seed)
    v = np.zeros(shape, dtype=np.float32)
    for z, y, x in zip(rng.integers(2, shape[0] - 2, n), rng.integers(8, shape[1] - 8, n),
                       rng.integers(8, shape[2] - 8, n)):
        v[z, y, x] = 100
    return ndimage.gaussian_filter(v, (1, 2.5, 2.5)) + 10


def test_known_shift_is_found():
    ref = _blobs()
    moved = ndimage.shift(ref, (0, 3, -2), order=1, mode='nearest')
    tiles = [(0, 128, 0, 128)]
    sh, ncc = tile_residuals(ref, moved, tiles, np.array([True]))
    np.testing.assert_allclose(np.abs(sh[0]), [0, 3, 2], atol=0.3)
    sh0, ncc0 = tile_residuals(ref, ref, tiles, np.array([True]))
    np.testing.assert_allclose(sh0[0], 0, atol=1e-6)
    assert ncc0[0] > 0.999 and ncc[0] < ncc0[0]

