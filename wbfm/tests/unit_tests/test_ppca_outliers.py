"""Numerical regressions for the paper and freely moving tracking paths."""
import hashlib
import warnings

import numpy as np
import pandas as pd
import pytest
from ppca import PPCA
from sklearn.metrics.pairwise import nan_euclidean_distances

from wbfm.utils.tracklets.postprocess_tracking import OutlierRemoval, _frame_distances
from wbfm.utils.tracklets.ppca_reconstruction import reconstruct_distances


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('partial', [False, True])
def test_pair_distances_preserve_sklearn_rounding(dtype, partial):
    positions = np.random.default_rng(42).normal(size=(592, 3)).astype(dtype)
    positions[::3] = np.nan
    positions[1] = positions[2]
    if partial:
        positions[::5, 1] = np.nan
    assert _frame_distances(positions).tobytes() == nan_euclidean_distances(positions).tobytes()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reconstruction_matches_published_ppca(dtype):
    rng = np.random.default_rng(725)
    distances = rng.normal(size=(90, 150)).astype(dtype)
    distances[rng.random(distances.shape) < 0.3] = np.nan
    distances[:, 0] = 0  # diagonal pair, zero variance
    distances[4:, 3] = np.nan  # fewer than min_obs
    state = np.random.get_state()
    try:
        np.random.seed(123)
        model = PPCA()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            model.fit(data=distances.copy(), d=3, tol=0.02, min_obs=10)
            valid = np.sum(~np.isnan(distances), axis=0) >= 10
            np.random.seed(123)
            result = reconstruct_distances(distances, valid, 3)
        assert np.dot(model.transform(), model.C.T).tobytes() == result.tobytes()
    finally:
        np.random.set_state(state)


# SHA-256 of the three stacked boolean iteration masks produced by 620ef81c with these inputs.
@pytest.mark.parametrize('seed, n, length, dtype, digest', [
    (11, 12, 100, np.float32, '912915bdb1f45974f6c6eb99f2df10ede29ebc8ed1057e30d94dd18bc52d8a64'),
    (27, 21, 140, np.float64, 'bedc10d5dac5e0d25b7a3cd2c168c235140e46a196072844cbf5495a6794724f'),
    (45, 38, 190, np.float64, '464b7908ea9d4f735863effbe01c7a07956b8c2df7855ab4b98114a92ea960e5'),
])
def test_removed_indices_match_legacy_iterations(seed, n, length, dtype, digest):
    rng = np.random.default_rng(seed)
    positions = rng.normal(50, 10, (n, 3)) + rng.normal(0, .3, (length, n, 3))
    positions += np.einsum('tr,rnc->tnc', rng.normal(size=(length, 3)), rng.normal(size=(3, n, 3)))
    outliers = rng.random((length, n)) < .035
    positions[outliers] += rng.normal(0, 30, (outliers.sum(), 3))
    positions[rng.random((length, n)) < .3] = np.nan
    positions[::7, 0, 0] = np.nan
    positions[:length // 2, 1, :] = np.nan
    positions[length // 2:, 2, :] = np.nan
    names = [f'n{i:03}' for i in range(n)]
    coords = ['x', 'y', 'z']
    tracks = pd.DataFrame(positions.astype(dtype).reshape(length, -1),
                          columns=pd.MultiIndex.from_product([names, coords]))
    removal = OutlierRemoval.load_from_arrays(tracks, coords, None, names, 0, num_outliers_tol=0)
    state = np.random.get_state()
    try:
        np.random.seed(123)
        removal.iteratively_remove_outliers_using_ppca(max_iter=3)
    finally:
        np.random.set_state(state)
    masks = np.stack(removal.all_matrices_to_remove)
    assert hashlib.sha256(masks.tobytes()).hexdigest() == digest
    np.testing.assert_array_equal(removal.total_matrix_to_remove, masks.any(axis=0))
