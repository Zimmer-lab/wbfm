"""Reconstruct standardized distances using the EM update from Allen Tran's ppca 0.0.4 (Apache-2.0).

Adapted for the trace cache: retain the previous projection for imputation, reuse the residual buffer,
and compute only the fitted projection that the outlier detector consumes. See ppca-LICENSE.txt.
"""
import numpy as np
import numexpr as ne
from scipy.linalg import orth


def _squared_error(data, projection, missing, workspace):
    # Keep NumPy's original contiguous sum order. In particular missing positions also contribute
    # their squared imputed value to this version of PPCA's noise update.
    ne.evaluate('(where(missing, 0.0, projection) - data) ** 2', out=workspace)
    return np.sum(workspace)


def reconstruct_distances(normalized, valid_columns, dimension, verbose=False):
    """Return the PPCA reconstruction of the columns with at least min_obs observations."""
    if np.isinf(normalized).any() or np.isnan(normalized).all():
        # Same finite-data requirement and handling as PPCA.fit.
        normalized[np.isinf(normalized)] = np.max(normalized[np.isfinite(normalized)])
    data = normalized.copy(order='C') if valid_columns.all() else normalized[:, valid_columns].copy(order='C')
    rows, cols = data.shape
    means = np.nanmean(data, axis=0)
    stds = np.nanstd(data, axis=0)
    data -= means
    data /= stds
    missing = np.isnan(data)
    n_missing = np.sum(missing)
    data[missing] = 0

    if dimension is None:
        dimension = cols
    loadings = np.random.randn(cols, dimension)
    gram = np.dot(loadings.T, loadings)
    scores = np.dot(np.dot(data, loadings), np.linalg.inv(gram))
    projection = np.dot(scores, loadings.T)
    workspace = np.empty_like(projection)
    variance = _squared_error(data, projection, missing, workspace) / (rows * cols - n_missing)
    previous_objective = np.inf
    iteration = 0

    while True:
        covariance = np.linalg.inv(np.eye(dimension) + gram / variance)
        previous_variance = variance
        if n_missing:
            ne.evaluate('where(missing, projection, data)', out=data, casting='unsafe')
        scores = np.dot(np.dot(data, loadings), covariance) / variance
        score_gram = np.dot(scores.T, scores)
        loadings = np.dot(np.dot(data.T, scores), np.linalg.pinv(score_gram + rows * covariance))
        gram = np.dot(loadings.T, loadings)
        np.dot(scores, loadings.T, out=projection)
        error = _squared_error(data, projection, missing, workspace)
        variance = (error + rows * np.sum(gram * covariance) + n_missing * previous_variance) / (rows * cols)

        logdet = np.log(np.linalg.det(covariance))
        if np.isinf(logdet):
            logdet = abs(np.linalg.slogdet(covariance)[1])
        objective = (rows * (cols * np.log(variance) + np.trace(covariance) - logdet)
                     + np.trace(score_gram) - n_missing * np.log(previous_variance))
        change = abs(objective / previous_objective - 1)
        if verbose:
            print(change)
        if change < 0.02 and iteration > 5:
            break
        iteration += 1
        previous_objective = objective

    basis = orth(loadings)
    values, vectors = np.linalg.eig(np.cov(np.dot(data, basis).T))
    basis = np.dot(basis, vectors[:, np.flipud(np.argsort(values))])
    return np.dot(np.dot(data, basis), basis.T)
