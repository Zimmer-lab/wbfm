"""
Optional: also uses the activity to suggest neuron IDs (see docs/red_channel_neuron_ids.md). Off by default, because
IDs that were chosen by their activity make later analyses of the activity by ID circular

Pairs of neurons have typical correlations: e.g. DB01 is active in forward, DA01 in reverse movement, so they have the
opposite correlation with AVA. For each neuron and name, this compares the correlations with all other neurons to the
typical ones of this name. It starts with the names from the networks, so it needs no manual IDs in the project
"""
from pathlib import Path
from typing import List, NamedTuple, Union

import numpy as np

HIGH_PASS_SECONDS = 60
MIN_SHARED_VOLUMES = 250  # Pairs of neurons with fewer volumes in common are not used
MIN_PROBABILITY = 0.05  # Less likely names of the other neurons are not used


class ActivityPatterns(NamedTuple):
    """
    Typical correlations, as Fisher z. Left and right neurons share a class, because their activity is similar

    mean, variance: of each class (rows) with each other class (columns)
    any_mean, any_variance: of any neuron with each class
    known: which pairs of classes were in the training data; the others are not used
    weight: of the activity compared to the networks. Low, because the correlations are not independent of each other
    """
    names: List[str]
    class_of_name: np.ndarray
    mean: np.ndarray
    variance: np.ndarray
    any_mean: np.ndarray
    any_variance: np.ndarray
    known: np.ndarray
    weight: float


def save_activity_patterns(fname: Union[str, Path], patterns: ActivityPatterns):
    np.savez(fname, **patterns._asdict())


def load_activity_patterns(fname: Union[str, Path]) -> ActivityPatterns:
    with np.load(fname) as saved:
        values = {field: saved[field] for field in ActivityPatterns._fields}
    return ActivityPatterns(**{**values, 'names': values['names'].tolist(), 'weight': float(values['weight'])})


def trace_correlations(traces: np.ndarray) -> np.ndarray:
    """Correlations (Fisher z) of traces with shape (neurons, volumes), only from volumes where both were tracked"""
    median = np.nanmedian(traces, axis=1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        # Clipping, because single tracking mistakes give very large values
        x = (traces - median) / (1.4826 * np.nanmedian(np.abs(traces - median), axis=1, keepdims=True))
        tracked = np.isfinite(x).astype(float)
        x = np.where(tracked > 0, np.clip(x, -8, 8), 0)
        n = tracked @ tracked.T
        mean = x @ tracked.T / n
        variance = x ** 2 @ tracked.T / n - mean ** 2
        r = (x @ x.T / n - mean * mean.T) / np.sqrt(variance * variance.T)
    r[n < MIN_SHARED_VOLUMES] = np.nan
    np.fill_diagonal(r, np.nan)
    return np.arctanh(np.clip(r, -0.95, 0.95))


def activity_correlations(project_data, neurons: List[str]) -> np.ndarray:
    """Correlations (Fisher z) between all neurons of a project; nan if two neurons were rarely tracked together"""
    df = project_data.calc_default_traces(
        min_nonnan=0, filter_mode='rolling_mean', nan_tracking_failure_points=True, raise_error_on_empty=False,
        high_pass_bleach_correct=True, high_pass_sigma_seconds=HIGH_PASS_SECONDS, use_physical_time=False,
        remove_tail_neurons=False, remove_invalid_neurons=False)
    correlations = trace_correlations(df.reindex(columns=neurons).to_numpy(dtype=float).T)
    if not np.isfinite(correlations).any():
        raise ValueError(f"The activity can't be used: no two neurons have {MIN_SHARED_VOLUMES} volumes in common")
    return correlations


def add_activity(probabilities: np.ndarray, correlations: np.ndarray, patterns: ActivityPatterns, num_iterations=5) \
        -> np.ndarray:
    """
    New probabilities (neurons, names + 1), using the correlations with the other neurons and their likely names

    Repeated, because better names of the other neurons give better names here. The last column, 'another cell', gets no
    evidence from the activity
    """
    seen = np.isfinite(probabilities).all(axis=1)
    log_p = np.log(np.maximum(probabilities[seen], 1e-6))
    z = correlations[np.ix_(seen, seen)]
    usable = np.isfinite(z).astype(float)
    z = np.where(usable > 0, z, 0)
    to_class = np.eye(len(patterns.mean))[patterns.class_of_name]
    known = patterns.known.astype(float)
    variance, any_variance = patterns.variance, patterns.any_variance
    p = probabilities[seen]
    for _ in range(num_iterations):
        others = np.where(p[:, :-1] < MIN_PROBABILITY, 0, p[:, :-1]) @ to_class
        # Sums over the other neurons: number, z and z^2 for each neuron and class of the others
        n, z1, z2 = usable @ others, z @ others, z ** 2 @ others
        log_this = z2 @ (-known / variance / 2).T + z1 @ (known * patterns.mean / variance).T \
            - n @ (known * (np.log(variance) + patterns.mean ** 2 / variance) / 2).T
        log_any = (-(z2 / 2 - z1 * patterns.any_mean + n * patterns.any_mean ** 2 / 2) / any_variance
                   - n * np.log(any_variance) / 2) @ known.T
        evidence = (log_this - log_any) @ to_class.T
        new = log_p + patterns.weight * np.pad(evidence, ((0, 0), (0, 1)))
        p = np.exp(new - np.logaddexp.reduce(new, axis=1, keepdims=True))
    result = np.full_like(probabilities, np.nan)
    result[seen] = p
    return result
