"""Suggested neuron IDs that also use the activity (off by default)"""
import numpy as np
import pytest

from wbfm.pipeline.traces import full_step_4_make_traces_from_config
from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
from wbfm.utils.nn_utils import neuron_id_activity
from wbfm.utils.nn_utils.neuron_id_activity import ActivityPatterns, activity_correlations, add_activity, \
    load_activity_patterns, save_activity_patterns, trace_correlations
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.projects.project_config_classes import ModularProjectConfig

NAMES = ['AVAL', 'AVAR', 'DA01', 'DB01', 'RID']


@pytest.fixture
def patterns():
    """AVA (one class) is correlated with DA01 and anticorrelated with DB01. RID was never recorded"""
    mean = np.array([[1.5, 1., -1., 0], [1., 0, -.8, 0], [-1., -.8, 0, 0], [0, 0, 0, 0]])
    known = np.ones((4, 4), dtype=bool)
    known[3], known[:, 3] = False, False
    return ActivityPatterns(NAMES, np.array([0, 0, 1, 2, 3]), mean, np.full((4, 4), .2), np.zeros(4), np.full(4, .5),
                            known, .3)


@pytest.fixture
def two_similar_neurons():
    """Neuron 0 is AVAL; 1 and 2 could be DA01 or DB01. Neuron 1 is anticorrelated with AVAL, so it is DB01"""
    p = np.array([[.9, .02, .02, .02, .02, .02], [.02, .02, .5, .4, .02, .04], [.02, .02, .45, .45, .02, .04]])
    z = np.array([[np.nan, -1., 1.], [-1., np.nan, -.8], [1., -.8, np.nan]])
    return p, z


def _slow_calculation(p, z, patterns, num_iterations):
    """The same as add_activity, one pair at a time"""
    def log_normal(x, mean, variance):
        return -(x - mean) ** 2 / variance / 2 - np.log(variance) / 2

    cls, q = patterns.class_of_name, p
    for _ in range(num_iterations):
        new = np.log(p)
        for i in range(len(p)):
            for name in range(len(NAMES)):
                for j in range(len(p)):
                    for other in range(len(NAMES)):
                        a, b = cls[name], cls[other]
                        if np.isfinite(z[i, j]) and patterns.known[a, b] and q[j, other] >= 0.05:
                            new[i, name] += patterns.weight * q[j, other] * (
                                log_normal(z[i, j], patterns.mean[a, b], patterns.variance[a, b])
                                - log_normal(z[i, j], patterns.any_mean[b], patterns.any_variance[b]))
        q = np.exp(new) / np.exp(new).sum(axis=1, keepdims=True)
    return q


def test_activity_tells_similar_neurons_apart(patterns, two_similar_neurons):
    p, z = two_similar_neurons
    new = add_activity(p, z, patterns)
    assert [NAMES[i] for i in new[:, :-1].argmax(axis=1)] == ['AVAL', 'DB01', 'DA01']
    np.testing.assert_allclose(new.sum(axis=1), 1)


@pytest.mark.parametrize('num_iterations', [1, 3])
def test_same_as_the_slow_calculation(patterns, num_iterations):
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(6) * .5, 12) + 1e-3
    p /= p.sum(axis=1, keepdims=True)
    z = rng.normal(0, .7, (12, 12))
    z[rng.random(z.shape) < .1] = np.nan
    patterns = patterns._replace(variance=rng.uniform(.1, .5, (4, 4)), any_mean=rng.normal(0, .3, 4),
                                 any_variance=rng.uniform(.3, .8, 4), known=rng.random((4, 4)) < .7)
    np.testing.assert_allclose(add_activity(p, z, patterns, num_iterations),
                               _slow_calculation(p, z, patterns, num_iterations))


def test_nothing_changes_without_information(patterns, two_similar_neurons):
    p, z = two_similar_neurons
    np.testing.assert_allclose(add_activity(p, np.full_like(z, np.nan), patterns), p)
    np.testing.assert_allclose(add_activity(p, z, patterns._replace(weight=0.)), p)
    np.testing.assert_allclose(add_activity(p, z, patterns._replace(known=np.zeros((4, 4), dtype=bool))), p)


def test_neurons_that_no_network_saw_stay_unknown(patterns, two_similar_neurons):
    p, z = two_similar_neurons
    expected = add_activity(p, z, patterns)
    p = np.insert(p, 1, np.nan, axis=0)
    z = np.insert(np.insert(z, 1, .5, axis=0), 1, .5, axis=1)
    new = add_activity(p, z, patterns)
    assert np.isnan(new[1]).all()
    np.testing.assert_allclose(new[[0, 2, 3]], expected)


def test_correlations_only_use_shared_volumes():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 1000))
    x[1] = 5 - 3 * x[0] + 3 * x[1]
    x[1, :300], x[0, 600:] = np.nan, np.nan  # 300 volumes in common
    x[2, 200:] = np.nan  # Never enough
    x[3] += x[0]
    x[3, 10] = 1e6  # A tracking mistake
    z = trace_correlations(x)
    assert np.isnan(np.diag(z)).all() and np.isnan(z[2]).all()
    np.testing.assert_allclose(np.tanh(z[0, 1]), np.corrcoef(x[:2, 300:600])[0, 1], atol=.01)
    assert np.tanh(z[0, 3]) > .6
    np.testing.assert_allclose(z, z.T)


def test_correlations_do_not_depend_on_a_scale_and_constant_traces_are_not_used():
    x = np.random.default_rng(0).normal(size=(3, 400))
    x[1] += x[0]
    x[2] = 1.
    z = trace_correlations(x)
    np.testing.assert_allclose(trace_correlations(x * np.array([[10.], [.1], [1.]]) + 7), z)
    assert np.isfinite(z[0, 1]) and np.isnan(z[2]).all()


@pytest.mark.parametrize('single_channel', [False, True])
def test_correlations_of_a_project_have_the_order_of_the_neurons(tmp_path, monkeypatch, single_channel):
    sp = make_synthetic_project(tmp_path, single_channel=single_channel)
    full_step_4_make_traces_from_config(ModularProjectConfig(str(sp.project_config_fname)),
                                        allow_only_global_tracker=True)
    project = ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)
    names = list(project.neuron_names)
    with pytest.raises(ValueError, match='volumes in common'):
        activity_correlations(project, names)
    monkeypatch.setattr(neuron_id_activity, 'MIN_SHARED_VOLUMES', 10)
    z = activity_correlations(project, names)
    assert np.isfinite(z[~np.eye(len(names), dtype=bool)]).all()
    order = [3, 0, 5, 1, 4, 2]
    np.testing.assert_allclose(activity_correlations(project, [names[i] for i in order]), z[np.ix_(order, order)])
    # A neuron without traces has no correlations
    assert np.isnan(activity_correlations(project, names + ['neuron_999'])[-1]).all()


def test_patterns_round_trip(tmp_path, patterns):
    save_activity_patterns(tmp_path / 'patterns.npz', patterns)
    loaded = load_activity_patterns(tmp_path / 'patterns.npz')
    assert loaded.names == NAMES and loaded.weight == patterns.weight
    for old, new in zip(patterns[1:-1], loaded[1:-1]):
        np.testing.assert_array_equal(old, new)
    assert loaded.known.dtype == bool
