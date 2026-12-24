"""Traces with a linear model that removes the red signal and motion (channel_mode='linear_model' and similar)."""
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd

from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.projects.plotting_classes import TracePlotter


def test_neurons_are_not_mixed_up(request):
    """All calls shared one LinearRegression, so neurons that were calculated at the same time used each other's fit"""
    request.addfinalizer(partial(sys.setswitchinterval, sys.getswitchinterval()))
    sys.setswitchinterval(1e-5)  # Makes mix-ups between threads very likely
    rng, names = np.random.default_rng(0), [f'neuron_{i:03d}' for i in range(100)]
    red, green = (pd.DataFrame({(n, c): 1000 + rng.random(300) for n in names
                                for c in ('intensity_image', 'area', 'x', 'y')}) for _ in range(2))
    plotter = TracePlotter(red, green, None, channel_mode='linear_model', calculation_mode='integration')
    expected = pd.DataFrame({n: plotter.calculate_traces(n) for n in names})

    with ThreadPoolExecutor(max_workers=8) as executor:
        in_threads = pd.DataFrame(dict(zip(names, executor.map(plotter.calculate_traces, names))))
    pd.testing.assert_frame_equal(in_threads, expected)

    project = SimpleNamespace(_trace_plotter=plotter,
                              calculate_traces=lambda neuron_name: (None, plotter.calculate_traces(neuron_name)))
    pd.testing.assert_frame_equal(ProjectData.calc_raw_traces.__wrapped__(project, tuple(names)), expected)
