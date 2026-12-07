import numpy as np
import pandas as pd
from methodtools import lru_cache

from wbfm.utils.projects.finished_project_data import slice_time_like_object


class _Traces:
    def __init__(self, n):
        self.traces = pd.DataFrame({'neuron_001': np.arange(n, dtype=float)})

    @lru_cache(maxsize=4)
    def calc_default_traces(self, **opt):
        return self.traces.copy()


def test_slice_does_not_reuse_traces_cached_on_the_full_object():
    full = _Traces(100)
    assert len(full.calc_default_traces(interpolate_nan=True)) == 100   # fills full's per-instance cache

    seg = slice_time_like_object(full, start=10, stop=40, T=100, copy_obj=True)

    out = seg.calc_default_traces(interpolate_nan=True)
    assert len(out) == 30
    assert out['neuron_001'].iloc[0] == 10
    # the full object keeps its own cache and data
    assert len(full.calc_default_traces(interpolate_nan=True)) == 100
