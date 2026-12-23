"""Correlation layers in the trace explorer: need the traces of all neurons, which are calculated while the GUI is idle."""
import warnings
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from wbfm.gui.utils.napari_trace_explorer import NapariTraceExplorer
from wbfm.utils.external.utils_pandas import correlate_columns
from wbfm.utils.visualization.napari_from_project_data_class import DirectLabelColormap, LabelColors

NAMES = ['neuron_001', 'neuron_002', 'neuron_003']


@pytest.fixture
def ui():
    """Only the trace calculation of the GUI; the trace of each neuron is its number, plus 10 for the green channel"""
    def calc_default_traces(neuron_names, channel_mode, **_):
        warnings.warn('Few points')
        return pd.DataFrame({n: [int(n[-1]) + 10. * (channel_mode == 'green')] * 2 for n in neuron_names})

    ui = NapariTraceExplorer.__new__(NapariTraceExplorer)
    ui.options = dict(channel_mode='red', residual_mode='none', nan_using_ppca_manifold=False)
    ui.mode = 'traces'
    dropdown = SimpleNamespace(findText=NAMES.index)
    ui.__dict__.update(dat=SimpleNamespace(x_for_plots=[0, 1], calc_default_traces=Mock(side_effect=calc_default_traces)),
                       neurons_by_channel={'red': NAMES, 'green': NAMES[:2]}, current_neuron_name='neuron_002',
                       changeNeuronDropdown=dropdown, get_trace_opt=lambda: dict(ui.options), logger=Mock(),
                       changeTraceTrackletDropdown=SimpleNamespace(currentText=lambda: ui.mode),
                       _calculated_traces=defaultdict(dict), _idle_timer=Mock())
    return ui


def calculated(ui):
    return [call[1]['neuron_names'] for call in ui.dat.calc_default_traces.call_args_list]


def test_only_the_shown_trace_is_calculated(ui):
    ui.update_stored_trace_time_series()
    assert ui.y_trace_mode.tolist() == [2, 2]
    ui.y_trace_mode[:] = 0  # Does not change the remembered trace
    ui.update_stored_trace_time_series()
    assert ui.y_trace_mode.tolist() == [2, 2]
    assert calculated(ui) == [('neuron_002',)]
    ui._idle_timer.start.assert_called()


def test_other_traces_are_calculated_one_by_one(ui, recwarn):
    ui.update_stored_trace_time_series()
    assert len(recwarn) == 1
    for _ in range(5):
        ui._calculate_other_traces()
    assert len(recwarn) == 1  # No warnings about neurons that are not shown
    assert calculated(ui) == [('neuron_002',), ('neuron_001',), ('neuron_003',)]
    pd.testing.assert_frame_equal(ui.df_of_current_traces, pd.DataFrame({n: [int(n[-1])] * 2 for n in NAMES}, dtype=float))
    assert len(calculated(ui)) == 3
    # Other options: remembered separately
    ui.options['channel_mode'] = 'green'
    ui._calculate_other_traces()
    assert ui.df_of_current_traces.iloc[0].to_dict() == {'neuron_001': 11, 'neuron_002': 12}
    assert calculated(ui)[3:] == [('neuron_001',), ('neuron_002',)]
    ui.options['channel_mode'] = 'red'
    assert ui.df_of_current_traces.iloc[0].tolist() == [1, 2, 3]
    assert len(calculated(ui)) == 5
    # If the user does not wait, all missing traces are calculated together, which is faster
    ui.options['filter_mode'] = 'gaussian'
    ui._calculate_other_traces()
    assert ui.df_of_current_traces.iloc[0].tolist() == [1, 2, 3]
    assert calculated(ui)[5:] == [('neuron_001',), ('neuron_002', 'neuron_003')]


def test_residual_modes_need_all_neurons(ui):
    ui.options['residual_mode'] = 'pca'
    ui.update_stored_trace_time_series()
    assert ui.y_trace_mode.tolist() == [2, 2]
    assert ui.df_of_current_traces.shape == (2, 3)
    assert calculated(ui) == [tuple(NAMES)]


def test_nothing_is_calculated_in_advance_if_not_useful_or_slow(ui):
    ui.mode = 'tracklets'
    ui._calculate_other_traces()
    ui.mode = 'traces'
    ui.options['nan_using_ppca_manifold'] = True
    ui._calculate_other_traces()
    assert not calculated(ui)
    ui.options['nan_using_ppca_manifold'] = False
    ui.dat.calc_default_traces.side_effect = ValueError
    ui._calculate_other_traces()
    ui._idle_timer.start.assert_not_called()


def test_correlations_are_the_same_as_in_pandas():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(100, 6)).cumsum(axis=0) + 1000, columns=list('abcdef'))
    df[rng.random(df.shape) < 0.2] = np.nan
    df['e'], df['f'] = np.nan, -df['a']
    for y in (df['a'], df['b'].iloc[:80], df['e']):
        pd.testing.assert_series_equal(correlate_columns(df, y), df.corrwith(y))
    df['c'] = np.where(df['a'].isna(), np.nan, 11.124414841767946)  # Rounding errors would give a correlation of ~1e-17
    assert correlate_columns(df, df['b']).isna().tolist() == [False, False, True, False, True, False]
    assert correlate_columns(df, df['c']).isna().all()


@pytest.mark.skipif(DirectLabelColormap is None, reason='Old napari version')
@pytest.mark.parametrize('dtype', [np.uint8, np.uint16, np.int16])
def test_colors_are_the_same_as_in_napari(dtype):
    colors = {0: 'transparent', 2: [1, 0, 0, 1], 7: [0, .5, 1, 1], 100: [1, 0, 0, 1], None: 'black'}
    fast, slow = LabelColors(color_dict=colors), DirectLabelColormap(color_dict=colors)
    np.testing.assert_array_equal(fast._get_mapping_from_cache(np.dtype(dtype)),
                                  slow._get_mapping_from_cache(np.dtype(dtype)))
    labels = np.array([[0, 1, 2], [7, 100, 101]], dtype=dtype)
    np.testing.assert_array_equal(fast.map(labels), slow.map(labels))
