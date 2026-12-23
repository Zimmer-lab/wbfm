"""
The GUI says which raw channel each image layer and trace shows, and offers inverted ratios (red over green) for
neurons whose activity indicator is in Ch0 (#1163)
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from wbfm.utils.general.utils_paper import trace_mode_label
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.utils.visualization.napari_from_project_data_class import image_layer_names

T = 20
NEURONS = ['neuron_001', 'neuron_002']


def _traces(rng):
    cols = {}
    for i, name in enumerate(NEURONS):
        cols[(name, 'area')] = np.full(T, 10.)
        cols[(name, 'intensity_image')] = 100. * (1 + rng.random(T))
        cols[(name, 'label')] = np.full(T, i + 1.)
        for c in 'xyz':
            cols[(name, c)] = np.full(T, 1. + i)
    df = pd.DataFrame(cols)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def _project_with_channels(red, green, single_channel=False):
    cfg = SimpleNamespace(has_valid_self_path=True, raw_channel_name=lambda red_not_green: red if red_not_green else green)
    return SimpleNamespace(project_config=cfg, is_single_channel=single_channel)


def test_raw_channel_name_from_folder_names():
    fnames = {True: ('/raw/2026-01-01_worm1_Ch0', False), False: ('/raw/2026-01-01_worm1_Ch1/x_Ch1bigtiff.btf', True)}
    cfg = SimpleNamespace(get_raw_data_fname=lambda red_not_green: fnames[red_not_green])
    assert ModularProjectConfig.raw_channel_name(cfg, red_not_green=True) == 'Ch0'
    assert ModularProjectConfig.raw_channel_name(cfg, red_not_green=False) == 'Ch1'
    cfg = SimpleNamespace(get_raw_data_fname=lambda red_not_green: (None, False))
    assert ModularProjectConfig.raw_channel_name(cfg, red_not_green=True) is None


def test_image_layer_names():
    assert image_layer_names(_project_with_channels('Ch0', 'Ch1')) == \
        {'Red data': 'Reference (Ch0)', 'Green data': 'Signal (Ch1)'}
    # Both layers of a single-channel project show the one channel, which may be Ch0
    assert image_layer_names(_project_with_channels('Ch0', 'Ch0', single_channel=True)) == \
        {'Red data': 'Reference (Ch0, same data as signal)', 'Green data': 'Signal (Ch0)'}
    assert image_layer_names(_project_with_channels('Ch0', 'Ch1', single_channel=True)) == \
        {'Red data': 'Reference (Ch0, same data as signal)', 'Green data': 'Signal (Ch0)'}
    assert image_layer_names(_project_with_channels(None, None)) == {'Red data': 'Reference', 'Green data': 'Signal'}
    # E.g. a standalone NWB file
    assert image_layer_names(SimpleNamespace(project_config=None, is_single_channel=False)) == \
        {'Red data': 'Reference', 'Green data': 'Signal'}


def test_trace_mode_labels_name_the_channels():
    assert trace_mode_label('green', 'Ch0', 'Ch1') == 'Signal (Ch1)'
    assert trace_mode_label('ratio', 'Ch0', 'Ch1') == 'Ratio: signal / reference (Ch1 / Ch0)'
    assert trace_mode_label('inverted_ratio', 'Ch0', 'Ch1') == 'Inverted ratio: reference / signal (Ch0 / Ch1)'
    assert trace_mode_label('inverted_dr_over_r_20', 'Ch0', 'Ch1') == \
        'Inverted dR/R: reference / signal (Ch0 / Ch1), R0 = 20th percentile'
    assert trace_mode_label('ratio') == 'Ratio: signal / reference'
    # Single channel: no claim that the channel is green or the activity indicator
    assert trace_mode_label('green', 'Ch0', 'Ch0', single_channel=True) == 'Fluorescence (Ch0)'
    assert trace_mode_label('df_over_f_50', 'Ch0', 'Ch0', single_channel=True) == 'dF/F (Ch0), F0 = median'
    # Old single-channel projects whose Ch0 folder was copied to Ch1 to get through the two-channel pipeline
    assert trace_mode_label('green', 'Ch0', 'Ch1', single_channel=True) == 'Fluorescence (Ch0)'
    assert trace_mode_label('tmac', 'Ch0', 'Ch1') == 'tmac'


@pytest.mark.parametrize('inverted, regular', [('inverted_ratio', 'ratio'),
                                               ('inverted_dr_over_r_20', 'dr_over_r_20'),
                                               ('inverted_dr_over_r_50', 'dr_over_r_50')])
def test_inverted_modes_swap_the_channels(tmp_path, inverted, regular):
    rng = np.random.default_rng(0)
    red, green = _traces(rng), _traces(rng)
    opts = dict(calculation_mode='integration', bleach_correct=False, filter_mode='no_filtering',
                remove_outliers=False)
    project = ProjectData(str(tmp_path), ModularProjectConfig(None), red_traces=red, green_traces=green)
    swapped = ProjectData(str(tmp_path), ModularProjectConfig(None), red_traces=green, green_traces=red)
    for name in NEURONS:
        _, y = project.calculate_traces(neuron_name=name, channel_mode=inverted, **opts)
        _, expected = swapped.calculate_traces(neuron_name=name, channel_mode=regular, **opts)
        np.testing.assert_allclose(y, expected)
    _, ratio = project.calculate_traces(neuron_name=NEURONS[0], channel_mode='ratio', **opts)
    _, inverted_ratio = project.calculate_traces(neuron_name=NEURONS[0], channel_mode='inverted_ratio', **opts)
    np.testing.assert_allclose(np.asarray(inverted_ratio), 1 / np.asarray(ratio))
