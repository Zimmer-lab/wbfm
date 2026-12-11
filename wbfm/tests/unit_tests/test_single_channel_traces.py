"""
Single-channel projects (dataset_params.single_channel; see docs/single_channel_design.md): loading, trace extraction
(step 4), and trace semantics, on tiny synthetic projects (wbfm/tests/fixtures/synthetic_project.py).

Two-channel projects are run through the same steps to check that they behave as before.
"""
import os

import numpy as np
import pandas as pd
import pytest

from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
from wbfm.utils.general.utils_paper import paper_trace_settings, channel_mode_for_project, \
    channel_mode_requires_two_channels, default_channel_mode
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.projects.project_config_classes import ModularProjectConfig

TWO_CHANNEL_MODES = ['ratio', 'dr_over_r_50', 'dr_over_r_20', 'ratio_df_over_f_20', 'linear_model',
                     'linear_model_then_ratio', 'green_rolling_ransac', 'ratio_rolling_ransac', 'tmac']
RAW_TRACE_OPT = dict(filter_mode='no_filtering', remove_outliers=False, min_nonnan=None,
                     rename_neurons_using_manual_ids=False)


def _run_step_4(sp):
    from wbfm.pipeline.traces import full_step_4_make_traces_from_config
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True)
    return sp


@pytest.fixture(scope='module')
def single_project(tmp_path_factory):
    return _run_step_4(make_synthetic_project(tmp_path_factory.mktemp('single'), single_channel=True))


@pytest.fixture(scope='module')
def two_channel_project(tmp_path_factory):
    return _run_step_4(make_synthetic_project(tmp_path_factory.mktemp('two'), single_channel=False))


def _load(sp) -> ProjectData:
    return ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)


def _ground_truth_df_over_f(sp, df_result: pd.DataFrame, quantile: float) -> pd.DataFrame:
    """activity / F0 - 1, with F0 computed on the frames that are valid in the result (like the trace modes)"""
    activity = sp.activity.copy()
    activity.index = df_result.index
    activity = activity.where(~df_result.isna())
    if quantile == 0.5:
        f0 = activity.median()
    else:
        f0 = activity.quantile(quantile)
    return activity / f0 - 1


def _check_complete_fitted_trace(p, sp, channel_mode, quantile):
    """Independent model fit on raw voxel sums, including the final frame."""
    from scipy.optimize import curve_fit
    t = np.arange(len(sp.masks))
    def bleach_curve(t, amplitude, tau):
        return amplitude * np.exp(-t / tau)

    def fitted_signal(video):
        signal = np.column_stack([[np.sum(video[i][sp.masks[i] == g + 1].astype(float) - 75) for i in t]
                                  for g in range(len(sp.neuron_names))])
        for g in range(signal.shape[1]):
            params, _ = curve_fit(bleach_curve, t, signal[:, g], p0=(signal[0, g], 40))
            signal[:, g] /= bleach_curve(t, *params)
        return signal

    fitted = fitted_signal(p.green_data)
    if not p.is_single_channel:
        fitted /= fitted_signal(p.red_data)
    expected = fitted / np.quantile(fitted, quantile, axis=0) - 1
    actual = p.calc_default_traces(channel_mode=channel_mode, **RAW_TRACE_OPT)
    np.testing.assert_allclose(actual[sp.neuron_names], expected, atol=1e-4)


##
## Helpers (no project needed)
##

def test_paper_trace_settings_two_channel_unchanged():
    expected = dict(interpolate_nan=True, filter_mode='rolling_mean', min_nonnan=0.75,
                    nan_tracking_failure_points=True, nan_using_ppca_manifold=True, channel_mode='dr_over_r_50',
                    use_physical_time=True, rename_neurons_using_manual_ids=True, always_keep_manual_ids=True,
                    only_keep_confident_ids=True, manual_id_confidence_threshold=0, high_pass_bleach_correct=False)
    assert paper_trace_settings() == expected
    assert paper_trace_settings(single_channel=False) == expected
    single = paper_trace_settings(single_channel=True)
    assert single['channel_mode'] == 'df_over_f_50'
    assert single['bleach_correct'] is True
    assert {k: v for k, v in single.items() if k not in ('channel_mode', 'bleach_correct')} == \
           {k: v for k, v in expected.items() if k != 'channel_mode'}


def test_channel_mode_helpers():
    assert default_channel_mode(False) == 'dr_over_r_50'
    assert default_channel_mode(True) == 'df_over_f_50'
    for mode in TWO_CHANNEL_MODES:
        assert channel_mode_requires_two_channels(mode)
        assert channel_mode_for_project(mode, single_channel=False) == mode
        assert not channel_mode_requires_two_channels(channel_mode_for_project(mode, single_channel=True))
    for mode in ['red', 'green', 'df_over_f_20', 'df_over_f_50']:
        assert not channel_mode_requires_two_channels(mode)
        assert channel_mode_for_project(mode, single_channel=True) == mode
    assert channel_mode_for_project('dr_over_r_20', True) == 'df_over_f_20'
    assert channel_mode_for_project('ratio', True) == 'df_over_f_50'


##
## Loading
##

def test_loading_before_traces(tmp_path):
    for single_channel in [True, False]:
        sp = make_synthetic_project(tmp_path, single_channel=single_channel)
        p = _load(sp)
        assert p.is_single_channel == single_channel
        assert p.project_config.is_single_channel == single_channel
        assert p.default_channel_mode == ('df_over_f_50' if single_channel else 'dr_over_r_50')
        assert p.check_preprocessed_data()
        assert not p.check_traces()
        assert p.red_traces is None and p.green_traces is None
        if single_channel:
            np.testing.assert_array_equal(p.red_data[:], p.green_data[:])
        else:
            assert not np.array_equal(p.red_data[:], p.green_data[:])


@pytest.mark.parametrize('single_channel', [True, False])
def test_loading_with_red_traces_but_no_green_traces(tmp_path, single_channel):
    """Used to crash in _load_data_from_configs (green_traces.replace on None)"""
    sp = make_synthetic_project(tmp_path, single_channel=single_channel)
    cols = pd.MultiIndex.from_product([sp.neuron_names, ['intensity_image', 'area', 'z', 'x', 'y']])
    df_red = pd.DataFrame(np.ones((len(sp.activity), len(cols))), columns=cols)
    df_red.loc[0, (sp.neuron_names[0], 'area')] = 0  # Empty ROI marks the measurement missing
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    traces_cfg = cfg.get_traces_config()
    traces_cfg.save_data_in_local_project(df_red, os.path.join('4-traces', 'red_traces.h5'))
    traces_cfg.config['traces']['red'] = os.path.join('4-traces', 'red_traces.h5')
    traces_cfg.config['traces']['green'] = os.path.join('4-traces', 'green_traces.h5')  # Does not exist
    traces_cfg.update_self_on_disk()

    p = _load(sp)
    assert p.red_traces is not None
    assert np.isnan(p.red_traces.iloc[0, 0])
    if single_channel:
        pd.testing.assert_frame_equal(p.red_traces, p.green_traces)
        assert p.green_traces is not p.red_traces
    else:
        assert p.green_traces is None
        assert not p.check_traces()


##
## Step 4: extraction, files, summary plots
##

def test_step_4_files(single_project, two_channel_project):
    for sp in [single_project, two_channel_project]:
        traces_dir = sp.project_dir / '4-traces'
        files = os.listdir(traces_dir)
        for fname in ['red_traces.h5', 'green_traces.h5', 'paper_traces.h5', 'paper_traces_red.h5',
                      'paper_traces_green.h5', 'paper_traces_no_interpolation.h5', 'red_integration-grid-.png']:
            assert fname in files, f"{fname} missing for single_channel={sp.single_channel}: {files}"
        cache_files = os.listdir(sp.project_dir / '.cache')
        grid_files = [f for f in files if f.endswith('-grid-.png')]
        if sp.single_channel:
            assert 'paper_traces_f20.h5' in cache_files and 'paper_traces_r20.h5' not in cache_files
            assert not any(f.startswith('ratio') or f.startswith('green') for f in grid_files), grid_files
            assert 'df_over_f_50_integration_outliers_removed_rolling_mean-grid-.png' in grid_files
        else:
            assert 'paper_traces_r20.h5' in cache_files and 'paper_traces_f20.h5' not in cache_files
            assert 'ratio_integration_outliers_removed_rolling_mean-grid-.png' in grid_files
            assert 'green_integration-grid-.png' in grid_files
        for fname in ['paper_traces.h5', 'paper_traces_residual.h5', 'paper_traces_global.h5',
                      'paper_traces_global_1.h5', 'paper_traces_no_interpolation.h5']:
            assert fname in cache_files

        p = _load(sp)
        assert p.check_traces()
        assert p.red_traces.shape == p.green_traces.shape
        assert p.neuron_names == sp.neuron_names


def test_single_channel_traces_identical(single_project):
    p = _load(single_project)
    pd.testing.assert_frame_equal(p.red_traces, p.green_traces)
    df_red = pd.read_hdf(single_project.project_dir / '4-traces' / 'red_traces.h5')
    df_green = pd.read_hdf(single_project.project_dir / '4-traces' / 'green_traces.h5')
    pd.testing.assert_frame_equal(df_red, df_green)


def test_two_channel_traces_differ(two_channel_project):
    p = _load(two_channel_project)
    intensity = (slice(None), 'intensity_image')
    assert not np.allclose(p.red_traces.loc[:, intensity].values, p.green_traces.loc[:, intensity].values,
                           equal_nan=True)
    # Same masks (centroids are intensity-weighted, so they differ slightly)
    for c in ['area', 'label']:
        pd.testing.assert_frame_equal(p.red_traces.loc[:, (slice(None), c)], p.green_traces.loc[:, (slice(None), c)])


def test_region_props_single_video_read_once(single_project):
    from wbfm.utils.general.postprocessing.utils_metadata import region_props_all_volumes
    p = _load(single_project)
    opt = dict(reindexed_masks=p.segmentation, red_video=p.red_data, frame_list=[0, 1, 2], params_start_volume=0,
               name_mode='neuron')
    red, green = region_props_all_volumes(green_video=None, **opt)
    assert red is green
    red2, green2 = region_props_all_volumes(green_video=p.green_data, **opt)
    assert red.keys() == red2.keys() == green2.keys()
    for i in red:
        for k in red[i]:
            np.testing.assert_array_equal(red[i][k], green2[i][k])


##
## Trace semantics
##

@pytest.mark.parametrize('channel_mode', TWO_CHANNEL_MODES)
def test_two_channel_modes_raise_on_single_channel(single_project, channel_mode):
    p = _load(single_project)
    with pytest.raises(ValueError, match='single-channel'):
        p.calc_default_traces(channel_mode=channel_mode, **RAW_TRACE_OPT)
    with pytest.raises(ValueError, match='single-channel'):
        p.calculate_traces(channel_mode=channel_mode, calculation_mode='integration',
                           neuron_name=p.neuron_names[0])


def test_paper_traces_ratio_raise_on_single_channel(single_project):
    p = _load(single_project)
    for mode in ['dr_over_r_50', 'dr_over_r_20', 'ratio']:
        with pytest.raises(ValueError, match='single-channel'):
            p.calc_paper_traces(channel_mode=mode)
    with pytest.raises(ValueError):
        p.calc_default_traces(channel_mode='dr_over_r_50', use_paper_options=True)
    with pytest.raises(ValueError):
        p.data_cacher.calc_paper_traces_r20()


def test_single_channel_defaults(single_project):
    p = _load(single_project)
    df_default = p.calc_default_traces(**RAW_TRACE_OPT)
    df_explicit = p.calc_default_traces(channel_mode='df_over_f_50', **RAW_TRACE_OPT)
    pd.testing.assert_frame_equal(df_default, df_explicit)

    # Paper traces: default and explicit dispatch give the cached single-channel dF/F
    df_paper = p.calc_paper_traces()
    pd.testing.assert_frame_equal(df_paper, p.calc_paper_traces(channel_mode='df_over_f_50'))
    pd.testing.assert_frame_equal(df_paper, pd.read_hdf(single_project.project_dir / '4-traces' / 'paper_traces.h5'))
    pd.testing.assert_frame_equal(p.calc_paper_traces(channel_mode='df_over_f_20'), p.data_cacher.calc_paper_traces_f20())
    pd.testing.assert_frame_equal(p.calc_paper_traces(channel_mode='red'), p.calc_paper_traces(channel_mode='green'))
    _ = p.calc_paper_traces(channel_mode='df_over_f_50', interpolate_nan=False)
    with pytest.raises(ValueError):
        p.calc_paper_traces(channel_mode='df_over_f_20', interpolate_nan=False)

    names = p.data_cacher.list_of_paper_trace_methods(return_simple_names=True)
    assert 'paper_traces_f20' in names and 'paper_traces_r20' not in names


def test_two_channel_defaults_unchanged(two_channel_project):
    p = _load(two_channel_project)
    df_default = p.calc_default_traces(**RAW_TRACE_OPT)
    df_explicit = p.calc_default_traces(channel_mode='dr_over_r_50', **RAW_TRACE_OPT)
    pd.testing.assert_frame_equal(df_default, df_explicit)
    df_paper = p.calc_paper_traces()
    pd.testing.assert_frame_equal(df_paper, p.calc_paper_traces(channel_mode='dr_over_r_50'))
    pd.testing.assert_frame_equal(df_paper, p.data_cacher.calc_paper_traces())
    names = p.data_cacher.list_of_paper_trace_methods(return_simple_names=True)
    assert names == ['paper_traces', 'paper_traces_r20', 'paper_traces_red', 'paper_traces_green',
                     'paper_traces_no_interpolation', 'paper_traces_residual', 'paper_traces_global',
                     'paper_traces_global_1']
    # Two-channel modes still work
    for mode in ['ratio', 'dr_over_r_20', 'ratio_df_over_f_20', 'df_over_f_50']:
        df = p.calc_default_traces(channel_mode=mode, **RAW_TRACE_OPT)
        assert df.shape[1] == len(two_channel_project.neuron_names)
    # Single-channel dF/F is not a paper trace for two-channel projects (as before)
    with pytest.raises(ValueError):
        p.calc_paper_traces(channel_mode='df_over_f_50')


@pytest.mark.parametrize('channel_mode,quantile', [('df_over_f_50', 0.5), ('df_over_f_20', 0.2)])
def test_single_channel_df_over_f_recovers_activity(single_project, channel_mode, quantile):
    p = _load(single_project)
    _check_complete_fitted_trace(p, single_project, channel_mode, quantile)
    p = _load(single_project)
    # Keep the original synthetic activity recovery benchmark, which has 29 usable samples
    # and one missing frame. The independent fit above exercises all 30 acquired frames.
    p.green_traces.iloc[-1] = p.red_traces.iloc[-1] = np.nan
    df = p.calc_default_traces(channel_mode=channel_mode, **RAW_TRACE_OPT)
    df.index = range(df.shape[0])
    assert df.iloc[:-1].notna().all().all() and df.iloc[-1].isna().all()
    expected = _ground_truth_df_over_f(single_project, df, quantile)[df.columns]
    err = (df - expected).abs()
    # The per-trace exponential bleach fit absorbs a little of the activity, so this is not exact
    assert np.nanmax(err.values) < 0.15, err.max()
    assert np.nanmean(err.values) < 0.04, err.mean()
    for name in df.columns:
        assert df[name].corr(expected[name]) > 0.95

    # Without bleach correction, the bleaching (exp(-t / 40)) dominates and dF/F is far off
    df_no_bleach = p.calc_default_traces(channel_mode=channel_mode, bleach_correct=False, **RAW_TRACE_OPT)
    df_no_bleach.index = range(df_no_bleach.shape[0])
    err_no_bleach = (df_no_bleach - expected).abs()
    assert np.nanmean(err_no_bleach.values) > 3 * np.nanmean(err.values)


def test_two_channel_dr_over_r_recovers_activity(two_channel_project):
    p = _load(two_channel_project)
    _check_complete_fitted_trace(p, two_channel_project, 'dr_over_r_50', 0.5)
    p = _load(two_channel_project)
    p.green_traces.iloc[-1] = p.red_traces.iloc[-1] = np.nan
    df = p.calc_default_traces(channel_mode='dr_over_r_50', **RAW_TRACE_OPT)
    df.index = range(df.shape[0])
    expected = _ground_truth_df_over_f(two_channel_project, df, 0.5)[df.columns]
    err = (df - expected).abs()
    assert np.nanmax(err.values) < 0.15, err.max()
    assert np.nanmean(err.values) < 0.04, err.mean()


def test_single_channel_paper_traces_track_activity(single_project):
    """Paper traces are filtered and interpolated, so only check that they follow the ground truth"""
    df = pd.read_hdf(single_project.project_dir / '4-traces' / 'paper_traces.h5')
    assert df.notna().all().all()
    expected = single_project.activity / single_project.activity.median() - 1
    for name in df.columns:
        assert np.corrcoef(df[name].values, expected[name].values)[0, 1] > 0.9


def test_is_single_channel_without_config_file():
    """Projects loaded from nwb have no config file; the loader sets an override instead"""
    p = ProjectData(project_dir='.', project_config=ModularProjectConfig(None))
    assert p.is_single_channel is False
    assert p.default_channel_mode == 'dr_over_r_50'
    p._is_single_channel = True
    assert p.is_single_channel is True
    assert p.default_channel_mode == 'df_over_f_50'


def test_rerun_of_step_4_recalculates_cached_paper_traces(tmp_path):
    """
    A rerun of step 4 must not reuse paper traces cached by an earlier run. Reproduces the case of a project that was
    two-channel with identical channels (dR/R == 0 everywhere, plus the r20 ratio cache) and was then converted to
    single-channel and rerun: the cache must be rebuilt from the new traces, and the ratio-only file removed.
    """
    sp = _run_step_4(make_synthetic_project(tmp_path, single_channel=True))
    cache_dir = sp.project_dir / '.cache'
    fresh = pd.read_hdf(cache_dir / 'paper_traces.h5')
    for fname in ['paper_traces.h5', 'paper_traces_no_interpolation.h5', 'paper_traces_r20.h5']:
        (fresh * 0).to_hdf(cache_dir / fname, key='df_with_missing')

    _run_step_4(sp)

    for folder in [cache_dir, sp.project_dir / '4-traces']:
        df = pd.read_hdf(folder / 'paper_traces.h5')
        assert np.nanstd(df.values) > 0, f"stale all-zero paper traces kept in {folder}"
        assert list(df.columns) == list(fresh.columns)
        for name in df.columns:
            assert np.corrcoef(df[name].values, fresh[name].values)[0, 1] > 0.99
    assert np.nanstd(pd.read_hdf(cache_dir / 'paper_traces_no_interpolation.h5').values) > 0
    assert not (cache_dir / 'paper_traces_r20.h5').exists()


@pytest.mark.parametrize('interactive', [False, True])
@pytest.mark.parametrize('single_channel, expected', [(True, 'df_over_f_50'), (False, 'ratio')])
def test_grid_default_reads_project_channel_count(tmp_path, monkeypatch, interactive, single_channel, expected):
    from types import SimpleNamespace
    from wbfm.utils.visualization.plot_traces import make_grid_plot_from_project
    from wbfm.gui.utils.utils_gui_matplot import ClickableGridPlot

    class TracesRequested(Exception):
        pass

    def record_mode(channel_mode, **kwargs):
        assert channel_mode == expected
        if interactive:
            assert kwargs.get('high_pass_bleach_correct') is True
        raise TracesRequested()

    project = SimpleNamespace(calc_default_traces=record_mode, project_dir=tmp_path, neuron_names=['neuron_001'],
                              is_single_channel=single_channel)
    with pytest.raises(TracesRequested):
        if interactive:
            ClickableGridPlot(project)
        else:
            make_grid_plot_from_project(project)
