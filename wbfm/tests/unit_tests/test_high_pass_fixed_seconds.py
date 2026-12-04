"""
The high pass of the traces (high_pass_bleach_correct) with high_pass_sigma_seconds must not depend on the recording
length: a segment of a recording gets the same filtered traces as the full recording, away from the segment's ends.
The old default (sigma = number of volumes / 5) does depend on it.
"""
import numpy as np
import pandas as pd
import pytest

from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
from wbfm.utils.external.bleach_correction import bleach_correct_gaussian_moving_average
from wbfm.utils.projects.finished_project_data import ProjectData, split_project_data_in_time
from wbfm.utils.projects.project_config_classes import ModularProjectConfig

# raw intensities without the bleach fit: the exponential fit and F50 are computed per segment (they also depend on the
# recording length), so they would hide the high pass
OPT = dict(channel_mode='red', bleach_correct=False, filter_mode='no_filtering', remove_outliers=False, min_nonnan=None,
           rename_neurons_using_manual_ids=False, high_pass_bleach_correct=True)


@pytest.fixture(scope='module')
def project(tmp_path_factory):
    from wbfm.pipeline.traces import full_step_4_make_traces_from_config
    sp = make_synthetic_project(tmp_path_factory.mktemp('hp'), single_channel=True, num_frames=60)
    full_step_4_make_traces_from_config(ModularProjectConfig(str(sp.project_config_fname)),
                                        allow_only_global_tracker=True)
    return ProjectData.load_final_project_data(str(sp.project_config_fname), verbose=0)


def _first_part_vs_full(p, n_first, **opt):
    full = p.calc_default_traces(**OPT, **opt)
    first = split_project_data_in_time(p, [(0, n_first)], verbose=0)[0].calc_default_traces(**OPT, **opt)
    return full.reset_index(drop=True), first.reset_index(drop=True)


def test_window_argument_is_used():
    y = pd.Series(np.sin(np.arange(200) / 5.0))
    assert not np.allclose(bleach_correct_gaussian_moving_average(y, std=20, window=11),
                           bleach_correct_gaussian_moving_average(y, std=20, window=161))


def test_fixed_seconds_high_pass_does_not_depend_on_length(project):
    vps = project.physical_unit_conversion.volumes_per_second
    sigma_volumes = 2
    full, first = _first_part_vs_full(project, 40, high_pass_sigma_seconds=sigma_volumes / vps)
    inner = slice(4 * sigma_volumes, 40 - 4 * sigma_volumes)   # away from the cut, the kernels see the same data
    # the added-back mean (y_filt.mean()) is per segment; compare after removing each trace's mean over the window
    a = full.iloc[inner] - full.iloc[inner].mean()
    b = first.iloc[inner] - first.iloc[inner].mean()
    np.testing.assert_allclose(a.values, b[a.columns].values, rtol=1e-6, atol=1e-6 * np.abs(a.values).max())


def test_old_default_depends_on_length(project):
    full, first = _first_part_vs_full(project, 40)
    inner = slice(8, 32)
    a = full.iloc[inner] - full.iloc[inner].mean()
    b = first.iloc[inner] - first.iloc[inner].mean()
    assert not np.allclose(a.values, b[a.columns].values, rtol=1e-3, atol=1e-3 * np.abs(a.values).max())


def test_fixed_seconds_needs_volumes_per_second():
    from wbfm.utils.projects.plotting_classes import TracePlotter
    tp = TracePlotter(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), channel_mode='red', calculation_mode='integration',
                      high_pass_bleach_correct=True, high_pass_sigma_seconds=10.0)
    assert tp.volumes_per_second is None
