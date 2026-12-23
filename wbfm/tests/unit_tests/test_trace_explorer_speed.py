"""The trace explorer must not repeat slow work: loading volumes, shading behaviors, drawing the plot, fitting bleaching."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from napari.components import ViewerModel
from PyQt5.QtWidgets import QApplication

from wbfm.gui.utils.napari_trace_explorer import NapariTraceExplorer
from wbfm.gui.utils.utils_gui import zoom_using_viewer
from wbfm.gui.utils.utils_gui_matplot import PlotQWidget
from wbfm.utils.projects.plotting_classes import TracePlotter


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    yield QApplication.instance() or QApplication([])


class CountingVideo:
    """Remembers which volumes napari asked for"""
    def __init__(self):
        self.data, self.loaded = np.zeros((5, 8, 6, 6), dtype=np.uint8), []
        self.shape, self.dtype, self.ndim = self.data.shape, self.data.dtype, self.data.ndim

    def __getitem__(self, index):
        self.loaded.append(index[:2])
        return self.data[index]


def test_new_plane_only_loads_data_in_2d():
    viewer, video = ViewerModel(ndisplay=3), CountingVideo()
    viewer.add_image(video, contrast_limits=[0, 1])
    viewer.dims.set_current_step(0, 0)
    video.loaded.clear()
    steps = []
    viewer.dims.events.current_step.connect(lambda event: steps.append(viewer.dims.current_step[:2]))
    zoom_using_viewer(np.array([0., 3, 2, 2]), viewer, zoom=None)
    assert viewer.dims.current_step[:2] == (0, 3)
    assert tuple(viewer.camera.center) == (3, 2, 2)
    assert not video.loaded
    assert steps == [(0, 3)]  # But everything else is updated, e.g. the z slider
    zoom_using_viewer(np.array([1., 3, 2, 2]), viewer, zoom=None)
    assert video.loaded[-1][0] == 1  # New time point
    zoom_using_viewer(np.array([0., 3, 2, 2]), viewer, zoom=None)
    viewer.dims.ndisplay = 2
    assert video.loaded[-1] == (0, 3)
    zoom_using_viewer(np.array([0., 5, 2, 2]), viewer, zoom=None)
    assert video.loaded[-1] == (0, 5)


def test_moving_an_animated_line_does_not_draw_the_plot(app, tmp_path, capsys):
    widget = PlotQWidget()
    ax = widget.canvas.fig.subplots()
    ax.plot([0, 1, 2], [0, 1, 0])
    line = ax.axvline(0.5, animated=True)
    draws = []
    widget.canvas.mpl_connect('draw_event', draws.append)
    widget.show()
    for _ in range(3):
        widget.draw()
    app.processEvents()
    n = len(draws)
    assert n == 1
    line.set_xdata([1.5, 1.5])
    widget.draw_animated_artists()
    app.processEvents()
    assert len(draws) == n
    moved = np.asarray(widget.canvas.buffer_rgba()).copy()
    widget.canvas.draw()
    np.testing.assert_array_equal(moved, np.asarray(widget.canvas.buffer_rgba()))
    for file_type in ('png', 'pdf'):
        widget.canvas.print_figure(tmp_path / f'plot.{file_type}')  # With the toolbar
        assert (tmp_path / f'plot.{file_type}').stat().st_size > 0
    assert 'Traceback' not in capsys.readouterr().err  # Matplotlib only prints errors after drawing
    np.testing.assert_array_equal(moved, np.asarray(widget.canvas.buffer_rgba()))
    widget.close()


def test_shading_does_not_accumulate(app):
    ax = PlotQWidget().canvas.fig.subplots()
    project = SimpleNamespace(worm_posture_class=SimpleNamespace(has_beh_annotation=True),
                              shade_axis_using_behavior=lambda ax, additional_shaded_states: ax.axvspan(1, 2))
    ui = SimpleNamespace(static_ax=ax, dat=project, changeSubplotShading=SimpleNamespace(currentText=lambda: 'none'))
    for _ in range(3):
        NapariTraceExplorer.color_using_behavior(ui)
    assert len(ax.patches) == 1
    ax.clear()
    NapariTraceExplorer.color_using_behavior(ui)
    assert len(ax.patches) == 1


@pytest.mark.parametrize('channel', ['green', 'ratio', 'dr_over_r_20', 'linear_model'])
def test_traces_do_not_depend_on_other_neurons_or_change_the_tables(channel):
    rng, t = np.random.default_rng(0), np.arange(200)
    def table():
        return pd.DataFrame({(f'neuron_{i:03d}', c): 1000 * np.exp(-t / 300) + 50 * rng.random(200)
                             for i in range(3) for c in ('intensity_image', 'area', 'x', 'y')})
    red, green = table(), table()
    red0, green0 = red.copy(), green.copy()
    def calc(red, green, filter_mode='no_filtering'):
        return TracePlotter(red, green, None, channel_mode=channel, calculation_mode='integration',
                            filter_mode=filter_mode).calculate_traces('neuron_001')
    y = calc(red, green)
    y_original = y.copy()
    y[:] = 0  # Results are not shared with later calculations
    y = calc(red, green)
    pd.testing.assert_series_equal(y, y_original)
    pd.testing.assert_series_equal(y, calc(red[['neuron_001']], green[['neuron_001']]))
    pd.testing.assert_series_equal(y.rolling(3, min_periods=1, center=True).mean(), calc(red, green, 'rolling_mean'))
    pd.testing.assert_frame_equal(red, red0)
    pd.testing.assert_frame_equal(green, green0)
    green[('neuron_001', 'intensity_image')] *= 1 + t / 200  # New data, new result
    assert not np.allclose(y, calc(red, green))
