"""Going through the neurons with a suggested ID in the trace explorer, and the sizes of the panels and windows"""
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from napari.components import ViewerModel
from PyQt5.QtCore import QPoint, QPointF, QRect, QSize, Qt
from PyQt5.QtGui import QWheelEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import (QApplication, QComboBox, QDockWidget, QLabel, QLineEdit, QMainWindow, QVBoxLayout,
                             QWidget)

from wbfm.gui.utils import napari_trace_explorer
from wbfm.gui.utils.napari_trace_explorer import NapariTraceExplorer, set_initial_sizes
from wbfm.gui.utils.utils_gui import NeuronNameEditor, ScrollablePanel
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.projects.project_config_classes import ModularProjectConfig

NUM_FRAMES = 20
NEURONS = [f'neuron_{i + 1:03d}' for i in range(6)]
# neuron_002 is not suggested, neuron_005 has a manual ID
SUGGESTED = {'neuron_001': ('AVAL', .7), 'neuron_003': ('RIS', .95), 'neuron_004': ('AVAR', .8),
             'neuron_005': ('RID', .99), 'neuron_006': ('AVBL', .6)}


@pytest.fixture
def messages(monkeypatch):
    messages = Mock()
    monkeypatch.setattr(napari_trace_explorer, 'show_info', messages.info)
    monkeypatch.setattr(napari_trace_explorer, 'show_warning', messages.warning)
    return messages


@pytest.fixture
def open_explorer(tmp_path, monkeypatch, messages):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    opened = []

    def _open(suggested=SUGGESTED, tracked=None):
        """tracked: neuron -> time points"""
        traces = {}
        for i, name in enumerate(NEURONS):
            traces[name] = pd.DataFrame({'z': 2., 'x': 10. * (i + 1), 'y': 5., 'label': i + 1, 'intensity_image': 1. + i,
                                         'likelihood': 1.}, index=range(NUM_FRAMES))
            not_tracked = sorted(set(range(NUM_FRAMES)) - set((tracked or {}).get(name, range(NUM_FRAMES))))
            traces[name].loc[not_tracked] = np.nan
        traces = pd.concat(traces, axis=1)
        project = ProjectData(str(tmp_path), ModularProjectConfig(None), red_traces=traces, green_traces=traces)
        project.num_frames, project.final_tracks = NUM_FRAMES, traces
        project.physical_unit_conversion = None
        project.segmentation = np.zeros((NUM_FRAMES, 3, 80, 10), dtype=int)
        project.df_suggested_ids = None if suggested is None else pd.DataFrame(
            [(n, name, 0, confidence, '') for n, (name, confidence) in suggested.items()],
            columns=['Neuron ID', 'ID1', 'Certainty', 'Confidence', 'Most likely'])
        editor = NeuronNameEditor(df_suggestions=project.df_suggested_ids)
        editor.import_dataframe(pd.DataFrame({'Neuron ID': NEURONS, 'ID1': ['', '', '', 'neuron_004', 'RID', ''],
                                              'Notes': ''}), str(tmp_path / 'ids.xlsx'))
        project.build_neuron_editor_gui = lambda neuropal_subproject=False: editor

        model = ViewerModel(ndisplay=3)
        which_layers = ['Colored segmentation', 'Neuron IDs', 'Manual IDs', 'Suggested IDs']
        project.add_layers_to_viewer(model, which_layers=which_layers[:3 if suggested is None else 4])
        viewer = Mock(wraps=model, window=Mock())
        viewer.layers, viewer.dims, viewer.camera = model.layers, model.dims, model.camera
        ui = NapariTraceExplorer(project, app)
        opened.extend([ui, editor])
        ui.setup_ui(viewer)
        return ui

    yield _open
    for widget in opened:
        widget.close()
    del app


def press(ui, key):
    """Uses the table of all shortcuts, like the real keys"""
    (_, _, method, kwargs), = [row for rows in ui.keyboard_shortcuts.values() for row in rows if row[0] == key]
    getattr(ui, method)(**kwargs)
    QTest.qWait(1)  # The title is updated after the table
    return ui.changeNeuronDropdown.currentText()


def name_in_title(ui, name):
    """The complete name, e.g. not only AVAL if it is AVAL (suggested ...)"""
    title = ui.static_ax.get_title()
    return title.endswith(f'for {name}') or title.startswith(f'{name}: ')


def manual_id(ui, neuron):
    return ui.manualNeuronNameEditor.original2custom()[neuron]


def test_go_through_the_suggested_ids(open_explorer):
    ui = open_explorer()
    assert not ui.final_track_layer.visible
    # The most confident one first. Not the neurons without a suggestion or with a manual ID
    assert press(ui, 'n') == 'neuron_003'
    assert ui.final_track_layer.visible
    assert name_in_title(ui, 'neuron_003 (suggested ID: RIS, 95% confident)')
    assert [press(ui, 'n') for _ in range(4)] == ['neuron_004', 'neuron_001', 'neuron_006', 'neuron_003']
    assert [press(ui, 'Shift-n') for _ in range(3)] == ['neuron_006', 'neuron_001', 'neuron_004']

    # Accepted: the neuron stays selected, and is left out later
    assert press(ui, 'y') == 'neuron_004'
    assert manual_id(ui, 'neuron_004') == 'AVAR'
    assert name_in_title(ui, 'AVAR')
    assert press(ui, 'n') == 'neuron_001'
    assert press(ui, 'Shift-n') == 'neuron_003'

    # Continues from the last suggestion, also if the user looks at another neuron
    ui.select_neuron('neuron_002')
    assert name_in_title(ui, 'neuron_002')
    ui.final_track_layer.visible = False
    assert press(ui, 'n') == 'neuron_001'
    assert not ui.final_track_layer.visible  # The user has hidden it


def test_title_shows_the_suggestion_directly_after_opening(open_explorer):
    """Y accepts it, so the user must see it"""
    ui = open_explorer()
    assert name_in_title(ui, 'neuron_001 (suggested ID: AVAL, 70% confident)')
    press(ui, 'y')
    assert name_in_title(ui, 'AVAL')
    ui.manualNeuronNameEditor.swapLRButton.click()
    QTest.qWait(1)
    assert name_in_title(ui, 'AVAR')


def test_marker_of_the_selected_neuron(open_explorer):
    ui = open_explorer()
    press(ui, 'n')
    layer = ui.final_track_layer
    np.testing.assert_array_equal(layer._view_data, [[2, 30, 5]])  # Only this time point
    assert layer.edge_color[0][-1] == 1 and layer.edge_width[0] > 0 and layer.size[0] > 10
    assert layer.face_color[0][-1] == 0  # The neuron can be seen


def test_centers_the_only_neuron_again(open_explorer):
    ui = open_explorer(suggested={'neuron_003': ('RIS', .9)})
    press(ui, 'n')
    center = ui.viewer.camera.center
    ui.viewer.camera.center = (0, 1, 2)
    assert press(ui, 'n') == 'neuron_003'
    assert ui.viewer.camera.center == center


def test_first_key_is_the_previous_one(open_explorer):
    assert press(open_explorer(), 'Shift-n') == 'neuron_006'


def test_slider_and_manual_ids_leave_out_neurons(open_explorer, messages):
    ui = open_explorer()
    ui.suggestedIdSlider.setValue(75)
    assert [press(ui, 'n') for _ in range(3)] == ['neuron_003', 'neuron_004', 'neuron_003']
    editor = ui.manualNeuronNameEditor
    editor.model.item(2, editor.manual_id_column_idx).setText('RIS_')
    assert [press(ui, 'n') for _ in range(2)] == ['neuron_004', 'neuron_004']
    editor.model.item(3, editor.manual_id_column_idx).setText('AVEL')
    messages.info.assert_not_called()
    assert press(ui, 'n') == 'neuron_004'  # Stays there
    assert 'move the slider' in messages.info.call_args[0][0]

    ui.suggestedIdSlider.setValue(0)
    assert press(ui, 'n') == 'neuron_001'
    press(ui, 'y')
    assert press(ui, 'n') == 'neuron_006'
    press(ui, 'y')
    press(ui, 'n')
    assert 'no more neurons' in messages.info.call_args[0][0] and 'slider' not in messages.info.call_args[0][0]


def test_accepting_does_not_replace_a_manual_id(open_explorer, messages):
    ui = open_explorer()
    ui.select_neuron('neuron_002')
    press(ui, 'y')
    assert 'no suggested ID' in messages.warning.call_args[0][0] and manual_id(ui, 'neuron_002') == ''
    editor = ui.manualNeuronNameEditor
    editor.model.item(4, editor.manual_id_column_idx).setText('AVBR')
    ui.select_neuron('neuron_005')
    press(ui, 'y')
    assert 'already has the ID AVBR' in messages.warning.call_args[0][0] and manual_id(ui, 'neuron_005') == 'AVBR'


def test_goes_to_the_closest_time_with_the_neuron(open_explorer):
    ui = open_explorer(tracked={'neuron_003': [2, 3, 12, 13], 'neuron_004': range(5, 10), 'neuron_006': []})
    ui.viewer.dims.set_current_step(0, 9)
    assert press(ui, 'n') == 'neuron_003' and ui.t == 12
    assert press(ui, 'n') == 'neuron_004' and ui.t == 9
    assert press(ui, 'n') == 'neuron_001' and ui.t == 9
    assert press(ui, 'n') == 'neuron_006' and ui.t == 9  # Never tracked


def test_project_without_suggestions(open_explorer, messages):
    ui = open_explorer(suggested=None)
    for key in ('n', 'Shift-n', 'y'):
        messages.reset_mock()
        assert press(ui, key) == 'neuron_001'
        messages.warning.assert_called_once()
    assert name_in_title(ui, 'neuron_001')
    assert 'suggested ID' not in ui._shortcuts_as_html()


def test_help_shows_the_keys(open_explorer):
    html = open_explorer()._shortcuts_as_html()
    assert '<h3>Suggested IDs</h3>' in html and '<b>Shift + N</b>' in html


def test_segmentation_can_be_clicked_directly_after_opening(open_explorer):
    ui = open_explorer()
    assert ui.viewer.layers.selection.active is ui.colored_seg_layer
    assert ui.colored_seg_layer.visible
    ui.toggle_colored_segmentation_layer()
    assert not ui.colored_seg_layer.visible


def test_keys_stay_in_napari_after_using_the_panel(open_explorer):
    ui = open_explorer()
    window = QWidget()
    layout, napari = QVBoxLayout(window), QLineEdit()
    layout.addWidget(napari)
    layout.addWidget(ui)
    window.show()
    window.activateWindow()
    napari.setFocus()
    QApplication.processEvents()
    assert QApplication.focusWidget() is napari
    for widget in (ui.changeTraceOutlierCheckBox, ui.suggestedIdSlider, ui.groupBox1NeuronSelection, ui.panel.viewport()):
        QTest.mouseClick(widget, Qt.LeftButton)
        assert QApplication.focusWidget() is napari
    ui.changeNeuronDropdown.showPopup()
    QTest.keyClick(ui.changeNeuronDropdown.view(), Qt.Key_Down)
    QTest.keyClick(ui.changeNeuronDropdown.view(), Qt.Key_Return)
    assert ui.changeNeuronDropdown.currentText() == 'neuron_002'
    assert QApplication.focusWidget() is napari
    ui.setParent(None)
    window.close()


def scroll(widget):
    position = QPointF(widget.rect().center())
    event = QWheelEvent(position, QPointF(widget.mapToGlobal(position.toPoint())), QPoint(), QPoint(0, -120), Qt.NoButton,
                        Qt.NoModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(widget, event)


def test_panel_scrolls_if_the_window_is_too_small(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    content, dropdown = QWidget(), QComboBox()
    layout = QVBoxLayout(content)
    dropdown.addItems(['a', 'b', 'c'])
    layout.addWidget(dropdown)
    for i in range(30):
        layout.addWidget(QLabel(f'Label {i}'))
    panel = ScrollablePanel(content)
    panel.set_up_wheel_and_keys()
    panel.resize(panel.sizeHint())
    panel.show()
    app.processEvents()
    # Everything fits: the mouse wheel still changes the dropdown
    assert panel.verticalScrollBar().maximum() == panel.horizontalScrollBar().maximum() == 0
    scroll(dropdown)
    assert dropdown.currentText() == 'b'

    panel.resize(panel.width(), 200)
    app.processEvents()
    assert panel.verticalScrollBar().maximum() > 0 and panel.horizontalScrollBar().maximum() == 0
    scroll(dropdown)
    assert dropdown.currentText() == 'b' and panel.verticalScrollBar().value() > 0
    for _ in range(50):  # Further than the end
        scroll(dropdown)
        scroll(panel.viewport())
    assert dropdown.currentText() == 'b' and panel.verticalScrollBar().value() == panel.verticalScrollBar().maximum()
    panel.close()


def test_long_entries_do_not_make_the_panel_wider(open_explorer):
    ui = open_explorer()
    width = ui.sizeHint().width()
    ui.changeReferenceTrace.addItem('A very long name of a trace, e.g. of a custom time series ' * 3)
    ui.resize(ui.sizeHint())
    ui.show()
    QTest.qWait(1)
    assert ui.sizeHint().width() == width
    # But the opened list shows them completely
    QTest.mousePress(ui.changeReferenceTrace, Qt.LeftButton)
    opened_list = ui.changeReferenceTrace.view()
    assert opened_list.isVisible() and opened_list.width() > width
    ui.changeReferenceTrace.hidePopup()


def test_all_buttons_can_be_reached_in_a_small_window(open_explorer):
    ui = open_explorer()
    ui.resize(ui.sizeHint().width(), 300)
    ui.show()
    QApplication.processEvents()
    bar = ui.panel.verticalScrollBar()
    assert bar.maximum() > 0
    bar.setValue(bar.maximum())
    bar.setValue(0)
    scroll(ui.changeNeuronDropdown)
    assert bar.value() > 0 and ui.changeNeuronDropdown.currentText() == 'neuron_001'
    bar.setValue(bar.maximum())
    slider = ui.suggestedIdSlider
    assert ui.panel.viewport().rect().contains(slider.mapTo(ui.panel.viewport(), slider.rect().center()))


@pytest.fixture
def set_screen(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])

    def _set(width, height, x=0):
        screen = Mock(availableGeometry=lambda: QRect(x, 0, width, height))
        monkeypatch.setattr(QApplication, 'primaryScreen', lambda: screen)
        monkeypatch.setattr(QMainWindow, 'screen', lambda self: screen)

    yield _set
    del app


@pytest.fixture
def open_window(set_screen):
    """A window with the same panels as napari, which has no window in unit tests"""
    windows = []

    def _open(width, height):
        window = QMainWindow()
        windows.append(window)
        window.setCentralWidget(QWidget())
        window.statusBar(), window.menuBar().addMenu('File')

        def add_dock(area, minimum, preferred):
            content = QWidget()
            content.sizeHint = lambda: QSize(*preferred)
            content.setMinimumSize(*minimum)
            dock = QDockWidget()
            dock.setWidget(content)
            window.addDockWidget(area, dock)
            return dock

        qt_viewer = Mock(dockLayerControls=add_dock(Qt.LeftDockWidgetArea, (370, 370), (370, 380)),
                         dockLayerList=add_dock(Qt.LeftDockWidgetArea, (260, 150), (270, 270)))
        plot_dock = add_dock(Qt.BottomDockWidgetArea, (80, 30), (1000, 330))
        panel_dock = add_dock(Qt.RightDockWidgetArea, (60, 60), (550, 1200))
        window.resize(width, height)
        window.show()
        return Mock(window=Mock(_qt_window=window, _qt_viewer=qt_viewer)), plot_dock, panel_dock

    yield _open
    for window in windows:
        window.close()


@pytest.mark.parametrize('screen, window, expected_window', [
    ((3840, 1600), (1086, 681), (1500, 1000)),
    ((3840, 1600), (1885, 1536), (1885, 1536)),  # Not changed if the panels fit
    ((3840, 1600), (1250, 850), (1250, 850)),
    ((1920, 1080), (1086, 681), (1500, 1000)),
    ((1366, 740), (1086, 681), None),  # As large as the screen
    ((1366, 740), (1885, 1536), None),
])
def test_initial_size_of_the_panels(set_screen, open_window, screen, window, expected_window):
    set_screen(*screen)
    viewer, plot_dock, panel_dock = open_window(*window)
    qt_window = viewer.window._qt_window
    set_initial_sizes(viewer, plot_dock, panel_dock)
    for milliseconds in (1, 300):  # Directly, and after the timer
        QTest.qWait(milliseconds)
        size = qt_window.size() if expected_window is not None else qt_window.frameGeometry().size()
        assert (size.width(), size.height()) == (expected_window or screen)
        assert QRect(0, 0, *screen).contains(qt_window.frameGeometry())
        assert panel_dock.width() >= 550
        assert .29 * qt_window.height() < plot_dock.height() < .46 * qt_window.height()
        assert plot_dock.height() > 300
        assert qt_window.centralWidget().width() > 300 and qt_window.centralWidget().height() > 200

    # The user can still change them
    qt_window.resizeDocks([plot_dock], [200], Qt.Vertical)
    QTest.qWait(300)
    assert plot_dock.height() == 200


def test_window_stays_on_the_second_monitor(set_screen, open_window):
    set_screen(1920, 1080, x=1366)
    viewer, plot_dock, panel_dock = open_window(1600, 950)
    viewer.window._qt_window.move(1500, 20)
    set_initial_sizes(viewer, plot_dock, panel_dock)
    QTest.qWait(300)
    qt_window = viewer.window._qt_window
    assert (qt_window.x(), qt_window.y(), qt_window.width(), qt_window.height()) == (1500, 20, 1600, 950)


def test_maximized_window_is_not_changed(set_screen, open_window):
    set_screen(3840, 1600)
    viewer, plot_dock, panel_dock = open_window(1086, 681)
    qt_window = viewer.window._qt_window
    qt_window.showMaximized()
    QTest.qWait(1)
    width = qt_window.width()
    assert width < 1200  # The screen of the test is small, so the window would be made larger
    set_initial_sizes(viewer, plot_dock, panel_dock)
    QTest.qWait(300)
    assert qt_window.isMaximized() and qt_window.width() == width


def test_explorer_sets_the_initial_sizes(open_explorer, monkeypatch):
    ui = open_explorer()
    set_sizes, about_to_quit = Mock(), Mock()
    monkeypatch.setattr(napari_trace_explorer, 'set_initial_sizes', set_sizes)
    monkeypatch.setattr(napari_trace_explorer, 'change_viewer_time_point', Mock())
    monkeypatch.setattr(napari_trace_explorer, 'check_traces_and_segmentation_sanity', lambda project: [])
    monkeypatch.setattr(napari_trace_explorer, 'QApplication', Mock(instance=lambda: about_to_quit))
    monkeypatch.setattr(ProjectData, 'add_layers_to_viewer', Mock())
    monkeypatch.setattr(ProjectData, 'neuropal_manager', Mock(has_complete_neuropal=False), raising=False)
    docks = {}
    ui.viewer.window.add_dock_widget = lambda widget, area='right': docks.setdefault(area, Mock())
    new_ui, viewer = napari_trace_explorer.napari_trace_explorer(ui.dat, ui.main_window, viewer=ui.viewer)
    set_sizes.assert_called_once_with(viewer, plot_dock=docks['bottom'], panel_dock=docks['right'])
    # The window size is saved when closing
    about_to_quit.aboutToQuit.connect.assert_called_once_with(viewer.window._qt_window._save_current_window_settings)
    new_ui.close()


def test_initial_size_if_the_window_gets_larger_while_opening(set_screen, open_window):
    set_screen(1920, 1080)
    viewer, plot_dock, panel_dock = open_window(1086, 681)
    qt_window = viewer.window._qt_window
    set_screen(1366, 740)
    set_initial_sizes(viewer, plot_dock, panel_dock)
    QTest.qWait(1)
    assert plot_dock.width() < qt_window.width()  # Next to the lists of layers, because there is no space below them
    set_screen(1920, 1080)
    qt_window.resize(1900, 1060)
    QTest.qWait(300)
    assert plot_dock.width() == qt_window.width()
    assert plot_dock.height() > 300


@pytest.mark.parametrize('screen_width, all_visible', [(3840, True), (1920, True), (900, False)])
def test_suggested_ids_are_visible_without_scrolling(set_screen, tmp_path, screen_width, all_visible):
    set_screen(screen_width, 740)
    suggestions = pd.DataFrame({'Neuron ID': NEURONS, 'ID1': 'RMDVL', 'Confidence': .91,
                                'Most likely': 'RMDVL 0.91, SMDVL 0.05, RMDDL 0.04'})
    editor = NeuronNameEditor(df_suggestions=suggestions)
    columns = ['Neuron ID', 'Finished?', 'ID1', 'ID2', 'Certainty', 'does_activity_match_ID', 'paired_neuron', 'Notes']
    editor.import_dataframe(pd.DataFrame({'Neuron ID': NEURONS}, columns=columns).fillna(''), str(tmp_path / 'ids.xlsx'))
    editor.show()
    QTest.qWait(1)
    header = editor.tableView.horizontalHeader()
    titles = [editor.model.horizontalHeaderItem(i).text() for i in range(editor.model.columnCount())]
    end = {title: header.sectionViewportPosition(i) + header.sectionSize(i) for i, title in enumerate(titles)}
    assert max(end['ID1'], end['Suggested ID'], end['Confidence']) < end['Most likely IDs']
    assert (end['Most likely IDs'] <= editor.tableView.viewport().width()) == all_visible
    assert editor.width() <= screen_width * .9 and editor.height() <= 740
    # The text is not cut off
    assert header.sectionSize(titles.index('Most likely IDs')) >= editor.tableView.sizeHintForColumn(
        titles.index('Most likely IDs'))
    editor.close()
