"""Exercise the segmentation callbacks with real napari labels and offscreen Qt editors."""
import logging
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from napari.components import ViewerModel
from napari.layers import Labels
from napari.utils.interactions import mouse_press_callbacks
from napari.utils.key_bindings import KeymapHandler, normalize_key_combo
from PyQt5.QtWidgets import QApplication, QTextBrowser
from vispy.util.keys import CONTROL, SHIFT

from wbfm.gui.utils.napari_trace_explorer import NapariTraceExplorer
from wbfm.gui.utils.utils_gui import NeuronNameEditor
from wbfm.utils.projects.finished_project_data import ProjectData


@pytest.fixture
def explorer(tmp_path, monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    project = SimpleNamespace(project_config=SimpleNamespace(has_valid_self_path=False),
                              project_dir=tmp_path, logger=logging.getLogger(__name__))
    ui = NapariTraceExplorer(project, app)
    ui.viewer = SimpleNamespace(layers={})
    ui.manualNeuronNameEditor = NeuronNameEditor()
    ui.manualNeuropalNeuronNameEditor = NeuronNameEditor()
    for neuropal, name, editor in [(False, 'Colored segmentation', ui.manualNeuronNameEditor),
                                   (True, 'Neuropal segmentation', ui.manualNeuropalNeuronNameEditor)]:
        ui.viewer.layers[name] = Labels(np.array([[0, 2], [1, 3]]), name=name)
        ui.add_neuron_selection_callback(neuropal=neuropal)
        editor.import_dataframe(pd.DataFrame({'Neuron ID': ['neuron_002', 'neuron_001'],
                                              'ID1': ['AVAL', 'AVAR'], 'Notes': ['tail;Good', '']}),
                                str(tmp_path / f'{name}.xlsx'))
    yield ui
    ui.manualNeuronNameEditor.close()
    ui.manualNeuropalNeuronNameEditor.close()
    ui.close()


def middle_click(layer, *modifiers, position=(0, 1), button=3):
    event = SimpleNamespace(button=button, modifiers=modifiers, position=position, view_direction=None,
                            dims_displayed=(0, 1))
    mouse_press_callbacks(layer, event)


@pytest.mark.parametrize('neuropal', [False, True])
def test_ctrl_middle_click_marks_only_clicked_neuron(explorer, neuropal):
    editor, other = explorer.manualNeuronNameEditor, explorer.manualNeuropalNeuronNameEditor
    if neuropal:
        editor, other = other, editor
    layer = explorer.neuropal_seg_layer if neuropal else explorer.colored_seg_layer
    middle_click(layer, CONTROL)
    middle_click(layer, CONTROL)

    assert editor.model.item(0, editor.notes_column_idx).text() == 'tail;Invalid'
    assert editor.df['Notes'].tolist() == ['tail;Invalid', '']
    assert editor.df['ID1'].tolist() == ['AVAL', 'AVAR']
    assert other.df['Notes'].tolist() == ['tail;Good', '']
    assert editor.save_df_to_disk()
    saved = pd.read_excel(editor.filename, na_filter=False)
    assert ProjectData.invalid_neuron_names(SimpleNamespace(df_manual_tracking=saved)) == ['neuron_002']


def test_middle_click_and_ignored_targets(explorer):
    editor = explorer.manualNeuronNameEditor
    editor.jump_focus_to_neuron = Mock()
    layer = explorer.colored_seg_layer
    middle_click(layer)
    middle_click(layer, SHIFT, CONTROL)
    middle_click(layer, CONTROL, position=(0, 0))  # Background
    middle_click(layer, CONTROL, position=(1, 1))  # Missing from the annotation table
    editor.jump_focus_to_neuron.assert_called_once_with('neuron_002')
    assert editor.df['Notes'].tolist() == ['tail;Good', '']


@pytest.mark.parametrize('before, expected', [
    ('', 'Invalid'),
    ('Custom;Good signal', 'Good signal;Invalid'),
    ('INVALID tracking', 'INVALID tracking'),
])
def test_invalid_tag_preserves_notes(explorer, before, expected):
    editor = explorer.manualNeuronNameEditor
    editor.model.item(1, editor.notes_column_idx).setText(before)
    middle_click(explorer.colored_seg_layer, CONTROL, position=(1, 0))
    assert editor.df.at[1, 'Notes'] == expected


def test_ctrl_click_accepts_the_suggested_id(explorer):
    editor = explorer.manualNeuronNameEditor
    editor.suggestions = {'neuron_002': ['AVEL', '0.9', 'AVEL 0.90'], 'neuron_001': ['AVER', '0.9', 'AVER 0.90']}
    editor.model.item(0, 1).setText('')
    explorer.select_neuron = Mock()
    layer = explorer.colored_seg_layer
    middle_click(layer, CONTROL, button=1)
    middle_click(layer, CONTROL, button=1, position=(1, 0))  # Has another manual ID
    middle_click(layer, CONTROL, button=1, position=(0, 0))  # Background
    assert editor.df['ID1'].tolist() == ['AVEL', 'AVAR']
    explorer.select_neuron.assert_not_called()
    # Without Ctrl, or in the other layer, a click does not change the IDs
    editor.model.item(0, 1).setText('')
    middle_click(layer, button=1)
    middle_click(explorer.neuropal_seg_layer, CONTROL, button=1)
    explorer.select_neuron.assert_called_once_with('neuron_002')
    assert editor.df['ID1'].tolist() == ['', 'AVAR']
    assert explorer.manualNeuropalNeuronNameEditor.df['ID1'].tolist() == ['AVAL', 'AVAR']


EXPECTED = {
    'd': ('zoom_next', {}), 'a': ('zoom_previous', {}), 'Shift-d': ('zoom_next', dict(dt=5)),
    'Shift-a': ('zoom_previous', dict(dt=5)), 'Shift-z': ('zoom_last_time_point', {}), 'f': ('zoom_to_next_nan', {}),
    **{f'Ctrl-{i}': ('save_time_as_shortcut', dict(i=i)) for i in range(1, 5)},
    **{f'{i}': ('jump_time_using_shortcut', dict(i=i)) for i in range(1, 5)},
    'Shift-s': ('toggle_colored_segmentation_layer', {}), 's': ('toggle_raw_segmentation_layer', {}),
    'Shift-q': ('toggle_neuropal_segmentation_layer', {}), 'Shift-e': ('toggle_manual_ids', {}),
    'Shift-w': ('toggle_neuron_ids', {}), 'j': ('zoom_to_end_of_current_tracklet', {}),
    'h': ('zoom_to_start_of_current_tracklet', {}), 'g': ('zoom_to_next_conflict', {}),
    'q': ('split_current_tracklet_keep_left', {}), 'e': ('split_current_tracklet_keep_right', {}),
    'c': ('save_current_tracklet_to_neuron', {}), 'w': ('clear_current_tracklet', {}),
    'Shift-c': ('change_tracklet_to_currently_attached_tracklet', {}), 'x': ('save_segmentation_to_tracklet', {}),
    'r': ('clear_current_segmentations', {}), 'v': ('print_tracklets', {}),
    'Shift-t': ('remove_all_tracklet_napari_layers', {}), 'Shift-f': ('zoom_to_next_ground_truth_conflict', {}),
    'Shift-r': ('update_trace_or_tracklet_subplot', {}), 'Shift-p': ('refresh_default_napari_layers', {}),
    'Shift-u': ('refresh_segmentation_metadata', {}),
    'Shift-Alt-Ctrl-t': ('remove_all_tracklets_after_current_time', {}),
    'n': ('go_to_next_suggested_id', {}), 'Shift-n': ('go_to_next_suggested_id', dict(step=-1)),
    'y': ('accept_suggested_id_of_current_neuron', {}),
}


@pytest.mark.parametrize('selected', ['no layer', 'segmentation', 'points', 'added later'])
def test_keys_call_the_right_function(explorer, selected):
    """Also if napari has another shortcut for the key in the selected layer, e.g. 1 to erase in a segmentation"""
    viewer = explorer.viewer = ViewerModel()
    explorer.load_tracklets = True
    viewer.add_labels(np.zeros((2, 2), dtype=int), name='segmentation')
    viewer.add_points([[0, 1]], name='points')
    explorer.initialize_shortcuts()
    viewer.add_points([[0, 1]], name='added later')
    handler = KeymapHandler()
    handler.keymap_providers = [viewer] if selected == 'no layer' else [viewer.layers[selected], viewer]  # As in napari
    for key, (method, kwargs) in EXPECTED.items():
        assert callable(getattr(NapariTraceExplorer, method))
        setattr(explorer, method, Mock())
        handler.press_key(normalize_key_combo(key))
        getattr(explorer, method).assert_called_once_with(**kwargs)
        delattr(explorer, method)
    assert viewer.layers['segmentation'].mode == 'pan_zoom'


def _shown_shortcuts(explorer):
    explorer.show_all_shortcuts()
    text = explorer.shortcutsWindow.findChild(QTextBrowser).toPlainText()
    keys = {description: key for rows in explorer.keyboard_shortcuts.values() for key, description, *_ in rows}
    return text, {key for description, key in keys.items() if description in text}


def test_tracklet_keys_need_tracklets(explorer, monkeypatch):
    warn = Mock()
    monkeypatch.setattr('wbfm.gui.utils.napari_trace_explorer.show_warning', warn)
    viewer = explorer.viewer = ViewerModel()
    explorer.load_tracklets = False
    explorer.clear_current_segmentations = explorer.zoom_next = Mock()
    explorer.initialize_shortcuts()
    handler = KeymapHandler()
    handler.keymap_providers = [viewer]
    handler.press_key('R')
    assert '--load_tracklets' in warn.call_args[0][0] and not explorer.zoom_next.called
    handler.press_key('D')
    explorer.zoom_next.assert_called_once()
    warn.assert_called_once()


def test_window_with_all_shortcuts(explorer):
    assert sorted(key for rows in explorer.keyboard_shortcuts.values() for key, *_ in rows) == sorted(EXPECTED)
    explorer.load_tracklets = True
    explorer.manualNeuronNameEditor.suggestions = {}
    text, keys = _shown_shortcuts(explorer)
    assert keys >= {key for key in EXPECTED if key[-1] not in '123'}  # One description for 1 to 4
    assert 'Ctrl + 1, Ctrl + 2, Ctrl + 3, Ctrl + 4' in text
    for title, rows in explorer.mouse_shortcuts.items():
        assert title in text and all(description in text for _, description in rows)
    # The same window opens again
    window = explorer.shortcutsWindow
    window.close()
    explorer.show_all_shortcuts()
    assert explorer.shortcutsWindow is window and window.isVisible()


def test_window_only_shows_what_can_be_used(explorer):
    """No tracklets, Neuropal stack or suggestions"""
    explorer.load_tracklets = False
    del explorer.viewer.layers['Neuropal segmentation']
    text, keys = _shown_shortcuts(explorer)
    tracklet_keys = {key for key, *_ in explorer.keyboard_shortcuts['Tracklets']}
    assert len(tracklet_keys) == 14
    assert keys == {key for key in EXPECTED if key[-1] not in '123'} - tracklet_keys - {'Shift-q', 'n', 'Shift-n', 'y'}
    for hidden in ['racklet', 'europal', 'uggested', 'layer Raw segmentation']:
        assert hidden not in text
    assert 'Ctrl + middle-click' in text  # Mark as invalid


@pytest.mark.parametrize('tracklets', [False, True])
def test_only_the_tracklet_shortcuts_need_tracklets(explorer, tracklets):
    explorer.load_tracklets = tracklets
    assert ('racklet' in _shown_shortcuts(explorer)[0]) == tracklets
