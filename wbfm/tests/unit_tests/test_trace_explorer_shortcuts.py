"""Exercise the segmentation callbacks with real napari labels and offscreen Qt editors."""
import logging
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from napari.layers import Labels
from napari.utils.interactions import mouse_press_callbacks
from PyQt5.QtWidgets import QApplication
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


def middle_click(layer, *modifiers, position=(0, 1)):
    event = SimpleNamespace(button=3, modifiers=modifiers, position=position, view_direction=None,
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
