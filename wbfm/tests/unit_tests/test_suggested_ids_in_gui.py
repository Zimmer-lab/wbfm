"""Suggested neuron IDs in the trace explorer: extra columns in the table of neuron names, and a layer with the names"""
import logging
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from napari.components import ViewerModel
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QLineEdit

import wbfm
from wbfm.gui.utils.napari_trace_explorer import NapariTraceExplorer
from wbfm.gui.utils.utils_gui import NeuronNameEditor
from wbfm.utils.nn_utils.neuron_id_suggestions import suggestions_table
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.utils.visualization.napari_from_project_data_class import NapariLayerInitializer

NEURONS = ['neuron_001', 'neuron_002', 'neuron_003']
TITLES = ['Suggested ID', 'Confidence', 'Most likely IDs']


@pytest.fixture
def suggestions():
    # AVAL: confident, AVAR: not very confident, neuron_003: no suggestion
    probabilities = np.array([[.9, .06, .04], [.3, .6, .1], [.4, .4, .2]])
    return suggestions_table(NEURONS, probabilities, ['AVAL', 'AVAR'], {'neuron_001': 'AVAL'})


@pytest.fixture
def manual():
    return pd.DataFrame({'Neuron ID': NEURONS[::-1], 'Finished?': False, 'ID1': ['RID', '', 'AVAL'], 'ID2': '',
                         'Certainty': [2, 0, 1], 'Notes': ''})


@pytest.fixture
def open_editor(tmp_path, monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    editors = []

    def _open(df, df_suggestions=None):
        editor = NeuronNameEditor(df_suggestions=df_suggestions)
        editors.append(editor)
        editor.import_dataframe(df, str(tmp_path / 'manual_annotation.xlsx'))
        return editor

    yield _open
    for editor in editors:
        editor.close()
    del app


def shown(editor):
    """The table as the user sees it: title -> texts"""
    header, model = editor.tableView.horizontalHeader(), editor.model
    columns = [header.logicalIndex(i) for i in range(model.columnCount())]
    return {model.horizontalHeaderItem(c).text(): [model.item(r, c).text() for r in range(model.rowCount())]
            for c in columns}


def test_table_says_if_the_activity_was_used(open_editor, manual, suggestions):
    table = shown(open_editor(manual, suggestions.assign(**{'ID1 without activity': ''})))
    assert 'Suggested ID (uses activity)' in table and 'Suggested ID' not in table
    assert 'Suggested ID' in shown(open_editor(manual, suggestions))  # Not remembered for other projects


def test_table_shows_suggestions_next_to_the_manual_ids(open_editor, manual, suggestions):
    table = shown(open_editor(manual, suggestions))
    assert list(table) == ['Neuron ID', 'Finished?', 'ID1'] + TITLES + ['ID2', 'Certainty', 'Notes']
    # Matched by the name of the neuron, not by the row
    assert table['Suggested ID'] == ['', 'AVAR', 'AVAL']
    assert table['Confidence'] == ['', '0.6', '0.9']
    assert table['Most likely IDs'][2] == 'AVAL 0.90, AVAR 0.06'
    assert table['ID1'] == ['RID', '', 'AVAL']


def test_suggestions_are_read_only_and_never_saved(open_editor, manual, suggestions):
    editor = open_editor(manual.copy(), suggestions)
    first = len(manual.columns)
    editable = [bool(editor.model.item(1, c).flags() & Qt.ItemIsEditable) for c in range(editor.model.columnCount())]
    assert editable[1:] == [True] * (first - 1) + [False] * 3
    editor.update_dataframe_from_table()
    # Also if something changes a whole row
    editor.update_dataframe_range_from_table(editor.model.index(1, 0),
                                             editor.model.index(1, editor.model.columnCount() - 1))
    assert editor.save_df_to_disk()
    saved = pd.read_excel(editor.filename, na_filter=False)
    assert list(saved.columns) == list(manual.columns)
    assert saved['ID1'].tolist() == ['RID', '', 'AVAL']


@pytest.mark.parametrize('with_suggestions', [False, True])
def test_typing_and_tab_skips_the_suggestions(open_editor, manual, suggestions, with_suggestions):
    editor = open_editor(manual.copy(), suggestions if with_suggestions else None)
    editor.show()
    editor.jump_focus_to_neuron('neuron_002')
    for text in ['AVAL', 'AVAR', '2']:
        for key in [text, '\t']:
            open_cells = [cell for cell in editor.tableView.findChildren(QLineEdit) if cell.isVisible()]
            QTest.keyClicks(open_cells[-1] if open_cells else editor.tableView, key)
            QApplication.processEvents()  # Closes the previous cell
    assert editor.df['ID1'].tolist() == ['RID', 'AVAL', 'AVAL']
    assert editor.df['ID2'].tolist() == ['', 'AVAR', '']
    assert editor.df['Certainty'].tolist() == [2, 2, 1]


def test_editing_still_works_with_suggestions(open_editor, manual, suggestions):
    editor = open_editor(manual.copy(), suggestions)
    updates = []
    editor.annotation_updated.connect(lambda *args: updates.append(args))
    editor.model.item(1, editor.manual_id_column_idx).setText('AVAR')
    assert updates == [('neuron_002', '', 'AVAR')]
    assert editor.df['ID1'].tolist() == ['RID', 'AVAR', 'AVAL']
    assert editor.mark_neuron_invalid('neuron_003')
    assert editor.df['Notes'].tolist() == ['Invalid', '', '']
    # This rebuilds the table
    editor.swap_left_right_annotations()
    table = shown(editor)
    assert table['ID1'] == ['RID', 'AVAL', 'AVAR']
    assert table['Suggested ID'] == ['', 'AVAR', 'AVAL']
    assert list(table)[3:6] == TITLES
    assert not editor.model.item(1, len(manual.columns)).flags() & Qt.ItemIsEditable


def test_accept_a_suggestion(open_editor, manual, suggestions):
    editor = open_editor(manual.copy(), suggestions)
    updates = []
    editor.annotation_updated.connect(lambda *args: updates.append(args))
    accepted, message = editor.accept_suggested_id('neuron_002')
    assert accepted and message == 'neuron_002 has the ID AVAR now'
    assert editor.df['ID1'].tolist() == ['RID', 'AVAR', 'AVAL']
    assert updates == [('neuron_002', '', 'AVAR')]
    # A second time: nothing changes
    assert editor.accept_suggested_id('neuron_002')[0] and len(updates) == 1
    # No suggestion, or not in the table
    for neuron in ['neuron_003', 'neuron_999']:
        assert editor.accept_suggested_id(neuron) == (False, f'There is no suggested ID for {neuron}')
    assert editor.save_df_to_disk()
    assert pd.read_excel(editor.filename, na_filter=False)['ID1'].tolist() == ['RID', 'AVAR', 'AVAL']


def test_accepting_never_replaces_another_id(open_editor, manual, suggestions):
    manual['ID1'] = ['AVAR_', 'RIML', 'neuron_001']
    editor = open_editor(manual.copy(), suggestions)
    accepted, message = editor.accept_suggested_id('neuron_002')
    assert not accepted and 'already has the ID RIML' in message
    assert editor.df['ID1'].tolist() == manual['ID1'].tolist()
    # The own name of the neuron is not an ID
    assert editor.accept_suggested_id('neuron_001')[0]
    # The user should know if another neuron has the same (uncertain) ID
    editor.model.item(1, editor.manual_id_column_idx).setText('')
    accepted, message = editor.accept_suggested_id('neuron_002')
    assert accepted and 'neuron_003 already had this ID' in message
    assert editor.df['ID1'].tolist() == ['AVAR_', 'AVAR', 'AVAL']


def test_accept_without_any_suggestions(open_editor, manual):
    assert not open_editor(manual).accept_suggested_id('neuron_002')[0]


def test_table_without_suggestions_is_unchanged(open_editor, manual):
    assert list(shown(open_editor(manual))) == list(manual.columns)


@pytest.fixture
def project(tmp_path):
    shutil.copytree(Path(wbfm.__file__).parent / 'new_project_defaults', tmp_path, dirs_exist_ok=True)
    return ProjectData(str(tmp_path), ModularProjectConfig(str(tmp_path / 'project_config.yaml')))


def test_latest_suggestions_are_loaded(project, tmp_path, suggestions):
    folder = tmp_path / '3-tracking'
    assert project.df_suggested_ids is None
    for name, neuron_id in [('', 'first'), ('-2', 'third'), ('-10', 'latest'), ('-1', 'second'), ('-old', 'other')]:
        suggestions.assign(ID1=neuron_id).to_excel(folder / f'suggested_neuron_ids{name}.xlsx', index=False)
    (folder / '~$suggested_neuron_ids-11.xlsx').write_text('Excel makes this file while a table is open')
    del project.df_suggested_ids
    df = project.df_suggested_ids
    assert set(df['ID1']) == {'latest'}
    assert df['Neuron ID'].tolist() == NEURONS
    # New ones become the latest, also if an old file was deleted
    (folder / 'suggested_neuron_ids-1.xlsx').unlink()
    assert project.get_suggested_ids_fname(new=True) == folder / 'suggested_neuron_ids-11.xlsx'


def test_first_suggestions_have_no_number(project, tmp_path):
    assert project.get_suggested_ids_fname() is None
    assert project.get_suggested_ids_fname(new=True) == tmp_path / '3-tracking' / 'suggested_neuron_ids.xlsx'


def test_suggestions_edited_by_hand(project, suggestions):
    suggestions = suggestions.astype({'Certainty': object})
    suggestions.loc[1, 'Certainty'], suggestions.loc[2, 'Certainty'] = 'maybe', ''
    suggestions.loc[1, 'ID1'], suggestions.loc[2, 'ID1'] = ' AVAR ', ' '
    suggestions.to_excel(project.get_suggested_ids_fname(new=True), index=False)
    viewer = ViewerModel()
    NapariLayerInitializer.add_layers_to_viewer(layers_project(project.df_suggested_ids), viewer,
                                                error_if_missing_layers=False)
    assert set(viewer.layers['Suggested IDs'].properties['custom_label']) == {'AVAL', 'AVAR?', ''}


def test_project_opens_the_table_with_suggestions(project, tmp_path, suggestions, manual, monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    suggestions.to_excel(project.get_suggested_ids_fname(new=True), index=False)
    manual.to_excel(project.get_default_manual_annotation_fname(), index=False)
    project.neuropal_manager = SimpleNamespace(df_ids=manual.copy(), df_id_fname=str(tmp_path / 'neuropal.xlsx'))
    editor, neuropal = project.build_neuron_editor_gui(), project.build_neuron_editor_gui(neuropal_subproject=True)
    assert shown(editor)['Suggested ID'] == ['', 'AVAR', 'AVAL']
    # The NeuroPAL stack has other neurons with the same names
    assert list(shown(neuropal)) == list(manual.columns)
    for fname in ['manual_annotation.xlsx', 'manual_annotation_backup.xlsx']:
        saved = pd.read_excel(tmp_path / '3-tracking' / 'manual_annotation' / fname, na_filter=False)
        assert list(saved.columns) == list(manual.columns)
        assert saved['ID1'].tolist() == ['RID', '', 'AVAL']
    editor.close(), neuropal.close()
    del app


@pytest.mark.parametrize('broken', ['not excel', 'missing columns'])
def test_unreadable_suggestions_are_ignored(project, tmp_path, suggestions, broken):
    fname = tmp_path / '3-tracking' / 'suggested_neuron_ids.xlsx'
    if broken == 'not excel':
        fname.write_text('not an excel file')
    else:
        suggestions.drop(columns='Confidence').to_excel(fname, index=False)
    assert project.df_suggested_ids is None


def test_project_without_a_folder_has_no_suggestions(tmp_path):
    assert ProjectData(str(tmp_path), ModularProjectConfig(None)).df_suggested_ids is None


def layers_project(df_suggested_ids):
    traces = pd.concat({n: pd.DataFrame({'z': 1., 'x': 10. * (i + 1), 'y': 5., 'label': i + 1}, index=range(2))
                        for i, n in enumerate(NEURONS)}, axis=1)
    return SimpleNamespace(red_traces=traces, green_traces=traces, red_data=None, green_data=None, segmentation=None,
                           raw_segmentation=None, intermediate_global_tracks=None, physical_unit_conversion=None,
                           project_config=None, logger=logging.getLogger(__name__), df_suggested_ids=df_suggested_ids,
                           neuron_name_to_manual_id_mapping=lambda **kwargs: {'neuron_003': 'RID'})


def test_layer_with_suggested_ids(suggestions):
    viewer = ViewerModel()
    NapariLayerInitializer.add_layers_to_viewer(layers_project(suggestions), viewer, error_if_missing_layers=False)
    layer = viewer.layers['Suggested IDs']
    assert not layer.visible
    names = dict(zip(layer.properties['automatic_label'], layer.properties['custom_label']))
    assert names == {1: 'AVAL', 2: 'AVAR?', 3: ''}
    # Below the manual ID, so that both can be read
    assert set(layer.text.values) == {' \n \nAVAL', ' \n \nAVAR?', ' \n \n'}
    assert set(viewer.layers['Manual IDs'].text.values) == {'', 'RID'}


@pytest.fixture
def open_explorer(tmp_path, monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    explorers = []

    def _open(df_suggested_ids):
        project = layers_project(df_suggested_ids)
        project.project_config, project.project_dir = SimpleNamespace(has_valid_self_path=False), tmp_path
        project.is_single_channel = False
        ui = NapariTraceExplorer(project, app)
        explorers.append(ui)
        ui.viewer = ViewerModel()
        NapariLayerInitializer.add_layers_to_viewer(project, ui.viewer, error_if_missing_layers=False)
        ui._setup_suggested_id_slider()
        return ui

    yield _open
    for ui in explorers:
        ui.close()
    del app


def names_in_view(ui):
    layer = ui.viewer.layers['Suggested IDs']
    return {text.strip() for text in layer._view_text} - {''}


def test_slider_hides_uncertain_names(open_explorer, suggestions):
    ui = open_explorer(suggestions)
    slider, layer = ui.suggestedIdSlider, ui.viewer.layers['Suggested IDs']
    # Nothing is hidden at the start, and the layer stays as it was
    assert (slider.minimum(), slider.value(), slider.maximum()) == (60, 60, 100)
    assert '60% confident (2 of 2)' in ui.suggestedIdSliderLabel.text() and not layer.visible
    slider.setValue(61)
    assert layer.visible and names_in_view(ui) == {'AVAL'}
    assert '61% confident (1 of 2)' in ui.suggestedIdSliderLabel.text()
    slider.setValue(90)
    assert names_in_view(ui) == {'AVAL'}
    slider.setValue(91)
    assert names_in_view(ui) == set()
    slider.setValue(60)
    assert names_in_view(ui) == {'AVAL', 'AVAR?'}
    # Other layers are not changed
    assert ui.viewer.layers['Manual IDs'].shown.all() and not ui.viewer.layers['Manual IDs'].visible


def test_slider_if_the_layer_is_removed_and_added_again(open_explorer, suggestions):
    ui = open_explorer(suggestions)
    del ui.viewer.layers['Suggested IDs']
    ui.suggestedIdSlider.setValue(80)
    NapariLayerInitializer.add_layers_to_viewer(ui.dat, ui.viewer, which_layers=['Suggested IDs'])
    ui.viewer.layers['Suggested IDs'].visible = True
    assert names_in_view(ui) == {'AVAL'}


def test_slider_with_neurons_edited_by_hand(open_explorer, suggestions):
    suggestions.loc[2, ['Neuron ID', 'ID1', 'Confidence']] = ['my notes', 'RIS', .5]
    ui = open_explorer(suggestions)
    ui.suggestedIdSlider.setValue(80)
    assert names_in_view(ui) == {'AVAL'}


def test_slider_with_confidence_edited_by_hand(open_explorer, suggestions):
    suggestions = suggestions.astype({'Confidence': object})
    suggestions.loc[1, 'Confidence'] = 'not sure'
    ui = open_explorer(suggestions)
    assert ui.suggestedIdSlider.minimum() == 90
    ui.suggestedIdSlider.setValue(91)
    ui.suggestedIdSlider.setValue(90)
    assert names_in_view(ui) == {'AVAL', 'AVAR?'}
    suggestions['Confidence'] = ''
    assert open_explorer(suggestions).suggestedIdSlider.minimum() == 0


def test_no_slider_without_suggestions(open_explorer, suggestions):
    assert open_explorer(None).suggestedIdSlider is None
    assert open_explorer(suggestions.assign(ID1='', Confidence=np.nan)).suggestedIdSlider is None


def manual_labels(ui, name='Manual IDs'):
    layer = ui.viewer.layers[name]
    assert layer.text.values.tolist() == layer.properties['custom_label'].tolist()
    labels = pd.Series(layer.text.values).groupby(layer.properties['automatic_label']).unique()
    return {i: names.tolist() for i, names in labels.items()}


def test_changed_names_are_shown_at_all_time_points(open_explorer, suggestions):
    ui = open_explorer(suggestions)
    assert manual_labels(ui) == {1: [''], 2: [''], 3: ['RID']}
    ui.update_neuron_id_strings_in_layer('neuron_002', '', 'A long name')  # Longer than all names before
    assert manual_labels(ui) == {1: [''], 2: ['A long name'], 3: ['RID']}
    ui.update_neuron_id_strings_in_layer('neuron_003', 'RID', '')
    ui.update_neuron_id_strings_in_layer('neuron_999', '', 'AVEL')  # In the table, but without a position
    assert manual_labels(ui) == {1: [''], 2: ['A long name'], 3: ['']}
    # Several at once, e.g. the button to swap left and right
    ui.update_neuron_id_strings_in_layer(['neuron_002', 'neuron_001'], ['A long name', ''], ['AVAR', 'AVAL'])
    assert manual_labels(ui) == {1: ['AVAL'], 2: ['AVAR'], 3: ['']}
    ui.update_neuron_id_strings_in_layer([], [], [])
    # The other layers are not changed
    assert set(ui.viewer.layers['Neuron IDs'].text.values) == {'1', '2', '3'}
    assert set(ui.viewer.layers['Suggested IDs'].properties['custom_label']) == {'AVAL', 'AVAR?', ''}


def test_changed_names_in_the_neuropal_layer(open_explorer, suggestions):
    ui = open_explorer(suggestions)
    ui.viewer.layers['Neuron IDs'].name = 'Neuropal IDs'
    ui.update_neuron_id_strings_in_layer('neuron_001', '', 'AVAL', neuropal=True)
    assert set(ui.viewer.layers['Neuropal IDs'].properties['custom_label']) == {'AVAL', ''}
    assert manual_labels(ui) == {1: [''], 2: [''], 3: ['RID']}


def test_no_layer_without_suggestions():
    viewer = ViewerModel()
    NapariLayerInitializer.add_layers_to_viewer(layers_project(None), viewer, error_if_missing_layers=False)
    assert 'Manual IDs' in viewer.layers
    assert 'Suggested IDs' not in viewer.layers
