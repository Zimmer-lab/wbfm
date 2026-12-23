"""The table of neuron names: swapping left and right, duplicates, and not losing names if the GUI crashes"""
import logging
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QMessageBox

from wbfm.gui.utils.napari_trace_explorer import NapariTraceExplorer
from wbfm.gui.utils.utils_gui import NeuronNameEditor, on_close, swap_left_right

YES, NO = QMessageBox.Yes, QMessageBox.No


@pytest.mark.parametrize('name, swapped', [
    ('AVAL', 'AVAR'), ('SMDVR', 'SMDVL'), ('OLLL', 'OLLR'), ('OLLR', 'OLLL'),
    # Uncertain
    ('AVAL_', 'AVAR_'), ('AVBR?', 'AVBL?'), ('RMDVL_?', 'RMDVR_?'),
    # Short names with a partner, and without
    ('I2L', 'I2R'), ('M3R', 'M3L'), ('MCL', 'MCR'),
    ('AVL', 'AVL'), ('RIR', 'RIR'), ('AQR', 'AQR'), ('PVR', 'PVR'), ('OLL', 'OLL'),
    # Several, or the side is separate
    ('AVAL or AVBL', 'AVAR or AVBR'), ('RMDVL_AVAL', 'RMDVR_AVAR'), ('AUAR/RIM', 'AUAL/RIM'), ('RICL?AVDL?', 'RICR?AVDR?'),
    ('AVA_L', 'AVA_R'), ('VG_post_FWD_R', 'VG_post_FWD_L'), ("cor'L", "cor'R"),
    # Lateral neurons
    ('IL1LR', 'IL1LL'), ('Il2LL', 'Il2LR'),
    # No side
    ('RIS', 'RIS'), ('VB02', 'VB02'), ('neuron_012', 'neuron_012'), ('', ''), ('tail', 'tail'),
])
def test_swap_left_right(name, swapped):
    assert swap_left_right(name) == swapped
    assert swap_left_right(swapped) == name


@pytest.fixture
def question(monkeypatch):
    """The user's answer to all message boxes"""
    question = Mock(return_value=YES)
    for name in ('question', 'warning'):
        monkeypatch.setattr(QMessageBox, name, staticmethod(question))
    return question


@pytest.fixture
def open_editor(tmp_path, monkeypatch, question):
    """Opens the table like a new session of the GUI: from the saved file, if there is one"""
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    fname, editors = tmp_path / 'manual_annotation.xlsx', []

    def _open(names=None):
        if names is None:
            df = pd.read_excel(fname, na_filter=False)
        else:
            df = pd.DataFrame({'Neuron ID': [f'neuron_{i + 1:03d}' for i in range(len(names))], 'Finished?': False,
                               'ID1': names, 'ID2': '', 'Certainty': 0, 'Notes': ''})
        editor = NeuronNameEditor()
        editor._unsaved_copy_timer.setInterval(20)
        editors.append(editor)
        editor.import_dataframe(df, str(fname))
        return editor

    yield _open
    for editor in editors:
        editor._unsaved_copy_timer.stop()
        editor.close()
    del app


def names_of(editor):
    in_table = [editor.model.item(row, editor.manual_id_column_idx).text() for row in range(editor.model.rowCount())]
    assert in_table == editor.df['ID1'].tolist()
    return in_table


def type_name(editor, row, name):
    editor.model.item(row, editor.manual_id_column_idx).setText(name)


def test_swap_button_also_swaps_uncertain_names(open_editor):
    editor = open_editor(['AVAL', 'AVAR_', 'AVL', ''])
    changed = Mock()
    editor.multiple_annotations_updated.connect(changed)
    editor.swapLRButton.click()
    assert names_of(editor) == ['AVAR', 'AVAL_', 'AVL', '']
    changed.assert_called_once_with(['neuron_001', 'neuron_002'], ['AVAL', 'AVAR_'], ['AVAR', 'AVAL_'])


def test_duplicates_include_uncertain_names(open_editor):
    editor = open_editor(['AVAL', 'AVBR', 'AVAL_', 'AVBR', 'RIS?', '', '', 'nan', 'nan', 'RID', 'neuron_011'])
    shown = [editor.duplicatesList.item(i).text() for i in range(editor.duplicatesList.count())]
    assert shown == ['AVAL (neuron_001, neuron_003 as AVAL_)', 'AVBR (neuron_002, neuron_004)']
    type_name(editor, 2, 'RIS')
    shown = [editor.duplicatesList.item(i).text() for i in range(editor.duplicatesList.count())]
    assert shown == ['AVBR (neuron_002, neuron_004)', 'RIS (neuron_003, neuron_005 as RIS?)']


@pytest.mark.parametrize('change, expected', [
    (lambda editor: type_name(editor, 1, 'AVAR'), ['AVAL', 'AVAR', '']),
    (lambda editor: editor.swapLRButton.click(), ['AVAR', '', '']),
    (lambda editor: editor.deleteAllButton.click(), ['', '', '']),
])
def test_restore_names_after_a_crash(open_editor, question, change, expected):
    # A new project: neurons without an ID have their own name
    crashed = open_editor(['AVAL', 'neuron_002', 'neuron_003'])
    QTest.qWait(100)
    assert not crashed.unsaved_filename.exists()  # Nothing was changed yet
    change(crashed)
    QTest.qWait(200)
    question.reset_mock()

    editor = open_editor()
    assert names_of(editor) == ['AVAL', '', '']
    changed = Mock()
    editor.multiple_annotations_updated.connect(changed)
    editor.offer_to_restore_unsaved_changes()
    question.assert_called_once()
    assert 'Neurons with changes: 1.' in question.call_args[0][2]  # Not all neurons without an ID
    assert names_of(editor) == expected
    changed.assert_called_once()  # Updates the names in the layer

    # Still not saved, so the copy is needed if it crashes again
    assert editor.unsaved_filename.exists()
    assert editor.save_df_to_disk()
    assert not editor.unsaved_filename.exists()
    QTest.qWait(100)
    assert not editor.unsaved_filename.exists()
    assert names_of(open_editor()) == expected


def test_restore_other_columns_and_types(open_editor):
    crashed = open_editor(['AVAL', 'RIS'])
    crashed.model.item(0, list(crashed.df.columns).index('Certainty')).setText('2')
    crashed.model.item(1, crashed.notes_column_idx).setText('a "quote", and\ntwo lines')
    crashed.write_unsaved_copy()
    editor = open_editor()
    editor.offer_to_restore_unsaved_changes()
    assert editor.df['Certainty'].tolist() == [2, 0] and editor.df['Certainty'].dtype == 'int64'
    assert editor.df['Notes'].tolist() == ['', 'a "quote", and\ntwo lines']
    assert names_of(editor) == ['AVAL', 'RIS']


def test_declined_names_are_kept_in_a_file(open_editor, question, tmp_path):
    crashed = open_editor(['AVAL', ''])
    type_name(crashed, 1, 'AVAR')
    crashed.write_unsaved_copy()
    question.return_value = NO
    editor = open_editor()
    editor.offer_to_restore_unsaved_changes()
    assert names_of(editor) == ['AVAL', '']
    assert pd.read_csv(tmp_path / 'manual_annotation_not_restored.csv')['ID1'].tolist() == ['AVAL', 'AVAR']
    # It does not ask again
    question.reset_mock()
    open_editor().offer_to_restore_unsaved_changes()
    question.assert_not_called()


def test_no_question_if_everything_was_saved(open_editor, question):
    crashed = open_editor(['AVAL', ''])
    type_name(crashed, 1, 'AVAR')
    crashed.write_unsaved_copy()
    crashed._dataframe_to_save().to_excel(crashed.filename, index=False)  # E.g. crashed while saving
    editor = open_editor()
    editor.offer_to_restore_unsaved_changes()
    question.assert_not_called()
    assert not editor.unsaved_filename.exists()


def test_neurons_that_do_not_exist_anymore(open_editor):
    crashed = open_editor(['', '', ''])
    type_name(crashed, 0, 'AVAL')
    type_name(crashed, 2, 'AVAR')
    crashed.write_unsaved_copy()
    crashed.df.iloc[[1, 0]].to_excel(crashed.filename, index=False)  # Other order, and one neuron less
    pd.read_excel(crashed.filename, na_filter=False).assign(ID1='').to_excel(crashed.filename, index=False)
    editor = open_editor()
    editor.offer_to_restore_unsaved_changes()
    assert dict(zip(editor.df['Neuron ID'], names_of(editor))) == {'neuron_002': '', 'neuron_001': 'AVAL'}


@pytest.fixture
def explorer(tmp_path, open_editor):
    project = SimpleNamespace(project_config=SimpleNamespace(has_valid_self_path=False), project_dir=tmp_path,
                              logger=logging.getLogger(__name__), segmentation_metadata=None,
                              tracklet_annotator=SimpleNamespace(saving_lock=threading.Lock()))
    ui = NapariTraceExplorer(project, QApplication.instance())
    ui.manualNeuronNameEditor = open_editor(['AVAL', ''])
    ui.main_window = Mock()
    yield ui
    ui.close()


def close_window(explorer):
    event = Mock()
    on_close(None, event, widget=explorer, callbacks=[explorer.save_everything_to_disk])
    assert event.accept.called != event.ignore.called
    assert event.accept.called == explorer.main_window.quit.called
    return event.accept.called


def is_open_in_excel(monkeypatch):
    monkeypatch.setattr(pd.DataFrame, 'to_excel', Mock(side_effect=PermissionError('open in Excel')))


def test_failed_saving_shows_a_warning(explorer, question, monkeypatch):
    editor = explorer.manualNeuronNameEditor
    type_name(editor, 1, 'AVAR')
    assert explorer.save_everything_to_disk()
    question.assert_not_called()

    is_open_in_excel(monkeypatch)
    type_name(editor, 1, 'RIS')
    assert not explorer.save_everything_to_disk()
    question.assert_called_once()
    message = question.call_args[0][2]
    assert 'Excel' in message and editor.filename in message and 'quit anyway' not in message
    assert editor.unsaved_filename.name in message
    assert pd.read_csv(editor.unsaved_filename)['ID1'].tolist() == ['AVAL', 'RIS']


def test_error_in_one_step_does_not_stop_the_others(explorer, question):
    explorer.load_tracklets = True
    explorer.dat.segmentation_metadata = SimpleNamespace(
        overwrite_original_detection_file=Mock(side_effect=OSError('disk full')))
    explorer.dat.tracklet_annotator.save_manual_matches_to_disk = Mock(return_value=None)  # No changes
    type_name(explorer.manualNeuronNameEditor, 1, 'AVAR')
    assert not explorer.save_everything_to_disk()
    assert 'segmentation metadata' in question.call_args[0][2] and 'Excel' not in question.call_args[0][2]
    assert pd.read_excel(explorer.manualNeuronNameEditor.filename)['ID1'].tolist() == ['AVAL', 'AVAR']


@pytest.mark.parametrize('answers, closes', [([YES, NO], False), ([YES, YES], True), ([NO, YES], False)])
def test_closing_if_saving_fails(explorer, question, monkeypatch, answers, closes):
    """Answers: close the GUI? Then, because saving failed: quit anyway?"""
    is_open_in_excel(monkeypatch)
    type_name(explorer.manualNeuronNameEditor, 1, 'RIS')
    question.side_effect = answers
    assert close_window(explorer) == closes
    assert ('quit anyway' in question.call_args[0][2]) == (answers[0] == YES)


@pytest.mark.parametrize('answer', [YES, NO])
def test_closing_saves_the_names(explorer, question, answer):
    type_name(explorer.manualNeuronNameEditor, 1, 'RIS')
    question.return_value = answer
    assert close_window(explorer) == (answer == YES)
    question.assert_called_once()
    assert pd.read_excel(explorer.manualNeuronNameEditor.filename)['ID1'].tolist() == ['AVAL', 'RIS']
