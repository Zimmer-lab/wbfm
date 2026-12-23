"""The table of neuron names: swapping left and right, duplicates, and not losing names if the GUI crashes"""
import logging
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from napari.components import ViewerModel
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QMessageBox

from wbfm.gui.utils.napari_trace_explorer import NapariTraceExplorer
from wbfm.gui.utils.utils_gui import NeuronNameEditor, on_close, swap_left_right
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.projects.project_config_classes import ModularProjectConfig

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

    def _open(names=None, df=None):
        if df is not None:
            df = df.copy()
        elif names is None:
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


def test_declined_names_are_kept_in_files(open_editor, question, tmp_path):
    open_editor(['AVAL', ''])
    question.return_value = NO
    for i, name in enumerate(['AVAR', 'RIS']):
        crashed = open_editor()
        type_name(crashed, 1, name)
        crashed.write_unsaved_copy()
        os.utime(crashed.unsaved_filename, (1e9 + i, 1e9 + i))
        crashed._saved_at = None
        editor = open_editor()
        editor._saved_at = None
        editor.offer_to_restore_unsaved_changes()
        assert names_of(editor) == ['AVAL', '']
        assert question.call_count == i + 1
    declined = sorted(tmp_path.glob('manual_annotation_not_restored_*.csv'))
    assert [pd.read_csv(f)['ID1'].tolist() for f in declined] == [['AVAL', 'AVAR'], ['AVAL', 'RIS']]
    # It does not ask again
    open_editor().offer_to_restore_unsaved_changes()
    assert question.call_count == 2


def test_restoring_keeps_what_was_added_later(open_editor, question):
    crashed = open_editor(['AVAL', '', '', 'RID'])
    type_name(crashed, 1, 'AVAR')
    type_name(crashed, 3, 'RIS')
    crashed.write_unsaved_copy()
    question.return_value = NO
    # Somebody else works on the saved table afterwards
    pd.read_excel(crashed.filename, na_filter=False).assign(ID1=['AVAL_', '', 'AVBL', 'RID']).to_excel(
        crashed.filename, index=False)
    os.utime(crashed.unsaved_filename, (1e9, 1e9))
    question.return_value = YES
    editor = open_editor()
    editor.offer_to_restore_unsaved_changes()
    assert 'saved table was changed later' in question.call_args[0][2]
    assert question.call_args[0][-1] == NO  # The default
    assert names_of(editor) == ['AVAL', 'AVAR', 'AVBL', 'RIS']  # Not without AVBL


def test_names_stay_in_the_copy_until_the_table_can_be_saved(open_editor, question, monkeypatch):
    """Open in Excel for several sessions; then, the old table is saved there"""
    first = open_editor(['AVAL', ''])
    old = pd.read_excel(first.filename, na_filter=False)
    with monkeypatch.context() as m:
        is_open_in_excel(m)
        type_name(first, 1, 'AVAR')
        assert not first.save_df_to_disk()
        assert first.write_unsaved_copy()
        for _ in range(2):
            # The project loads the newest file, which is the .h5
            session = open_editor(df=pd.read_hdf(str(first.filename).replace('.xlsx', '.h5')))
            assert names_of(session) == ['AVAL', 'AVAR']
            session.offer_to_restore_unsaved_changes()
            assert session.unsaved_filename.exists()
            QTest.qWait(100)
            assert not session.save_df_to_disk()
            assert session.unsaved_filename.exists()
    question.assert_not_called()
    old.to_excel(first.filename, index=False)
    editor = open_editor()
    editor.offer_to_restore_unsaved_changes()
    question.assert_called_once()
    assert names_of(editor) == ['AVAL', 'AVAR']


def test_table_only_in_the_h5_is_copied(open_editor, question, monkeypatch):
    """The names could not be saved in the Excel file, and the copy does not exist"""
    editor = open_editor(['AVAL', 'AVAR'])
    is_open_in_excel(monkeypatch)
    session = open_editor(df=editor.df)
    session.offer_to_restore_unsaved_changes()
    QTest.qWait(200)
    assert pd.read_csv(session.unsaved_filename)['ID1'].tolist() == ['AVAL', 'AVAR']


def test_copy_of_another_open_session_is_not_deleted(open_editor):
    first, second = open_editor(['', '']), open_editor(['', ''])
    type_name(second, 1, 'RIS')
    second.write_unsaved_copy()
    type_name(first, 0, 'AVAL')
    first.write_unsaved_copy()
    assert second.save_df_to_disk()
    assert pd.read_csv(first.unsaved_filename, na_filter=False)['ID1'].tolist() == ['AVAL', '']
    assert first.save_df_to_disk()
    assert not first.unsaved_filename.exists()


@pytest.mark.parametrize('fails', ['to_hdf', 'to_excel'])
def test_full_disk_does_not_destroy_the_saved_files(open_editor, tmp_path, monkeypatch, fails):
    editor = open_editor(['AVAL', ''])
    type_name(editor, 1, 'AVAR')

    def write_half(self, fname, *args, **kwargs):
        with open(fname, 'wb') as f:
            f.write(b'half')
        raise OSError(28, 'No space left on device')

    with monkeypatch.context() as m:
        m.setattr(pd.DataFrame, fails, write_half)
        with pytest.raises(OSError):
            editor.save_df_to_disk()
    assert pd.read_excel(editor.filename, na_filter=False)['ID1'].tolist() == ['AVAL', '']
    pd.read_hdf(tmp_path / 'manual_annotation.h5')
    assert not list(tmp_path.glob('*temporary*'))
    assert editor.has_unsaved_changes


def test_saving_keeps_the_file_itself(open_editor, tmp_path):
    """E.g. its permissions in a shared folder, or if it is a link"""
    editor = open_editor(['AVAL', ''])
    real = tmp_path / 'real.xlsx'
    os.replace(editor.filename, real)
    os.chmod(real, 0o664)
    os.symlink(real, editor.filename)
    before = real.stat()
    type_name(editor, 1, 'AVAR')
    assert editor.save_df_to_disk()
    assert os.path.islink(editor.filename) and real.stat().st_ino == before.st_ino
    assert real.stat().st_mode == before.st_mode
    assert pd.read_excel(real)['ID1'].tolist() == ['AVAL', 'AVAR']


def test_example_table_opens(open_editor):
    NeuronNameEditor(DEBUG=True).close()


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
    save_metadata = Mock(side_effect=OSError('disk full'))
    explorer.dat.segmentation_metadata = SimpleNamespace(overwrite_original_detection_file=save_metadata)
    explorer.dat.tracklet_annotator.save_manual_matches_to_disk = Mock(return_value=None)  # No changes
    type_name(explorer.manualNeuronNameEditor, 1, 'AVAR')
    assert not explorer.save_everything_to_disk()
    message = question.call_args[0][2]
    assert 'segmentation metadata could not be saved: disk full' in message and 'Excel' not in message
    assert pd.read_excel(explorer.manualNeuronNameEditor.filename)['ID1'].tolist() == ['AVAL', 'AVAR']


def test_metadata_of_somebody_else(explorer, question):
    """Is also written without tracklets (Shift+U can change it), but usually nothing changed"""
    explorer.load_tracklets = False
    save_metadata = Mock(return_value=False)
    explorer.dat.segmentation_metadata = SimpleNamespace(overwrite_original_detection_file=save_metadata)
    explorer.dat.tracklet_annotator.save_manual_matches_to_disk = Mock(return_value=None)
    assert explorer.save_everything_to_disk()
    save_metadata.assert_called_once()
    question.assert_not_called()


def test_message_if_the_disk_is_full(explorer, question, monkeypatch):
    editor = explorer.manualNeuronNameEditor
    type_name(editor, 1, 'RIS')
    monkeypatch.setattr(pd.DataFrame, 'to_excel', Mock(side_effect=OSError(28, 'No space left on device')))
    assert not explorer.save_everything_to_disk()
    message = question.call_args[0][2]
    assert 'No space left' in message and 'Excel' not in message and editor.unsaved_filename.name in message
    monkeypatch.setattr(pd.DataFrame, 'to_csv', Mock(side_effect=OSError(28, 'No space left on device')))
    explorer.save_everything_to_disk()
    assert 'changes are lost' in question.call_args[0][2]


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


@pytest.fixture
def project(tmp_path):
    """A project with two neurons and nothing else"""
    (tmp_path / 'project_config.yaml').write_text('project_dir: .\n')
    folder = tmp_path / '3-tracking' / 'manual_annotation'
    folder.mkdir(parents=True)
    fname = folder / 'manual_annotation.xlsx'

    def load():
        project = ProjectData(str(tmp_path), ModularProjectConfig(None))
        project.project_config = SimpleNamespace(
            has_valid_self_path=True, logger=logging.getLogger(__name__),
            get_visualization_config=lambda: SimpleNamespace(config=dict(neurons_to_id=[])))
        project.get_default_manual_annotation_fname = lambda **_: str(fname)
        project.neuron_names, project.df_suggested_ids = ['neuron_001', 'neuron_002'], None
        return project

    load.folder = folder
    return load


@pytest.fixture
def open_table(project, monkeypatch, question):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ProjectData, 'neuron_names', None)
    monkeypatch.setattr(ProjectData, 'df_suggested_ids', None)
    monkeypatch.setattr(ProjectData, 'shortened_name', 'worm1')
    editors = []

    def _open():
        editors.append(project().build_neuron_editor_gui())
        return editors[-1]

    _open.folder = project.folder
    yield _open
    for editor in editors:
        if editor is not None:
            editor._unsaved_copy_timer.stop()
            editor.close()
    del app


def test_empty_files_are_not_used(open_table):
    editor = open_table()
    type_name(editor, 0, 'AVAL')
    assert editor.save_df_to_disk()
    folder = open_table.folder
    (folder / 'manual_annotation.xlsx').write_bytes(b'')  # The newest file
    assert names_of(open_table())[0] == 'AVAL'
    # Then only the backup, which is from the last opening
    for name in ('manual_annotation.xlsx', 'manual_annotation.h5'):
        (folder / name).write_bytes(b'')
    editor = open_table()
    assert names_of(editor)[0] == 'AVAL' and editor.filename.endswith('/manual_annotation.xlsx')


def test_unreadable_files_are_kept(open_table):
    open_table()
    folder = open_table.folder
    names = [f'manual_annotation{end}' for end in ('.xlsx', '.h5', '_backup.xlsx')]
    for name in names:
        (folder / name).write_bytes(b'maybe somebody can repair this')
    assert names_of(open_table()) == ['neuron_001', 'neuron_002']
    kept = [folder / f'manual_annotation{end}' for end in
            ('_unreadable.xlsx', '_unreadable.h5', '_backup_unreadable.xlsx')]
    assert all(f.read_bytes() == b'maybe somebody can repair this' for f in kept)
    assert all((folder / name).stat().st_size > 1000 for name in names)


def test_deleted_table_is_not_restored_from_the_backup(open_table):
    editor = open_table()
    type_name(editor, 0, 'AVAL')
    assert editor.save_df_to_disk()
    open_table()  # Writes the backup
    for name in ('manual_annotation.xlsx', 'manual_annotation.h5'):
        (open_table.folder / name).unlink()
    assert names_of(open_table()) == ['neuron_001', 'neuron_002']


def test_backup_can_not_be_written(open_table, monkeypatch):
    to_excel = pd.DataFrame.to_excel

    def fail(self, fname, *args, **kwargs):
        if 'backup' in Path(fname).name:
            raise OSError(28, 'No space left on device')
        to_excel(self, fname, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, 'to_excel', fail)
    assert open_table() is not None


def test_trace_explorer_and_grid_plot_offer_to_restore(open_editor, tmp_path, monkeypatch, question):
    """In both programs that open the table"""
    from wbfm.gui.utils import utils_gui_matplot
    crashed = open_editor(['AVAL', ''])
    type_name(crashed, 1, 'AVAR')
    crashed.write_unsaved_copy()

    editor = open_editor()
    monkeypatch.setattr(utils_gui_matplot, 'make_grid_plot_from_project', Mock(side_effect=lambda *_, **__: Mock()))
    monkeypatch.setattr(utils_gui_matplot.ClickableGridPlot, 'load_previous_file', Mock())
    monkeypatch.setattr(utils_gui_matplot.ClickableGridPlot, 'connect', Mock(), raising=False)
    project = Mock(project_dir=str(tmp_path), neuron_names=[], build_neuron_editor_gui=lambda: editor)
    grid = utils_gui_matplot.ClickableGridPlot.__new__(utils_gui_matplot.ClickableGridPlot)
    try:
        grid.__init__(project)
    except Exception as e:  # The rest of the plot is not needed here
        logging.info(e)
    question.assert_called_once()
    assert names_of(editor) == ['AVAL', 'AVAR']

    # If the table can't be saved, there is a message, and the names are in the copy
    grid.editor, grid.project_data, grid.selected_neurons = editor, project, {}
    folder = SimpleNamespace(absolute_subfolder=str(tmp_path))
    project.project_config.get_visualization_config = lambda **_: folder
    is_open_in_excel(monkeypatch)
    try:
        grid.write_file(None)
    except PermissionError:
        pass  # The other table in the same folder
    assert 'could not be saved' in question.call_args[0][2]
    assert pd.read_csv(editor.unsaved_filename)['ID1'].tolist() == ['AVAL', 'AVAR']


def test_opening_the_trace_explorer_offers_to_restore(open_editor, tmp_path, monkeypatch, question):
    crashed = open_editor(['AVAL', ''])
    type_name(crashed, 1, 'AVAR')
    crashed.write_unsaved_copy()

    traces = pd.concat({f'neuron_{i:03d}': pd.DataFrame({'z': 2., 'x': 10. * i, 'y': 5., 'label': i, 'likelihood': 1.,
                                                         'intensity_image': 1.}, index=range(5)) for i in (1, 2)}, axis=1)
    project = ProjectData(str(tmp_path), ModularProjectConfig(None), red_traces=traces, green_traces=traces)
    project.num_frames, project.final_tracks, project.physical_unit_conversion = 5, traces, None
    editor = open_editor()
    monkeypatch.setattr(ProjectData, 'build_neuron_editor_gui', lambda *_, **__: editor)
    model = ViewerModel()
    project.add_layers_to_viewer(model, which_layers=['Neuron IDs', 'Manual IDs'])
    viewer = Mock(wraps=model, window=Mock())
    viewer.layers, viewer.dims = model.layers, model.dims
    ui = NapariTraceExplorer(project, QApplication.instance())
    ui.setup_ui(viewer)
    question.assert_called_once()
    assert names_of(editor) == ['AVAL', 'AVAR']
    assert set(model.layers['Manual IDs'].properties['custom_label']) == {'', 'AVAR'}  # Also in the layer
    ui.close()
