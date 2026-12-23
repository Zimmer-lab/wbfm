"""Steps of opening the trace explorer that are optimized for large projects: same results as the simple versions."""
import pickle
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock

import numpy as np
import pandas as pd
import pytest
from PyQt5.QtWidgets import QApplication

from wbfm.gui.utils.napari_trace_explorer import NapariTraceExplorer
from wbfm.gui.utils.utils_gui import NeuronNameEditor
from wbfm.utils.external.utils_self_collision import calculate_self_collision_using_pairwise_distances
from wbfm.utils.general.postures.centerline_classes import WormFullVideoPosture
from wbfm.utils.general.utils_filenames import pickle_load_binary
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.projects.plotting_classes import TrackletAndSegmentationAnnotator
from wbfm.utils.tracklets.tracklet_class import DetectedTrackletsAndNeurons
from wbfm.utils.visualization.utils_napari import napari_labels_from_traces_dataframe


def test_pickle_from_old_pandas_is_read_directly(tmp_path, monkeypatch):
    df = pd.DataFrame({'x': [1., np.nan]}, index=pd.Index([3, 5]))
    new, old = b'cpandas.core.indexes.base\nIndex\n', b'cpandas.core.indexes.numeric\nInt64Index\n'
    dat = pickle.dumps(df, protocol=2)
    assert new in dat
    (tmp_path / 'old.pickle').write_bytes(dat.replace(new, old))
    monkeypatch.setattr(pd, 'read_pickle', Mock(side_effect=AssertionError('slow')))
    pd.testing.assert_frame_equal(pickle_load_binary(tmp_path / 'old.pickle'), df)


def test_points_layer_options():
    columns = pd.MultiIndex.from_product([['neuron_001', 'neuron_002'], ['z', 'x', 'y', 'label']])
    df = pd.DataFrame([[1., 2, 3, 1, 4, 5, 6, 2],
                       [0., 2, 3, 1, 4, 5, 6, np.nan],  # Gap (zero), and no label
                       [1., -2, 3, 1, 7, 8, 9, 2]], columns=columns)  # Invalid position
    options = napari_labels_from_traces_dataframe(df, neuron_name_dict={'neuron_002': 'AVAL'}, z_to_xy_ratio=2)
    np.testing.assert_array_equal(options['data'], [[0, 2, 2, 3], [0, 8, 5, 6], [2, 14, 8, 9]])
    assert options['properties'] == dict(automatic_label=[1, 2, 2], custom_label=['', 'AVAL', 'AVAL'])


def test_opening_name_table_keeps_text_and_updates_lists_once(tmp_path, monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    update = Mock(side_effect=NeuronNameEditor.update_all_widgets)
    monkeypatch.setattr(NeuronNameEditor, 'update_all_widgets', lambda self, *args: update(self))
    editor = NeuronNameEditor(neurons_to_id=['AVAL', 'AVAR'])
    df = pd.DataFrame({'Neuron ID': ['neuron_001', 'neuron_002', 'neuron_003'], 'Finished?': [True, '', 1.5],
                       'ID1': ['AVAL', 'AVAL', 'custom'], 'Certainty': [2, 0, 1], 'Notes': ['', 'a', 'b']})
    editor.import_dataframe(df, str(tmp_path / 'ids.xlsx'))
    assert update.call_count <= 2  # Not for every cell
    # The dataframe contains the text of the table, but numeric columns stay numeric
    assert editor.df['Finished?'].tolist() == ['True', '', '1.5']
    assert editor.df['Certainty'].tolist() == [2, 0, 1]
    lists = [[w.item(i).text() for i in range(w.count())]
             for w in (editor.duplicatesList, editor.notIdedList, editor.customIdedList)]
    assert lists == [['AVAL (neuron_001, neuron_002)'], ['AVAR'], ['custom']]
    # Editing a cell still updates the dataframe and the lists
    editor.model.item(1, 2).setText('AVAR')
    assert editor.df['ID1'].tolist() == ['AVAL', 'AVAR', 'custom']
    assert editor.duplicatesList.count() == editor.notIdedList.count() == 0
    editor.close()


def test_self_collision_with_gaps():
    x, y = np.random.default_rng(0).normal(size=(2, 200, 50))
    x[10], x[20, 30:] = np.nan, np.nan
    dist = np.sqrt((x - x[:, [3]]) ** 2 + (y - y[:, [3]]) ** 2)
    expected = pd.Series([np.nan if np.isnan(d).all() else np.nanquantile(d, np.arange(0.1, 0.2, 0.01)).mean()
                          for d in dist])
    expected = ((expected - expected.mean()) / expected.std(ddof=0)).rolling(5, center=True, min_periods=1).mean()
    _, actual = calculate_self_collision_using_pairwise_distances(x, y)
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize('times', [['11:21:26', '11:21:27'], ['11:21:26.612', '11:21:27.045'],
                                   ['2024-01-30 11:21:26.612', '2024-01-30 11:21:27.045'],
                                   ['11:21:26.612 01/30/2024', '11:21:27.045 01/30/2024']])
def test_time_of_stage_position(tmp_path, times):
    fname = tmp_path / 'stage-TablePosRecord.txt'
    fname.write_text(f'time,X,Y\n{times[0]},1,2\n{times[1]},3,4\n')
    index = WormFullVideoPosture(filename_table_position=str(fname)).raw_stage_position.index
    pd.testing.assert_index_equal(index, pd.DatetimeIndex(pd.read_csv(fname, index_col='time').index))


def test_clicking_database():
    columns = pd.MultiIndex.from_product([['tracklet_0000001', 'tracklet_0000002'], ['z', 'raw_segmentation_id']])
    df = pd.DataFrame([[1, 4, np.nan, np.nan], [1, 5, 2, 7]], columns=columns).astype(pd.SparseDtype(float, np.nan))
    tracklets = DetectedTrackletsAndNeurons(df, segmentation_metadata=Mock())
    tracklets.setup_interactivity()
    expected = {(0, 4): {'tracklet_0000001'}, (1, 5): {'tracklet_0000001'}, (1, 7): {'tracklet_0000002'}}
    assert tracklets.segmentation_id_to_tracklet_name_database == expected


@pytest.mark.parametrize('already_sparse', [False, True])
def test_cast_tracklets_to_sparse(already_sparse):
    columns = pd.MultiIndex.from_product([['tracklet_0000001', 'tracklet_0000002'], ['z', 'likelihood']], names=['a', 'b'])
    df = pd.DataFrame([[1, 0, np.nan, np.nan], [np.nan, np.nan, 2, .5]], columns=columns, index=[3, 4], dtype=float)
    dtype = pd.SparseDtype(float, np.nan)
    if already_sparse:
        df = df.astype({columns[0]: dtype})
    project = Mock(force_tracklets_to_be_sparse=True, all_used_fnames=[])
    project._load_df_tracklets.return_value = df, 'fname'
    project.project_config.get_training_config.return_value.config = dict(df_3d_tracklets='2-training_data/all_tracklets.pickle')
    pd.testing.assert_frame_equal(ProjectData.df_all_tracklets.func(project), df.astype(dtype))


def test_matches_are_not_loaded_without_ground_truth():
    project = Mock()
    project.finished_neuron_names.return_value = []
    type(project).raw_matches = PropertyMock(side_effect=AssertionError('large file'))
    annotator = SimpleNamespace(gt_mismatches=None, logger=Mock())
    TrackletAndSegmentationAnnotator.initialize_gt_model_mismatches(annotator, project)
    assert annotator.gt_mismatches is None


@pytest.mark.parametrize('residual_mode, calculated', [('none', ('neuron_002',)), ('pca', ('neuron_001', 'neuron_002'))])
def test_only_the_shown_trace_is_calculated(residual_mode, calculated):
    names = ['neuron_001', 'neuron_002']
    dat = SimpleNamespace(x_for_plots=[0, 1], calc_default_traces=Mock(
        side_effect=lambda neuron_names, **_: pd.DataFrame({n: [names.index(n)] * 2 for n in neuron_names})))
    dropdown = lambda text: SimpleNamespace(currentText=lambda: text, findText=names.index)
    ui = NapariTraceExplorer.__new__(NapariTraceExplorer)
    ui.__dict__.update(dat=dat, neurons_by_channel={'red': names}, current_neuron_name='neuron_002',
                       changeNeuronDropdown=dropdown('neuron_002'), changeChannelDropdown=dropdown('red'),
                       changeResidualModeDropdown=dropdown(residual_mode), get_trace_opt=lambda: dict(channel_mode='red'))
    _, y = ui.calculate_trace()
    assert y.tolist() == [1, 1]
    assert dat.calc_default_traces.call_args[1]['neuron_names'] == calculated
