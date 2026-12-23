"""
The tracklet annotator behind the GUI's correction mode: selecting, matching, removing and adding tracklets.

Uses the synthetic reference-segmentation project of wbfm.tests.fixtures.reference_tracklet_project: masks are static,
and neuron_001 (left out at volumes 10-11) and neuron_002 (left out at 20-24) each have two tracklets, the other
neurons one.
"""
import copy
import logging
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from matplotlib import pyplot as plt

from wbfm.tests.fixtures.reference_tracklet_project import _load_like_gui, make_reference_tracklet_project


@pytest.fixture(scope='module')
def tracklet_project(tmp_path_factory):
    return make_reference_tracklet_project(tmp_path_factory.mktemp('tracklets'))


@pytest.fixture
def annotator(tracklet_project):
    # A fresh load for every test: the annotator keeps its edits in memory
    return _load_like_gui(tracklet_project).tracklet_annotator


def _matches(annotator):
    return copy.deepcopy({k: list(v) for k, v in annotator.combined_global2tracklet_dict.items()})


def test_select_and_clear_tracklet(annotator):
    tracklet = annotator.get_tracklet_attached_at_time(5, 'neuron_003')
    annotator.set_current_tracklet(tracklet)
    assert annotator.current_tracklet_name == tracklet
    assert annotator.current_tracklet is not None

    annotator.clear_current_tracklet()
    assert annotator.current_tracklet_name is None
    assert annotator.current_tracklet is None
    assert annotator.previous_tracklet_name == tracklet


def test_tracklets_of_each_neuron(annotator):
    expected = {'neuron_001': 2, 'neuron_002': 2, 'neuron_003': 1, 'neuron_004': 1, 'neuron_005': 1, 'neuron_006': 1}
    for neuron, n in expected.items():
        annotator.current_neuron = neuron
        assert annotator.current_neuron == neuron
        tracklets, current, current_name = annotator.get_tracklets_for_neuron(neuron)
        assert len(tracklets) == n, neuron
        # Nothing selected yet
        assert current is None and current_name is None
    # A gap splits the identity: different tracklets before and after it
    assert (annotator.get_tracklet_attached_at_time(5, 'neuron_001') !=
            annotator.get_tracklet_attached_at_time(15, 'neuron_001'))
    assert annotator.get_tracklet_attached_at_time(10, 'neuron_001') is None


def test_matched_tracklet_cannot_be_added_again(annotator):
    before = _matches(annotator)
    annotator.current_neuron = 'neuron_001'
    tracklets, _, _ = annotator.get_tracklets_for_neuron('neuron_001')
    for name in tracklets:
        assert annotator.is_tracklet_already_matched(name)
        assert annotator.get_neuron_name_of_conflicting_match(name) == 'neuron_001'
        annotator.set_current_tracklet(name)
        assert not annotator.is_current_tracklet_confict_free
        assert not annotator._add_tracklet_to_neuron(name, 'neuron_001')
    assert _matches(annotator) == before


def test_remove_and_readd_restores_the_matches(annotator):
    before = _matches(annotator)
    annotator.current_neuron = 'neuron_002'
    for name in list(annotator.get_tracklets_for_neuron('neuron_002')[0]):
        assert annotator.remove_tracklet_from_neuron(name, 'neuron_002')
        assert name not in annotator.combined_global2tracklet_dict['neuron_002']
        assert not annotator.is_tracklet_already_matched(name)
        assert annotator._add_tracklet_to_neuron(name, 'neuron_002')
        assert name in annotator.combined_global2tracklet_dict['neuron_002']
    assert _matches(annotator) == before


def test_move_tracklet_to_another_neuron(annotator):
    # neuron_001's first tracklet (volumes 0-9) can go to neuron_002 once that one's own early tracklet is removed
    moved = annotator.get_tracklet_attached_at_time(5, 'neuron_001')
    freed = annotator.get_tracklet_attached_at_time(5, 'neuron_002')
    assert annotator.remove_tracklet_from_neuron(moved, 'neuron_001')

    annotator.current_neuron = 'neuron_002'
    annotator.set_current_tracklet(moved)
    # Still overlaps in time with neuron_002's own early tracklet
    assert not annotator.is_current_tracklet_confict_free

    assert annotator.remove_tracklet_from_neuron(freed, 'neuron_002')
    annotator.set_current_tracklet(moved)
    assert annotator.is_current_tracklet_confict_free
    assert annotator._add_tracklet_to_neuron(moved, 'neuron_002')
    assert annotator.get_tracklet_attached_at_time(5, 'neuron_002') == moved
    assert annotator.get_tracklet_attached_at_time(5, 'neuron_001') is None


def test_remove_all_tracklets_after_a_time(annotator):
    annotator.current_neuron = 'neuron_003'
    for t in (8, 12, 16, 20):
        annotator.set_current_tracklet(annotator.get_tracklet_attached_at_time(t, 'neuron_003'))
        assert annotator.split_current_tracklet(t, verbose=0)
        assert annotator.save_current_tracklet_to_current_neuron()
    other_matches = {neuron: names for neuron, names in _matches(annotator).items() if neuron != 'neuron_003'}

    def start_times():
        table = annotator.df_tracklet_obj.df_tracklets_zxy
        return sorted(table[name]['z'].first_valid_index() for name in _matches(annotator)['neuron_003'])

    assert start_times() == [0, 8, 12, 16, 20]
    assert len(annotator.remove_all_tracklets_after_time(8)) == 3
    assert start_times() == [0, 8]
    assert {neuron: names for neuron, names in _matches(annotator).items() if neuron != 'neuron_003'} == other_matches


def test_remove_time_conflicts_without_conflicts(annotator):
    annotator.current_neuron = 'neuron_003'
    annotator.set_current_tracklet(annotator.get_tracklet_attached_at_time(5, 'neuron_003'))
    annotator.remove_tracklet_from_all_matches()
    before = _matches(annotator)
    assert annotator.remove_tracklets_with_time_conflicts() == []
    assert _matches(annotator) == before


def test_attaching_a_mask_updates_the_plot_once(annotator):
    from wbfm.gui.utils.napari_trace_explorer import NapariTraceExplorer

    tracklet = annotator.get_tracklet_attached_at_time(5, 'neuron_003')
    table = annotator.df_tracklet_obj.df_tracklets_zxy
    before = table[tracklet].copy()
    mask = int(before['raw_segmentation_id'][5])
    update_plot = Mock()
    annotator.segmentation_callbacks, annotator.tracklet_callbacks = [], [update_plot]
    gui = SimpleNamespace(dat=SimpleNamespace(tracklet_annotator=annotator), logger=logging.getLogger(__name__),
                          modify_current_tracklet=update_plot, set_segmentation_layer_invisible=Mock())

    annotator.set_current_tracklet(tracklet)
    annotator.append_segmentation_to_list(5, mask)
    assert annotator.delete_current_segmentation_from_tracklet()
    assert annotator.df_tracklet_obj.df_tracklets_zxy[tracklet].loc[5].isna().all()

    annotator.append_segmentation_to_list(5, mask)
    NapariTraceExplorer.save_segmentation_to_tracklet(gui)
    update_plot.assert_called_once()
    after = annotator.df_tracklet_obj.df_tracklets_zxy[tracklet]
    assert after['raw_segmentation_id'].tolist() == before['raw_segmentation_id'].tolist()


@pytest.mark.parametrize('correction', ['split', 'delete mask', 'attach mask'])
def test_corrections_without_new_matches_are_saved(tmp_path, correction):
    project = make_reference_tracklet_project(tmp_path)
    annotator = _load_like_gui(project).tracklet_annotator
    annotator.segmentation_callbacks, annotator.tracklet_callbacks = [], []  # Only filled by the GUI
    assert annotator.save_manual_matches_to_disk() is None  # Nothing to save yet

    tracklet = annotator.get_tracklet_attached_at_time(5, 'neuron_003')
    mask = int(annotator.df_tracklet_obj.df_tracklets_zxy[tracklet]['raw_segmentation_id'][5])
    annotator.set_current_tracklet(tracklet)
    if correction == 'split':
        assert annotator.split_current_tracklet(5, verbose=0)
    else:
        annotator.append_segmentation_to_list(5, mask)
        assert annotator.delete_current_segmentation_from_tracklet()
    if correction == 'attach mask':
        annotator._tracklets_updated = False
        annotator.append_segmentation_to_list(5, mask)
        assert annotator.attach_current_segmentation_to_current_tracklet()

    assert annotator.save_manual_matches_to_disk()
    expected = annotator.df_tracklet_obj.df_tracklets_zxy
    reopened = _load_like_gui(project).df_all_tracklets
    assert list(reopened.columns) == list(expected.columns)
    np.testing.assert_array_equal(reopened.to_numpy(dtype=float), expected.to_numpy(dtype=float))


def test_complete_gui(tracklet_project, monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    from PyQt5.QtWidgets import QApplication
    from wbfm.gui.utils import napari_trace_explorer as gui

    monkeypatch.setattr(gui, 'show_project_sanity_problems', Mock())
    app = QApplication.instance() or QApplication([])
    ui, viewer = gui.napari_trace_explorer(_load_like_gui(tracklet_project), app=app, load_tracklets=True)
    try:
        ui.changeTraceTrackletDropdown.setCurrentText('tracklets')
        for neuron, num_tracklets in (('neuron_003', 1), ('neuron_001', 2), ('neuron_003', 1)):
            ui.changeNeuronDropdown.setCurrentText(neuron)
            ui.update_trace_or_tracklet_subplot()
            assert set(ui.static_ax.lines) == {*ui.tracklet_lines.values(), ui.time_line}
            assert len(ui.tracklet_lines) == num_tracklets
        assert ui.time_line.get_animated()  # Can be moved without drawing the plot, which is slow

        # One mask is highlighted after a ctrl-click, until the time changes
        ui.raw_seg_layer.show_selected_label = True
        for ndisplay in (2, 3):
            viewer.dims.ndisplay = ndisplay
            assert ui.raw_seg_layer.show_selected_label
        ui.zoom_next()
        assert not ui.raw_seg_layer.show_selected_label
        assert ui.time_line.get_xdata()[0] == viewer.dims.current_step[0]

        # The key for the layer always works the first time, also if it was hidden while it was selected
        for _ in range(2):
            ui.set_segmentation_layer_invisible()
            ui.toggle_raw_segmentation_layer()
            assert ui.raw_seg_layer.visible and viewer.layers.selection.active is ui.raw_seg_layer
        ui.toggle_raw_segmentation_layer()
        assert not ui.raw_seg_layer.visible

        # In 2D, the plane of the neuron is shown, also with a selected tracklet
        viewer.dims.ndisplay = 2
        for select in (lambda: None, ui.change_tracklet_to_currently_attached_tracklet):
            select()
            viewer.dims.set_current_step(1, 0)
            ui.zoom_next()
            z = ui.final_track_layer.data[ui.t, 1]
            assert z > 1 and abs(viewer.dims.point[1] - z) <= .5
        assert ui.zoom_opt['layer_name'] != 'final_track'
        ui.clear_current_tracklet()
        viewer.dims.ndisplay = 3

        # The traces of the other neurons are calculated while the user does nothing
        ui.changeTraceTrackletDropdown.setCurrentText('traces')
        def calculated_traces():
            return ui._calculated_traces[tuple(ui.get_trace_opt().items())]
        ui._idle_timer.start(300)
        ui.zoom_next()
        assert ui._idle_timer.remainingTime() > 300  # Waits longer after a time step
        assert len(calculated_traces()) < len(ui.dat.neuron_names)
        start = time.time()
        while ui._idle_timer.isActive() and time.time() - start < 30:
            app.processEvents()
        assert set(calculated_traces()) == set(ui.dat.neuron_names)
        assert not ui._idle_timer.isActive()
        ui.add_layer_colored_by_correlation_to_current_neuron()
        layer = viewer.layers[f'correlation_to_neuron_003_at_t_{ui.t}']
        assert np.allclose(layer.get_color(3), plt.cm.RdBu(1.), atol=.01)  # With itself: blue
    finally:
        ui.close()
        viewer.window._qt_window.deleteLater()
