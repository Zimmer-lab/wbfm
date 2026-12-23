"""
The tracklet annotator behind the GUI's correction mode: selecting, matching, removing and adding tracklets.

Uses the synthetic reference-segmentation project of wbfm.tests.fixtures.reference_tracklet_project: masks are static,
and neuron_001 (left out at volumes 10-11) and neuron_002 (left out at 20-24) each have two tracklets, the other
neurons one.
"""
import copy

import numpy as np
import pytest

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
