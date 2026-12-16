"""Pairwise matching (step 2b) and postprocessing (2c) must not re-save frame_dat.pickle unless matching changed it.

Re-saving it while tracking (step 3) reads it is a race, and makes Snakemake see a newer input of tracking.
"""
import os
import pickle
from unittest.mock import Mock

import pytest

from wbfm.pipeline import tracklets
from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
from wbfm.utils.neuron_matching.class_frame_pair import FramePairOptions
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.utils.tracklets import tracklet_pipeline
from wbfm.utils.tracklets.tracklet_pipeline import matching_changes_frames


@pytest.mark.parametrize("affine, new_keypoints, expected", [
    (False, False, False), (True, False, False), (False, True, False), (True, True, True)])
def test_matching_changes_frames(affine, new_keypoints, expected):
    opt = FramePairOptions(add_affine_to_candidates=affine, affine_generate_additional_keypoints=new_keypoints)
    assert matching_changes_frames(opt) is expected


def test_default_options_do_not_change_frames():
    assert not matching_changes_frames(FramePairOptions())


class _FrameOrPair:
    def prep_for_pickle(self):
        pass


@pytest.mark.parametrize('step', ['2b', 'superglue', '2c'])
def test_matching_keeps_frame_file(tmp_path, monkeypatch, step):
    sp = make_synthetic_project(tmp_path, num_frames=2)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    training = cfg.get_training_config()
    raw = sp.project_dir / '2-training_data' / 'raw'
    raw.mkdir()
    frame_file = raw / 'frame_dat.pickle'
    frames = pickle.dumps({0: _FrameOrPair(), 1: _FrameOrPair()})
    frame_file.write_bytes(frames)
    os.utime(frame_file, (1, 1))
    match_file = raw / 'match_dat.pickle'
    pairs = {(0, 1): _FrameOrPair()}

    if step == '2b':
        monkeypatch.setattr(tracklet_pipeline, 'build_frame_pairs_using_superglue', Mock(return_value=pairs))
        tracklet_pipeline.match_all_adjacent_frames_using_config(cfg, training)
    elif step == 'superglue':
        monkeypatch.setattr(tracklets, 'build_frame_pairs_using_superglue', Mock(return_value=pairs))
        tracklets.build_frame_pairs_using_superglue_using_config(cfg)
    else:
        match_file.write_bytes(pickle.dumps(pairs))
        os.utime(match_file, (1, 1))
        training.config['postprocessing_params']['volume_percent_threshold'] = 0
        for name in ('postprocess_matches_to_tracklets', 'convert_training_dataframe_to_scalar_format',
                     'save_all_tracklets'):
            monkeypatch.setattr(tracklets, name, Mock())
        tracklets.postprocess_matches_to_tracklets_using_config(cfg, cfg.get_segmentation_config(), training, DEBUG=False)

    assert match_file.stat().st_mtime > 1
    assert frame_file.stat().st_mtime == 1
    assert frame_file.read_bytes() == frames
