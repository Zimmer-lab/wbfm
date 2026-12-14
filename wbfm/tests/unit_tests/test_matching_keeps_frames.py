"""Pairwise matching (step 2b) and postprocessing (2c) must not re-save frame_dat.pickle unless matching changed it.

Re-saving it while tracking (step 3) reads it is a race, and makes Snakemake see a newer input of tracking.
"""
import os
import pickle
from types import SimpleNamespace

import pytest

from wbfm.utils.neuron_matching.class_frame_pair import FramePairOptions
from wbfm.utils.tracklets.tracklet_pipeline import matching_changes_frames, _save_matches_and_frames


@pytest.mark.parametrize("affine, new_keypoints, expected", [
    (False, False, False), (True, False, False), (False, True, False), (True, True, True)])
def test_matching_changes_frames(affine, new_keypoints, expected):
    opt = FramePairOptions(add_affine_to_candidates=affine, affine_generate_additional_keypoints=new_keypoints)
    assert matching_changes_frames(opt) is expected


def test_default_options_do_not_change_frames():
    assert not matching_changes_frames(FramePairOptions())


class _Pair:
    def prep_for_pickle(self):
        pass


def test_save_without_frames_keeps_frame_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = tmp_path / '2-training_data' / 'raw'
    raw.mkdir(parents=True)
    frame_file = raw / 'frame_dat.pickle'
    frame_file.write_bytes(pickle.dumps({'frames': 'from step 2a'}))
    os.utime(frame_file, (1, 1))
    written = {}

    def pickle_data_in_local_project(data, fname, **kwargs):
        written[fname] = data
        with open(fname, 'wb') as f:
            pickle.dump(data, f)

    cfg = SimpleNamespace(pickle_data_in_local_project=pickle_data_in_local_project, logger=None)
    _save_matches_and_frames(None, {(0, 1): _Pair()}, cfg)

    assert list(written) == [os.path.join('2-training_data', 'raw', 'match_dat.pickle')]
    assert frame_file.stat().st_mtime == 1
    assert pickle.loads(frame_file.read_bytes()) == {'frames': 'from step 2a'}
