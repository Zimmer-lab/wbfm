from types import SimpleNamespace

import pandas as pd
import pytest

from wbfm.utils.projects.utils_project_status import check_traces_and_segmentation_sanity


def _project(segmentation_type, n_objects, cap=300):
    config = {'segmentation_type': segmentation_type, 'postprocessing_params': {'max_number_of_objects': cap}}
    seg_cfg = SimpleNamespace(config=config)
    meta = SimpleNamespace(which_frames=[0, 1, 2], detect_neurons_from_file=lambda t: list(range(n_objects)))
    return SimpleNamespace(red_traces=pd.DataFrame({'a': [1.0]}), segmentation_metadata=meta,
                           project_config=SimpleNamespace(get_segmentation_config=lambda: seg_cfg))


@pytest.mark.parametrize('segmentation_type', ['3d', '2d'])
def test_frames_at_the_cap_are_flagged(segmentation_type):
    problems = check_traces_and_segmentation_sanity(_project(segmentation_type, 300))
    assert any('Too many objects' in p for p in problems)


def test_reference_segmentation_frames_may_exceed_the_per_run_cap():
    """The cap of reference segmentation is per run reference; a frame (both runs' masks, carried masks) may exceed it."""
    assert check_traces_and_segmentation_sanity(_project('reference_propagation', 325)) == []
    problems = check_traces_and_segmentation_sanity(_project('reference_propagation', 600))
    assert any('implausibly high' in p for p in problems)
