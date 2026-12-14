"""Dry runs of the shipped pipeline.smk on finished projects: nothing should be re-run"""
import os
import time
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from wbfm.tests.fixtures.synthetic_project import make_synthetic_project

# The non-temporary outputs of the behavior rules that the 'behavior' target needs (all others are temporary)
FINISHED_BEHAVIOR_OUTPUTS = [
    'beh_annotation.csv', 'behavioral_summary_figure.pdf', 'hilbert_inst_amplitude.csv', 'hilbert_inst_freq.csv',
    'hilbert_inst_phase.csv', 'hilbert_regenerated_carrier.csv', 'principal_components.csv', 'raw_stack_dlc.csv',
    'raw_stack_dlc.h5', 'raw_worm_speed.csv', 'signed_worm_speed.csv', 'skeleton_corrected_head_coords.csv',
    'skeleton_corrected_tail_coords.csv', 'skeleton_skeleton_X_coords.csv', 'skeleton_skeleton_Y_coords.csv',
    'skeleton_spline_K.csv', 'skeleton_spline_K__equi_dist_segment_2D_smoothed.csv',
    'skeleton_spline_K__equi_dist_segment_2D_smoothed_signed.csv', 'skeleton_spline_K_equi_dist_segment.csv',
    'skeleton_spline_X_coords.csv', 'skeleton_spline_X_coords_equi_dist_segment.csv', 'skeleton_spline_Y_coords.csv',
    'skeleton_spline_Y_coords_equi_dist_segment.csv', 'turns_annotation.csv',
]


@pytest.fixture
def workflow_project(tmp_path, monkeypatch):
    from wbfm.utils.general import utils_hardcoded
    sp = make_synthetic_project(tmp_path, num_frames=8)
    monkeypatch.chdir(sp.project_dir / 'snakemake')
    defaults = Path(utils_hardcoded.__file__).parents[1] / 'projects' / 'wbfm_config.yaml'
    monkeypatch.setattr(utils_hardcoded, 'load_hardcoded_neural_network_paths', lambda: YAML().load(defaults))
    return sp


def _planned_jobs(targets):
    import snakemake
    messages = []
    assert snakemake.snakemake('pipeline.smk', targets=targets, cores=1, dryrun=True, log_handler=[messages.append])
    return [m['name'] for m in messages if m['level'] == 'job_info']


def test_finished_behavior_without_raw_data(workflow_project):
    """The raw data of a finished project may be deleted; the behavior outputs are in the project"""
    pytest.importorskip('snakemake')
    from wbfm.utils.external.custom_errors import NoBehaviorDataError
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    sp = workflow_project
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    with pytest.raises(NoBehaviorDataError):
        cfg.get_folders_for_behavior_pipeline()
    behavior_dir = Path(cfg.get_behavior_config().absolute_subfolder)
    finished = time.time() - 3600
    os.utime(sp.project_config_fname, (finished - 60, finished - 60))
    for fname in FINISHED_BEHAVIOR_OUTPUTS:
        (behavior_dir / fname).write_text('finished')
        os.utime(behavior_dir / fname, (finished, finished))
    # Any later file in the behavior folder changes its modification time
    (behavior_dir / 'notes.txt').write_text('written after the behavior pipeline')
    assert _planned_jobs(['behavior']) == []


def _record_first_run(sp, producer, output, zip_masks=True):
    """Records the rules of a first run as Snakemake would, without running the steps: touch mode records the real rule
    code and inputs (it only touches existing outputs)"""
    import pickle
    import snakemake
    from wbfm.utils.external.utils_zarr import zip_raw_data_zarr
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    seg = ModularProjectConfig(str(sp.project_config_fname)).get_segmentation_config()
    targets = [str(output)]
    rules = [producer]
    if zip_masks:
        targets.append(str(zip_raw_data_zarr(seg.resolve_relative_path_from_config('output_masks'), verbose=0)))
        rules += ['preprocessing', 'segmentation']
    (sp.project_dir / 'dat/bounding_boxes.pickle').write_bytes(pickle.dumps(None))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b'finished')
    assert snakemake.snakemake('pipeline.smk', targets=targets, allowed_rules=rules, forcerun=rules, cores=1,
                               touch=True, no_hooks=True)


@pytest.mark.parametrize('rule, alt_rule, output', [
    ('build_frame_objects', 'alt_build_frame_objects', '2-training_data/raw/frame_dat.pickle'),
    ('barlow_embedding', 'alt_barlow_embedding', '3-tracking/barlow_tracker/worm_tracker_barlow.pickle'),
])
@pytest.mark.parametrize('made_by_alt', [False, True])
@pytest.mark.parametrize('touch_config', [False, True])
def test_finished_output_keeps_recorded_rule(workflow_project, rule, alt_rule, output, made_by_alt, touch_config):
    """
    The first run of a new project makes the bounding boxes, masks and e.g. the frames with preprocessing, segmentation
    and build_frame_objects, because nothing exists yet. Then the alternative rules are preferred; switching would change
    the recorded code or input set, and re-run the frames (and segmentation) and all later steps
    """
    pytest.importorskip('snakemake')
    from snakemake.persistence import Persistence
    sp = workflow_project
    output = sp.project_dir / output
    producer = alt_rule if made_by_alt else rule
    _record_first_run(sp, producer, output)
    assert Persistence().rule(str(output)) == producer
    if touch_config:
        # E.g. rewritten with the same content: Snakemake compares the checksum of a small input
        later = time.time() + 60
        os.utime(sp.project_config_fname, (later, later))
    assert _planned_jobs([str(output)]) == []


def test_unzipped_masks_never_rerun_segmentation(workflow_project):
    """Old projects may have only the (finished) masks.zarr folder, which no rule makes: build_frame_objects can't be
    kept, because its masks would then need segmentation"""
    pytest.importorskip('snakemake')
    sp = workflow_project
    output = sp.project_dir / '2-training_data/raw/frame_dat.pickle'
    _record_first_run(sp, 'build_frame_objects', output, zip_masks=False)
    assert _planned_jobs([str(output)]) == ['alt_build_frame_objects']
