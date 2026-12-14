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


def _planned_jobs(targets, snakefile='pipeline.smk'):
    import snakemake
    messages = []
    assert snakemake.snakemake(snakefile, targets=targets, cores=1, dryrun=True, log_handler=[messages.append])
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


def _record_first_run(sp, producer, output, zip_masks=True, snakefile='pipeline.smk'):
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
    assert snakemake.snakemake(snakefile, targets=targets, allowed_rules=rules, forcerun=rules, cores=1,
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


def _old_snakefile(old_text, new_text):
    """A copy of the shipped pipeline.smk with an older version of some text, as an older project would have recorded"""
    shipped = Path('pipeline.smk').read_text()
    assert new_text in shipped
    Path('pipeline_old.smk').write_text(shipped.replace(new_text, old_text))
    return 'pipeline_old.smk'


@pytest.mark.parametrize('change', ['segmentation_code', 'preprocessing_code', 'edited_config'])
def test_changed_segmentation_or_preprocessing_is_not_rerun(workflow_project, change):
    """
    Keeping build_frame_objects also keeps the segmentation and preprocessing jobs that make its inputs; if Snakemake
    would re-run one of them (e.g. its rule code is older, or the project config was edited), it would first delete the
    finished masks (and need the raw data). Then use the alternative rule as before, which doesn't depend on the
    segmentation
    """
    pytest.importorskip('snakemake')
    sp = workflow_project
    output = sp.project_dir / '2-training_data/raw/frame_dat.pickle'
    if change == 'segmentation_code':
        # As recorded by an older pipeline.smk (e.g. 089c0f2a), before segmentation used the allocated threads
        snakefile = _old_snakefile('_run_helper("1-segment_video", str(input.cfg))',
                                   '_run_helper("1-segment_video", str(input.cfg), cpu_limit=threads)')
    elif change == 'preprocessing_code':
        snakefile = _old_snakefile('        _run_helper("0b-preprocess_working_copy_of_data", str(input.cfg))\n',
                                   '        try:\n'
                                   '            shell("ml p7zip")  # Needed on the cluster as of May 2025\n'
                                   '        except:\n'
                                   '            # Then we are running locally, so ignore\n'
                                   '            pass\n'
                                   '        _run_helper("0b-preprocess_working_copy_of_data", str(input.cfg))\n')
    else:
        snakefile = 'pipeline.smk'
    _record_first_run(sp, 'build_frame_objects', output, snakefile=snakefile)
    if change == 'edited_config':
        with open(sp.project_config_fname, 'a') as f:
            f.write('\n# edited after the first run\n')
        later = time.time() + 60
        os.utime(sp.project_config_fname, (later, later))
    else:
        # Same as a first run with the shipped rules
        assert _planned_jobs([str(output)], snakefile=snakefile) == []
    assert _planned_jobs([str(output)]) == ['alt_build_frame_objects']


def _write_raw_data_config(behavior_dir, ventral='left'):
    from wbfm.utils.general.utils_hardcoded import default_raw_data_config
    YAML().dump(dict(default_raw_data_config(), ventral=ventral), behavior_dir / 'raw_data_config.yaml')


def _record_behavior(behavior_dir, rules, finished, snakefile='pipeline.smk'):
    """Writes the finished behavior outputs, and records the given rules as Snakemake would (touch mode)"""
    import snakemake
    for fname in FINISHED_BEHAVIOR_OUTPUTS:
        (behavior_dir / fname).write_text('finished')
        os.utime(behavior_dir / fname, (finished, finished))
    outputs = {'invert_curvature_sign': 'skeleton_spline_K__equi_dist_segment_2D_smoothed_signed.csv',
               'hilbert_transform_on_kymogram': 'hilbert_inst_amplitude.csv'}
    targets = [str(behavior_dir / outputs[r]) for r in rules]
    assert snakemake.snakemake(snakefile, targets=targets, allowed_rules=rules, forcerun=rules, cores=1, touch=True,
                               no_hooks=True)


@pytest.mark.parametrize('upstream_changed', [False, True])
def test_finished_behavior_without_raw_data_config(workflow_project, upstream_changed):
    """
    Older projects only had the raw data config (e.g. ventral: left) next to the raw data, so it can be deleted with it.
    Then the finished signed curvature must not be re-made with the placeholder ventral: NOTFOUND (and neither the steps
    after it), even if its input is newer
    """
    pytest.importorskip('snakemake')
    from snakemake.persistence import Persistence
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    sp = workflow_project
    behavior_dir = Path(ModularProjectConfig(str(sp.project_config_fname)).get_behavior_config().absolute_subfolder)
    finished = time.time() - 3600
    os.utime(sp.project_config_fname, (finished - 60, finished - 60))
    _write_raw_data_config(behavior_dir)
    _record_behavior(behavior_dir, ['invert_curvature_sign', 'hilbert_transform_on_kymogram'], finished)
    signed = behavior_dir / 'skeleton_spline_K__equi_dist_segment_2D_smoothed_signed.csv'
    assert Persistence().params(str(signed)) == ["'left'"]
    assert _planned_jobs(['behavior']) == []

    (behavior_dir / 'raw_data_config.yaml').unlink()
    if upstream_changed:
        (behavior_dir / 'skeleton_spline_K__equi_dist_segment_2D_smoothed.csv').write_text('changed')
    assert _planned_jobs(['behavior']) == []


def test_missing_behavior_output_without_raw_data_config_fails(workflow_project):
    """Without its config, a missing signed curvature can't be made: Snakemake fails instead of using a placeholder"""
    pytest.importorskip('snakemake')
    import snakemake
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    sp = workflow_project
    behavior_dir = Path(ModularProjectConfig(str(sp.project_config_fname)).get_behavior_config().absolute_subfolder)
    for fname in FINISHED_BEHAVIOR_OUTPUTS:
        (behavior_dir / fname).write_text('finished')
    signed = 'skeleton_spline_K__equi_dist_segment_2D_smoothed_signed.csv'
    (behavior_dir / signed).unlink()
    messages = []
    assert not snakemake.snakemake('pipeline.smk', targets=[str(behavior_dir / signed)], cores=1, dryrun=True,
                                   log_handler=[messages.append])
    assert not [m for m in messages if m['level'] == 'job_info']


def test_finished_hilbert_keeps_recorded_input_set(workflow_project):
    """
    Projects finished with an older pipeline.smk recorded the behavior folder as an input of the Hilbert transform: it
    stays in the input set (a change would re-run it), but files written to the folder later don't re-run it either
    """
    pytest.importorskip('snakemake')
    from snakemake.persistence import Persistence
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    sp = workflow_project
    behavior_dir = Path(ModularProjectConfig(str(sp.project_config_fname)).get_behavior_config().absolute_subfolder)
    finished = time.time() - 3600
    old_snakefile = _old_snakefile('output_path = f"{output_behavior_dir}/",',
                                   'output_path = ancient(f"{output_behavior_dir}/"),')
    _write_raw_data_config(behavior_dir)
    _record_behavior(behavior_dir, ['hilbert_transform_on_kymogram'], finished, snakefile=old_snakefile)
    recorded = Persistence().input(str(behavior_dir / 'hilbert_inst_amplitude.csv'))
    assert os.path.normpath(str(behavior_dir)) in recorded
    (behavior_dir / 'notes.txt').write_text('written after the behavior pipeline')
    assert _planned_jobs([str(behavior_dir / 'hilbert_inst_amplitude.csv')]) == []
