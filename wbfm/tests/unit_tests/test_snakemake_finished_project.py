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


# The rules that make the behavior outputs from the (smoothed) curvature
BEHAVIOR_RULES_AFTER_CURVATURE = ['invert_curvature_sign', 'annotate_behaviour', 'annotate_turns',
                                  'calculate_parameters', 'save_signed_speed', 'make_behaviour_figure',
                                  'hilbert_transform_on_kymogram']


def _record_behavior(behavior_dir, rules, finished, snakefile='pipeline.smk'):
    """Writes the finished behavior outputs, and records the given rules as Snakemake would (touch mode)"""
    import snakemake
    for fname in FINISHED_BEHAVIOR_OUTPUTS:
        (behavior_dir / fname).write_text('finished')
        os.utime(behavior_dir / fname, (finished, finished))
    assert snakemake.snakemake(snakefile, targets=rules, allowed_rules=rules, forcerun=rules, cores=1, touch=True,
                               no_hooks=True)


@pytest.fixture(params=['default', 'barlow_tracklets', 'non_equidistant_kymograph'])
def finished_behavior(workflow_project, request):
    """Record a complete run with a known ventral side, including the figure's dependencies."""
    pytest.importorskip('snakemake')
    from snakemake.persistence import Persistence
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    sp = workflow_project
    if request.param != 'default':
        template = Path(__file__).parents[2] / 'alternative_project_defaults' / request.param / 'pipeline.smk'
        Path('pipeline.smk').write_text(template.read_text())
    behavior_dir = Path(ModularProjectConfig(str(sp.project_config_fname)).get_behavior_config().absolute_subfolder)
    finished = time.time() - 3600
    os.utime(sp.project_config_fname, (finished - 60, finished - 60))
    _write_raw_data_config(behavior_dir)
    signed = behavior_dir / 'skeleton_spline_K__equi_dist_segment_2D_smoothed_signed.csv'
    if request.param == 'non_equidistant_kymograph':
        signed = behavior_dir / 'skeleton_spline_K_signed.csv'
        signed.write_text('finished')
    _record_behavior(behavior_dir, BEHAVIOR_RULES_AFTER_CURVATURE, finished)
    assert Persistence().params(str(signed)) == ["'left'"]
    assert _planned_jobs(['behavior']) == []
    return signed


@pytest.mark.parametrize('upstream_changed', [False, True])
def test_finished_behavior_without_raw_data_config(finished_behavior, upstream_changed):
    """A missing config must preserve finished signed curvature, even if its input is newer."""
    signed = finished_behavior
    (signed.parent / 'raw_data_config.yaml').unlink()
    if upstream_changed:
        signed.with_name(signed.name.replace('_signed.csv', '.csv')).write_text('changed')
    assert _planned_jobs(['behavior']) == []


@pytest.mark.parametrize('ventral', [None, 'invalid'])
def test_invalid_ventral_keeps_finished_curvature(finished_behavior, ventral):
    """A blank YAML value loads as None. Neither it nor an unknown side may trigger inversion."""
    _write_raw_data_config(finished_behavior.parent, ventral)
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


def test_changed_ventral_without_raw_data_fails_before_deleting(finished_behavior):
    """Plan all dependents, then reject the run before changing any output when stage positions are missing."""
    import snakemake
    behavior_dir = finished_behavior.parent
    _write_raw_data_config(behavior_dir, ventral='right')
    assert set(_planned_jobs(['behavior'])) == set(BEHAVIOR_RULES_AFTER_CURVATURE + ['behavior'])

    messages = []
    assert not snakemake.snakemake('pipeline.smk', targets=['behavior'], cores=1, log_handler=[messages.append])
    assert any('raw behavior data' in str(m) and 'raw_worm_speed.csv' in str(m)
               and 'behavioral_summary_figure.pdf' in str(m) for m in messages)
    assert finished_behavior.read_text() == 'finished'
    for fname in FINISHED_BEHAVIOR_OUTPUTS:
        assert (behavior_dir / fname).read_text() == 'finished', fname


@pytest.mark.parametrize('stage_positions', [None, 'recording-TablePosRecord.txt', 'recordingTablePosRecord.txt'])
def test_behavior_raw_data_check_needs_stage_positions(tmp_path, stage_positions):
    """The raw data folder can exist without the stage positions, which the speed and the figure read"""
    from types import SimpleNamespace
    from wbfm.utils.projects.utils_project import check_behavior_raw_data
    raw_dir = tmp_path / 'raw'
    raw_dir.mkdir()
    if stage_positions:
        (raw_dir / stage_positions).write_text('positions')
    jobs = [SimpleNamespace(rule=SimpleNamespace(name=name), output=[f'{name}.out'])
            for name in ['calculate_parameters', 'make_behaviour_figure', 'annotate_turns']]
    if stage_positions == 'recording-TablePosRecord.txt':
        check_behavior_raw_data(str(raw_dir), jobs)
        return
    with pytest.raises(ValueError) as e:
        check_behavior_raw_data(str(raw_dir), jobs)
    assert 'make_behaviour_figure.out' in str(e.value)
    assert ('calculate_parameters.out' in str(e.value)) == (stage_positions is None)
    assert 'annotate_turns' not in str(e.value)
    # Not needed by the other jobs
    check_behavior_raw_data(str(tmp_path / 'missing'), jobs[2:])


@pytest.mark.parametrize('ventral', ['left', 'right'])
def test_changed_ventral_without_curvature_to_re_make_fails(finished_behavior, ventral):
    """
    Without the raw data and the unsigned curvature, the signed curvature can't be re-made, and Snakemake would silently
    keep the one made with the other ventral side. The behavior targets fail instead; nothing is changed
    """
    import snakemake
    behavior_dir = finished_behavior.parent
    for fname in ['skeleton_spline_K__equi_dist_segment_2D_smoothed.csv', 'skeleton_spline_X_coords.csv',
                  'skeleton_spline_K.csv']:
        (behavior_dir / fname).unlink(missing_ok=True)
    _write_raw_data_config(behavior_dir, ventral=ventral)
    if ventral == 'left':
        # As recorded
        assert _planned_jobs(['behavior']) == []
        return
    assert not snakemake.snakemake('pipeline.smk', targets=['behavior'], cores=1, dryrun=True)
    # Also a real run that only uses it, e.g. for one output
    hilbert = str(behavior_dir / 'hilbert_inst_amplitude.csv')
    assert not snakemake.snakemake('pipeline.smk', targets=[hilbert], cores=1)
    assert finished_behavior.read_text() == 'finished'
    for fname in FINISHED_BEHAVIOR_OUTPUTS:
        if (behavior_dir / fname).exists():
            assert (behavior_dir / fname).read_text() == 'finished', fname


def test_reference_segmentation_kept_without_bounding_box_record(workflow_project):
    """
    Reference projects keep the recorded segmentation rule as before, even if the bounding boxes have no record (e.g.
    made outside Snakemake): a switch to alt_segmentation would delete the masks and the automatic tracks
    """
    import pickle
    import pandas as pd
    snakemake = pytest.importorskip('snakemake')
    from snakemake.persistence import Persistence
    from wbfm.utils.external.utils_zarr import zip_raw_data_zarr
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    sp = workflow_project
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    seg = cfg.get_segmentation_config()
    seg.config.update(segmentation_type='reference_propagation',
                      reference_segmentation_params=dict(segment_volumes=None, write_identity_tracks=True))
    seg.update_self_on_disk()
    archive = str(zip_raw_data_zarr(seg.resolve_relative_path_from_config('output_masks'), verbose=0))
    boxes = sp.project_dir / 'dat/bounding_boxes.pickle'
    boxes.write_bytes(pickle.dumps(None))
    # The synthetic project already has the automatic tracks. Supply the other two identity outputs.
    pd.DataFrame().to_pickle(sp.project_dir / '2-training_data/all_tracklets.pickle')
    (sp.project_dir / '3-tracking/global2tracklet.pickle').write_bytes(pickle.dumps({}))
    assert snakemake.snakemake('pipeline.smk', targets=[archive], allowed_rules=['segmentation'],
                               forcerun=['segmentation'], cores=1, touch=True, no_hooks=True)
    tracks = cfg.get_tracking_config().resolve_relative_path_from_config('final_3d_tracks_df')
    records = Persistence()
    assert records.rule(archive) == records.rule(tracks) == 'segmentation'
    assert str(boxes) in records.input(archive) and records.rule(str(boxes)) is None
    assert _planned_jobs([archive]) == []
    assert _planned_jobs(['traces']) == ['extract_full_traces', 'traces']


def test_recorded_params_of_older_segmentation_rule(workflow_project):
    """An older segmentation rule may have had params: Snakemake would re-run it, so the frames use the alt_ rule"""
    pytest.importorskip('snakemake')
    from snakemake.persistence import Persistence
    sp = workflow_project
    output = sp.project_dir / '2-training_data/raw/frame_dat.pickle'
    snakefile = _old_snakefile('    rule segmentation:\n        params: model="old_model"\n',
                               '    rule segmentation:\n')
    _record_first_run(sp, 'build_frame_objects', output, snakefile=snakefile)
    assert Persistence().params(str(sp.project_dir / '1-segmentation/masks.zarr.zip')) == ["'old_model'"]
    assert _planned_jobs([str(output)]) == ['alt_build_frame_objects']


def test_recorded_duplicate_input_of_older_segmentation_rule(workflow_project):
    """Snakemake compares the sorted list of inputs, so e.g. an input listed twice by an older rule is a change"""
    pytest.importorskip('snakemake')
    sp = workflow_project
    output = sp.project_dir / '2-training_data/raw/frame_dat.pickle'
    new_text = ('            cfg=project_cfg_fname,\n'
                '            files=os.path.join(project_dir, "dat/bounding_boxes.pickle")\n')
    snakefile = _old_snakefile(new_text.replace('files=', 'cfg_again=project_cfg_fname,\n            files='), new_text)
    _record_first_run(sp, 'build_frame_objects', output, snakefile=snakefile)
    assert _planned_jobs([str(output)]) == ['alt_build_frame_objects']


@pytest.mark.parametrize('rule, alt_rule, output', [
    ('build_frame_objects', 'alt_build_frame_objects', '2-training_data/raw/frame_dat.pickle'),
    ('barlow_embedding', 'alt_barlow_embedding', '3-tracking/barlow_tracker/worm_tracker_barlow.pickle'),
])
def test_forced_alt_rule_of_kept_producer_is_refused(workflow_project, rule, alt_rule, output):
    """
    If the records keep e.g. build_frame_objects, the later steps use it: a forced restart from alt_build_frame_objects
    (RUNME.sh -R) would not re-run them, so the run fails before anything is written
    """
    pytest.importorskip('snakemake')
    import snakemake
    sp = workflow_project
    output = sp.project_dir / output
    _record_first_run(sp, rule, output)
    assert _planned_jobs([str(output)]) == []
    messages = []
    assert not snakemake.snakemake('pipeline.smk', targets=[str(output)], forcerun=[alt_rule], cores=1,
                                   log_handler=[messages.append])
    assert any(f'-R {rule}' in str(m) for m in messages)
    assert output.read_bytes() == b'finished'
