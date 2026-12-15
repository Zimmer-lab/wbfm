"""Snakemake runs of the shipped pipeline.smk on finished projects: nothing should be re-run"""
import os
import time
from pathlib import Path
from types import SimpleNamespace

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

STAGE_POSITIONS = 'time,X,Y\n2026-01-01 00:00:00,1,2\n2026-01-01 00:00:01,3,4\n'
COIL_MASK = 'raw_stack_AVG_background_subtracted_normalised_worm_segmented_mask_coil_segmented_mask.btf'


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


def _old_snakefile(old_text, new_text):
    """A copy of the shipped pipeline.smk with an older version of some text, as an older project would have recorded"""
    shipped = Path('pipeline.smk').read_text()
    assert new_text in shipped
    Path('pipeline_old.smk').write_text(shipped.replace(new_text, old_text))
    return 'pipeline_old.smk'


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


def test_missing_ventral_blocks_partial_curvature_refresh(finished_behavior):
    """A forced upstream job can survive pruning of the inversion rule."""
    import snakemake
    behavior_dir = finished_behavior.parent
    (behavior_dir / 'raw_data_config.yaml').unlink()
    upstream = 'process_skeleton_curvature'
    if finished_behavior.name == 'skeleton_spline_K_signed.csv':
        upstream = 'create_centerline'
        (behavior_dir / COIL_MASK).touch()
    (behavior_dir.parent / '4-traces/green_traces.h5').touch()
    (behavior_dir.parent / 'visualization/heatmap_with_behavior.mp4').touch()
    for target in ['behavior', 'traces_and_behavior']:
        for dryrun in [True, False]:
            messages = []
            assert not snakemake.snakemake('pipeline.smk', targets=[target], cores=1, dryrun=dryrun,
                                           allowed_rules=BEHAVIOR_RULES_AFTER_CURVATURE + [target, upstream],
                                           forcerun=[upstream], log_handler=[messages.append])
            assert any('ventral' in str(m) and upstream in str(m) and 'invert_curvature_sign' in str(m)
                       for m in messages)
            assert not any(m['level'] == 'job_info' for m in messages)
    assert finished_behavior.with_name(finished_behavior.name.replace('_signed.csv', '.csv')).read_text() == 'finished'
    # Requesting only the unsigned output is still allowed.
    assert snakemake.snakemake('pipeline.smk', targets=[upstream], forcerun=[upstream], dryrun=True, cores=1)


@pytest.mark.parametrize('target', ['hilbert_transform_on_kymogram', 'behavior'])
def test_missing_ventral_blocks_restarts_at_curvature_ancestors(finished_behavior, target):
    """-R can schedule an ancestor even when the missing ventral input prunes the path to the target."""
    import snakemake
    behavior_dir = finished_behavior.parent
    (behavior_dir / 'raw_data_config.yaml').unlink()
    if target == 'behavior':
        upstream = 'dlc_analyze_videos'
        (behavior_dir / 'raw_stack.avi').touch()
    elif finished_behavior.name == 'skeleton_spline_K_signed.csv':
        upstream = 'create_centerline'
        (behavior_dir / COIL_MASK).touch()
    else:
        upstream = 'process_skeleton_curvature'
    for dryrun in [True, False]:
        messages = []
        assert not snakemake.snakemake('pipeline.smk', targets=[target], forcerun=[upstream], cores=1,
                                       dryrun=dryrun, log_handler=[messages.append])
        assert any('ventral' in str(m) and upstream in str(m) and 'invert_curvature_sign' in str(m)
                   for m in messages)
        assert not any(m['level'] == 'job_info' for m in messages)
    assert snakemake.snakemake('pipeline.smk', targets=[upstream], forcerun=[upstream], dryrun=True, cores=1)


def _assert_blocked_before_start(*expected, **options):
    import snakemake
    for dryrun in [True, False]:
        messages = []
        assert not snakemake.snakemake('pipeline.smk', cores=1, dryrun=dryrun, log_handler=[messages.append],
                                       **options)
        assert any(all(part in m.get('msg', '') for part in expected) for m in messages)
        assert not any(m['level'] == 'job_info' for m in messages)


@pytest.mark.parametrize('also_force_inversion', [False, True])
def test_disconnected_behavior_restart_with_unchanged_ventral(finished_behavior, also_force_inversion):
    """A retained AVI allows restarting DLC, but without the mask its results cannot reach inversion."""
    (finished_behavior.parent / 'raw_stack.avi').touch()
    restart = ['dlc_analyze_videos']
    if also_force_inversion:
        # Inversion can run independently from the old unsigned curvature.
        restart.append('invert_curvature_sign')
    _assert_blocked_before_start('dlc_analyze_videos', 'invert_curvature_sign', targets=['behavior'], forcerun=restart)
    assert (finished_behavior.parent / 'raw_stack_dlc.csv').read_text() == 'finished'
    assert _planned_jobs(['dlc_analyze_videos']) == ['dlc_analyze_videos']


def test_forced_hilbert_must_depend_on_scheduled_inversion(finished_behavior):
    """RUNME.sh -s hilbert_transform_on_kymogram -f -R invert_curvature_sign schedules independent jobs."""
    _write_raw_data_config(finished_behavior.parent, ventral='right')
    hilbert = 'hilbert_transform_on_kymogram'
    inversion = 'invert_curvature_sign'
    _assert_blocked_before_start(inversion, hilbert, targets=[hilbert], allowed_rules=[hilbert],
                                 forcetargets=True, forcerun=[inversion])
    assert finished_behavior.read_text() == 'finished'


def test_forced_figure_must_follow_restarted_annotations(finished_behavior):
    """Even a direct dependency is insufficient if the figure would reuse the old signed speed."""
    import snakemake
    (finished_behavior.parent / 'stage-TablePosRecord.txt').write_text(STAGE_POSITIONS)
    figure, annotation = 'make_behaviour_figure', 'annotate_behaviour'
    options = dict(targets=[figure], forcetargets=True, forcerun=[annotation])
    for allowed in [[figure], [figure, annotation]]:
        _assert_blocked_before_start(annotation, 'save_signed_speed', figure, allowed_rules=allowed, **options)
    assert snakemake.snakemake('pipeline.smk', **options, cores=1, dryrun=True,
                               allowed_rules=[figure, annotation, 'save_signed_speed'])


def test_dlc_restart_must_also_refresh_coil_mask(finished_behavior):
    """The direct DLC-to-centerline edge cannot replace the path via SAM2 and the coil mask."""
    behavior_dir = finished_behavior.parent
    (behavior_dir / 'raw_stack.avi').touch()
    (behavior_dir / COIL_MASK).touch()
    _assert_blocked_before_start('dlc_analyze_videos', 'binarize_coil', targets=['behavior'],
                                 forcerun=['dlc_analyze_videos'])
    assert (behavior_dir / 'raw_stack_dlc.csv').read_text() == 'finished'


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
    from wbfm.utils.projects.utils_project import check_behavior_raw_data
    raw_dir = tmp_path / 'raw'
    raw_dir.mkdir()
    if stage_positions:
        (raw_dir / stage_positions).write_text(STAGE_POSITIONS)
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


@pytest.mark.parametrize('data', [
    'time,X,Y\n0,1,2\n', 'time,X,Y\n0,1,2\n1000000,3', 'time,X\n0,1\n1000000,3\n', 'X,Y\n1,2\n3,4\n',
    'time,X,Y\n0,1,2\n1000000,bad,4\n', 'time,X,Y\nbad,1,2\nworse,3,4\n', 'time,X,Y\n0,1,2\n0,3,4\n',
    'time,X,Y,X\n0,1,2,3\n1000000,4,5,6\n', 'time,X,Y\n0,0,1,2\n1,1000000,3,4\n',
])
def test_speed_rejects_unusable_stage_samples(tmp_path, data):
    from wbfm.utils.projects.utils_project import check_behavior_raw_data
    (tmp_path / 'stage-TablePosRecord.txt').write_text(data)
    speed = SimpleNamespace(rule=SimpleNamespace(name='calculate_parameters'), output=['raw_worm_speed.csv'])
    with pytest.raises(ValueError, match='raw_worm_speed.csv.*TablePosRecord.txt'):
        check_behavior_raw_data(tmp_path, [speed])


def test_figure_can_use_legacy_stage_coordinates_without_timestamps(tmp_path):
    from wbfm.utils.projects.utils_project import check_behavior_raw_data
    stage = tmp_path / 'stage-TablePosRecord.txt'
    figure = SimpleNamespace(rule=SimpleNamespace(name='make_behaviour_figure'), output=['figure.pdf'])
    stage.write_text('x,y\n1,2\n')
    check_behavior_raw_data(tmp_path, [figure])
    stage.write_text('x,z\n1,2\n')
    with pytest.raises(ValueError, match='figure.pdf.*TablePosRecord.txt'):
        check_behavior_raw_data(tmp_path, [figure])


def test_stage_positions_without_raw_video(finished_behavior, monkeypatch, tmp_path):
    """Both -r arguments must select exactly the same file, even for the figure's stricter glob."""
    import sys
    import snakemake
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    behavior_dir = finished_behavior.parent
    recording = tmp_path / 'recording'
    recording.mkdir()
    cfg = ModularProjectConfig(str(behavior_dir.parent / 'project_config.yaml'))
    cfg.config['red_fname'] = str(recording / 'red')
    cfg.update_self_on_disk()
    recording_data = STAGE_POSITIONS.replace('3,4', '5,6')
    (recording / 'raw-TablePosRecord.txt').write_text(recording_data)
    local = behavior_dir / 'localTablePosRecord.txt'
    local.touch()
    (behavior_dir / 'broken-TablePosRecord.txt').symlink_to(tmp_path / 'missing')
    (behavior_dir / 'directory-TablePosRecord.txt').mkdir()

    # Emulate the two external scripts, including their different globs.
    seen = {}

    def consumer(pattern, output):
        def main(args):
            directory = Path(args[args.index('-r') + 1])
            stage, = directory.glob(pattern)
            seen[output] = stage.read_text()
            (behavior_dir / output).write_text('refreshed')
        return SimpleNamespace(main=main)

    speed, figure = 'raw_worm_speed.csv', 'behavioral_summary_figure.pdf'
    scripts = SimpleNamespace(calculate_parameters=consumer('*TablePosRecord.txt', speed),
                              make_figure_2=consumer('*-TablePosRecord.txt', figure))
    monkeypatch.setitem(sys.modules, 'centerline_behavior_annotation.behavior_analysis.src', scripts)
    rules = ['calculate_parameters', 'make_behaviour_figure']
    # A bad project copy must not silently switch to the recording or report only the temporary copy.
    messages = []
    assert not snakemake.snakemake('pipeline.smk', targets=rules, allowed_rules=rules, forcerun=rules,
                                   cores=1, force_use_threads=True, log_handler=[messages.append])
    assert not seen and any(str(local) in str(m) for m in messages)
    local.write_text(STAGE_POSITIONS)
    for expected in [STAGE_POSITIONS, recording_data]:
        seen.clear()
        assert snakemake.snakemake('pipeline.smk', targets=rules, allowed_rules=rules, forcerun=rules,
                                   cores=1, force_use_threads=True)
        assert seen == {speed: expected, figure: expected}
        if expected == STAGE_POSITIONS:
            local.unlink()
            (recording / 'recording-BH').mkdir()  # Video directory present, background missing


@pytest.mark.parametrize('problem', ['missing', 'ambiguous', 'empty'])
def test_unusable_or_ambiguous_stage_positions_preserve_outputs(finished_behavior, problem):
    import snakemake
    behavior_dir = finished_behavior.parent
    (behavior_dir / 'dangling-TablePosRecord.txt').symlink_to(behavior_dir / 'missing')
    (behavior_dir / 'directory-TablePosRecord.txt').mkdir()
    if problem == 'ambiguous':
        for name in ['one', 'two']:
            (behavior_dir / f'{name}-TablePosRecord.txt').write_text(STAGE_POSITIONS)
    elif problem == 'empty':
        (behavior_dir / 'empty-TablePosRecord.txt').touch()
    assert _planned_jobs(['behavior']) == []  # No consumers scheduled
    messages = []
    assert not snakemake.snakemake('pipeline.smk', targets=['behavior'], forcerun=['calculate_parameters'],
                                   cores=1, force_use_threads=True, log_handler=[messages.append])
    assert not any(m['level'] == 'job_info' for m in messages)
    assert any('raw_worm_speed.csv' in str(m) and 'behavioral_summary_figure.pdf' in str(m)
               and 'TablePosRecord.txt' in str(m) for m in messages)
    for name in ['raw_worm_speed.csv', 'behavioral_summary_figure.pdf']:
        assert (behavior_dir / name).read_text() == 'finished'


def _remove_curvature_inputs(behavior_dir):
    for fname in ['skeleton_spline_K__equi_dist_segment_2D_smoothed.csv', 'skeleton_spline_X_coords.csv',
                  'skeleton_spline_K.csv']:
        (behavior_dir / fname).unlink(missing_ok=True)


def test_legacy_inversion_output_path_is_not_a_ventral_side(finished_behavior, caplog):
    """The old inversion rule recorded only its output directory."""
    from snakemake.persistence import Persistence
    old_snakefile = _old_snakefile('output_path = f"{output_behavior_dir}/",', 'ventral = ventral,')
    _record_behavior(finished_behavior.parent, BEHAVIOR_RULES_AFTER_CURVATURE, time.time() - 3600, old_snakefile)
    assert Persistence().params(str(finished_behavior)) == [repr(f'{finished_behavior.parent}/')]
    _remove_curvature_inputs(finished_behavior.parent)
    assert _planned_jobs(['behavior']) == []
    assert 'Cannot verify ventral side' in caplog.text


def test_ambiguous_inversion_parameters_fail(finished_behavior, monkeypatch):
    import snakemake
    from wbfm.utils.projects import utils_snakemake_records
    _remove_curvature_inputs(finished_behavior.parent)
    monkeypatch.setattr(utils_snakemake_records, 'get_recorded_params', lambda *_: ["'left'", "'right'"])
    messages = []
    assert not snakemake.snakemake('pipeline.smk', targets=['behavior'], cores=1, dryrun=True,
                                   log_handler=[messages.append])
    assert any('Ambiguous ventral' in str(m) and str(finished_behavior) in str(m) for m in messages)


@pytest.mark.parametrize('target', ['invert_curvature_sign', 'behavior'])
def test_rebuild_replaces_ambiguous_inversion_record(finished_behavior, target):
    import snakemake
    from snakemake.persistence import Persistence
    behavior_dir = finished_behavior.parent
    old = _old_snakefile('output_path = f"{output_behavior_dir}/", ventral = ventral,', 'ventral = ventral,')
    inversion = 'invert_curvature_sign'
    assert snakemake.snakemake(old, targets=[inversion], cores=1, forcetargets=True, touch=True, no_hooks=True)
    assert len(Persistence().params(str(finished_behavior))) == 2
    (behavior_dir / 'stage-TablePosRecord.txt').write_text(STAGE_POSITIONS)
    options = dict(targets=[target], cores=1, forcerun=[inversion])
    assert snakemake.snakemake('pipeline.smk', **options, dryrun=True)
    assert snakemake.snakemake('pipeline.smk', **options, touch=True)
    assert Persistence().params(str(finished_behavior)) == ["'left'"]


def test_cluster_dryrun_checks_direct_hilbert_target(finished_behavior):
    import snakemake
    _write_raw_data_config(finished_behavior.parent, ventral='right')
    hilbert = str(finished_behavior.parent / 'hilbert_inst_amplitude.csv')
    options = dict(targets=[hilbert], dryrun=True, cores=1, cluster='unused', nodes=1)
    messages = []
    assert snakemake.snakemake('pipeline.smk', **options, log_handler=[messages.append])
    assert {m['name'] for m in messages if m['level'] == 'job_info'} == {
        'invert_curvature_sign', 'hilbert_transform_on_kymogram'}
    _remove_curvature_inputs(finished_behavior.parent)
    for forced in [[], ['hilbert_transform_on_kymogram']]:
        messages = []
        assert not snakemake.snakemake('pipeline.smk', **options, forcerun=forced, log_handler=[messages.append])
        assert any('invert_curvature_sign' in str(m) and hilbert in str(m) for m in messages)
        assert not any(m['level'] == 'job_info' for m in messages)


@pytest.mark.parametrize('ventral', ['left', 'right'])
def test_changed_ventral_without_curvature_to_re_make_fails(finished_behavior, ventral):
    """
    Without the raw data and the unsigned curvature, the signed curvature can't be re-made, and Snakemake would silently
    keep the one made with the other ventral side. The behavior targets fail instead; nothing is changed
    """
    import snakemake
    behavior_dir = finished_behavior.parent
    _remove_curvature_inputs(behavior_dir)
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


def test_changed_ventral_with_deleted_signed_curvature(finished_behavior):
    """The record survives deletion. Both aggregate targets still depend on the stale figure and Hilbert files."""
    import snakemake
    from snakemake.persistence import Persistence
    behavior_dir = finished_behavior.parent
    _remove_curvature_inputs(behavior_dir)
    finished_behavior.unlink()
    assert Persistence().params(str(finished_behavior)) == ["'left'"]
    _write_raw_data_config(behavior_dir, ventral='right')
    # Supply the non-behavior inputs for traces_and_behavior without scheduling traces.
    (behavior_dir.parent / '4-traces/green_traces.h5').touch()
    (behavior_dir.parent / 'visualization/heatmap_with_behavior.mp4').touch()
    for target in ['behavior', 'traces_and_behavior']:
        for dryrun in [True, False]:
            messages = []
            assert not snakemake.snakemake('pipeline.smk', targets=[target], cores=1, dryrun=dryrun,
                                           allowed_rules=BEHAVIOR_RULES_AFTER_CURVATURE + [target],
                                           log_handler=[messages.append])
            assert any('invert_curvature_sign' in str(m) and 'behavioral_summary_figure.pdf' in str(m)
                       and 'hilbert_inst_amplitude.csv' in str(m) for m in messages)
            assert not any(m['level'] == 'job_info' for m in messages)
    assert snakemake.snakemake('pipeline.smk', targets=['traces'], cores=1, allowed_rules=['traces'])


def test_template_change_checks_archived_curvature(finished_behavior):
    """After a template switch only the retained consumers identify the old inversion record."""
    behavior_dir = finished_behavior.parent
    defaults = Path(__file__).parents[2]
    if finished_behavior.name == 'skeleton_spline_K_signed.csv':
        template = defaults / 'new_project_defaults/snakemake/pipeline.smk'
    else:
        template = defaults / 'alternative_project_defaults/non_equidistant_kymograph/pipeline.smk'
    Path('pipeline.smk').write_text(template.read_text())
    _remove_curvature_inputs(behavior_dir)
    for curvature in behavior_dir.glob('skeleton_spline_K*_signed.csv'):
        curvature.unlink()
    assert _planned_jobs(['behavior']) == []
    _write_raw_data_config(behavior_dir, ventral='right')
    _assert_blocked_before_start(str(finished_behavior), "ventral 'left'", targets=['behavior'])


def test_ventral_change_requires_scheduled_inversion(finished_behavior):
    """Available inputs alone are insufficient when rerun triggers suppress the parameter change."""
    import snakemake
    _write_raw_data_config(finished_behavior.parent, ventral='right')
    hilbert = finished_behavior.parent / 'hilbert_inst_amplitude.csv'
    for dryrun in [True, False]:
        messages = []
        assert not snakemake.snakemake('pipeline.smk', targets=[str(hilbert)], cores=1, dryrun=dryrun,
                                       rerun_triggers=['mtime'], forcerun=['hilbert_transform_on_kymogram'],
                                       log_handler=[messages.append])
        assert any('invert_curvature_sign' in str(m) and str(hilbert) in str(m) for m in messages)
        assert hilbert.read_text() == 'finished'


@pytest.mark.parametrize('large_curvature', [False, True])
def test_partial_ventral_refresh_cannot_reuse_stale_figure(finished_behavior, large_curvature):
    """A Hilbert-only refresh replaces the inversion record but leaves the old figure branch."""
    import snakemake
    from snakemake.persistence import Persistence
    behavior_dir = finished_behavior.parent
    _write_raw_data_config(behavior_dir, ventral='right')
    hilbert = 'hilbert_transform_on_kymogram'
    # Simulate the new inversion's content, recording both jobs with Snakemake.
    finished_behavior.write_text('1,2,3\n' * (20000 if large_curvature else 1))
    assert snakemake.snakemake('pipeline.smk', targets=[hilbert], cores=1, touch=True)
    records = Persistence()
    assert records.params(str(finished_behavior)) == ["'right'"]
    figure = behavior_dir / 'behavioral_summary_figure.pdf'
    amplitude = behavior_dir / 'hilbert_inst_amplitude.csv'
    old = records.metadata(str(figure))['input_checksums'][str(finished_behavior)]
    new = records.metadata(str(amplitude))['input_checksums'].get(str(finished_behavior))
    assert new != old and (new is None) == large_curvature
    # With curvature still available, the figure branch can be repaired.
    assert _planned_jobs([hilbert]) == []
    assert 'make_behaviour_figure' in _planned_jobs(['behavior'])
    _remove_curvature_inputs(behavior_dir)
    finished_behavior.unlink()
    for dryrun in [True, False]:
        messages = []
        assert not snakemake.snakemake('pipeline.smk', targets=['behavior'], cores=1, dryrun=dryrun,
                                       log_handler=[messages.append])
        assert any('ventral' in str(m) and str(figure) in str(m) for m in messages)
        assert not any(m['level'] == 'job_info' for m in messages)
    assert figure.read_text() == 'finished'


def test_identical_reinversion_keeps_finished_outputs(finished_behavior):
    """Rewriting the same curvature does not invalidate downstream checksums."""
    import snakemake
    assert snakemake.snakemake('pipeline.smk', targets=['invert_curvature_sign'], cores=1,
                               forcetargets=True, touch=True)
    assert _planned_jobs(['behavior']) == []


def _replace_curvature_from_project_root(finished_behavior, monkeypatch):
    """A project-root inversion leaves the older inversion record in snakemake/ untouched."""
    import snakemake
    from snakemake.persistence import Persistence
    behavior_dir = finished_behavior.parent
    _write_raw_data_config(behavior_dir, ventral='right')
    finished_behavior.write_text('new curvature')
    with monkeypatch.context() as root:
        root.chdir('..')
        assert snakemake.snakemake('snakemake/pipeline.smk', configfiles=['snakemake/snakemake_config.yaml'],
                                   targets=['invert_curvature_sign'], cores=1, forcetargets=True, touch=True)
        assert Persistence().params(str(finished_behavior)) == ["'right'"]
    assert Persistence().params(str(finished_behavior)) == ["'left'"]
    (behavior_dir / 'stage-TablePosRecord.txt').write_text(STAGE_POSITIONS)


def test_replaced_inversion_cannot_refresh_consumers(finished_behavior, monkeypatch):
    """Every consumer would rerun, leaving only the stale inversion record in snakemake/."""
    import snakemake
    _replace_curvature_from_project_root(finished_behavior, monkeypatch)
    _write_raw_data_config(finished_behavior.parent, ventral='left')
    _assert_blocked_before_start(str(finished_behavior), 'invert_curvature_sign', targets=['behavior'])
    _assert_blocked_before_start(str(finished_behavior), 'invert_curvature_sign', targets=['invert_curvature_sign'])
    assert snakemake.snakemake('pipeline.smk', targets=['behavior'], forcerun=['invert_curvature_sign'],
                               cores=1, dryrun=True)
    # A previous consumer's checksum can verify a restored copy even if it is scheduled again.
    finished_behavior.write_text('finished')
    assert snakemake.snakemake('pipeline.smk', targets=['hilbert_transform_on_kymogram'], forcetargets=True,
                               cores=1, dryrun=True)


@pytest.mark.parametrize('previously_large', [False, True])
def test_large_replacement_cannot_bypass_retained_annotations(finished_behavior, previously_large):
    """Without producer metadata, use the historical checksum or the consumer's completion time."""
    import snakemake
    from snakemake.persistence import Persistence
    behavior_dir = finished_behavior.parent
    if previously_large:
        finished_behavior.write_text('1,2,3\n' * 20000)
        assert snakemake.snakemake('pipeline.smk', targets=['behavior'], cores=1, touch=True, no_hooks=True)
    annotation = str(behavior_dir / 'beh_annotation.csv')
    assert (str(finished_behavior) not in Persistence().metadata(annotation)['input_checksums']) == previously_large
    Persistence().cleanup_metadata(str(finished_behavior))
    (behavior_dir / 'raw_data_config.yaml').unlink()
    (behavior_dir / 'stage-TablePosRecord.txt').write_text(STAGE_POSITIONS)
    finished_behavior.write_text('4,5,6\n' * 20000)
    if not previously_large:
        # A backdated replacement is detectable only by forcing the checksum.
        os.utime(finished_behavior, (1, 1))
    figure = 'make_behaviour_figure'
    _assert_blocked_before_start(str(finished_behavior), annotation, targets=[figure], allowed_rules=[figure],
                                 forcetargets=True)


def test_forced_figure_checks_current_curvature_against_retained_annotations(finished_behavior, monkeypatch):
    import snakemake
    from snakemake.persistence import Persistence
    _replace_curvature_from_project_root(finished_behavior, monkeypatch)
    behavior_dir = finished_behavior.parent
    (behavior_dir / 'raw_data_config.yaml').unlink()
    figure = 'make_behaviour_figure'
    options = dict(targets=[figure], allowed_rules=[figure], forcetargets=True)
    _assert_blocked_before_start(str(finished_behavior), 'beh_annotation.csv', **options)
    Persistence().cleanup_metadata(str(finished_behavior))
    _assert_blocked_before_start(str(finished_behavior), 'beh_annotation.csv', **options)
    assert (behavior_dir / 'behavioral_summary_figure.pdf').read_text() == 'finished'
    finished_behavior.write_text('finished')
    assert snakemake.snakemake('pipeline.smk', **options, cores=1, dryrun=True)


def test_ventral_change_requires_all_signed_figure_inputs(finished_behavior):
    """Even a scheduled inversion cannot fix stale figure inputs excluded by --allowed-rules."""
    import snakemake
    _write_raw_data_config(finished_behavior.parent, ventral='right')
    (finished_behavior.parent / 'stage-TablePosRecord.txt').write_text(STAGE_POSITIONS)
    allowed = ['behavior', 'invert_curvature_sign', 'hilbert_transform_on_kymogram', 'make_behaviour_figure']
    for dryrun in [True, False]:
        messages = []
        assert not snakemake.snakemake('pipeline.smk', targets=['behavior'], allowed_rules=allowed, cores=1,
                                       dryrun=dryrun, log_handler=[messages.append])
        assert any('ventral' in str(m) and 'principal_components.csv' in str(m) and 'beh_annotation.csv' in str(m)
                   and 'turns_annotation.csv' in str(m) and 'signed_worm_speed.csv' in str(m) for m in messages)
        assert not any(m['level'] == 'job_info' for m in messages)
    assert finished_behavior.read_text() == 'finished'
    # The raw speed itself can be reused with the new side.
    assert snakemake.snakemake('pipeline.smk', targets=['behavior'], dryrun=True, cores=1,
                               allowed_rules=allowed + ['annotate_behaviour', 'annotate_turns', 'save_signed_speed'])


def test_ventral_change_uses_working_directory_metadata(finished_behavior, monkeypatch):
    """Running from the project root uses a separate record from runs in snakemake/."""
    import snakemake
    from snakemake.persistence import Persistence
    monkeypatch.chdir('..')
    snakefile = 'snakemake/pipeline.smk'
    options = dict(configfiles=['snakemake/snakemake_config.yaml'], cores=1, targets=['behavior'])
    _write_raw_data_config(finished_behavior.parent, ventral='right')
    assert snakemake.snakemake(snakefile, **options, forcerun=BEHAVIOR_RULES_AFTER_CURVATURE,
                               touch=True, no_hooks=True)
    assert Persistence().params(str(finished_behavior)) == ["'right'"]
    _remove_curvature_inputs(finished_behavior.parent)
    messages = []
    assert snakemake.snakemake(snakefile, **options, dryrun=True, log_handler=[messages.append])
    assert not any(m['level'] == 'job_info' for m in messages)
    _write_raw_data_config(finished_behavior.parent, ventral='left')
    for dryrun in [True, False]:
        messages = []
        assert not snakemake.snakemake(snakefile, **options, dryrun=dryrun, log_handler=[messages.append])
        assert any("ventral 'right'" in m.get('msg', '') and 'invert_curvature_sign' in m['msg'] for m in messages)
        assert not any(m['level'] == 'job_info' for m in messages)


def test_ventral_change_allows_standalone_raw_speed(finished_behavior, monkeypatch):
    """RUNME.sh -s calculate_parameters -f only reads stage positions, even with stale signed curvature."""
    import sys
    import snakemake
    behavior_dir = finished_behavior.parent
    _write_raw_data_config(behavior_dir, ventral='right')
    (behavior_dir / 'stage-TablePosRecord.txt').write_text(STAGE_POSITIONS)

    def calculate(args):
        assert Path(args[args.index('-r') + 1]) == behavior_dir
        (behavior_dir / 'raw_worm_speed.csv').write_text('refreshed')

    scripts = SimpleNamespace(calculate_parameters=SimpleNamespace(main=calculate))
    monkeypatch.setitem(sys.modules, 'centerline_behavior_annotation.behavior_analysis.src', scripts)
    rule = 'calculate_parameters'
    assert snakemake.snakemake('pipeline.smk', targets=[rule], allowed_rules=[rule], forcetargets=True,
                               cores=1, force_use_threads=True)
    assert (behavior_dir / 'raw_worm_speed.csv').read_text() == 'refreshed'
    assert finished_behavior.read_text() == 'finished'
    rule = 'save_signed_speed'
    messages = []
    assert not snakemake.snakemake('pipeline.smk', targets=[rule], allowed_rules=[rule], forcetargets=True,
                                   cores=1, dryrun=True, log_handler=[messages.append])
    assert any('ventral' in str(m) and 'signed_worm_speed.csv' in str(m) for m in messages)


def test_signed_speed_subprocess_respects_allowed_rules(finished_behavior, monkeypatch, tmp_path):
    """RUNME.sh -s save_signed_speed -f must not recalculate raw speed in the child process."""
    import snakemake
    # The subprocess does not inherit the fixture's patched config loader.
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('WBFM_CONFIG_PATH', str(Path(__file__).parents[2] / 'utils/projects/wbfm_config.yaml'))
    behavior_dir = finished_behavior.parent
    raw = behavior_dir / 'raw_worm_speed.csv'
    raw.write_text('Raw Speed (mm/s)\n1\n2\n')
    os.utime(raw, (1, 1))
    finished_behavior.write_text('1,2,3\n2,3,4\n')
    (behavior_dir / 'beh_annotation.csv').write_text('0\n1\n-1\n')
    (behavior_dir / 'principal_components.csv').touch()
    rule = 'save_signed_speed'
    options = dict(targets=[rule], allowed_rules=[rule], forcetargets=True, cores=1)
    messages = []
    assert snakemake.snakemake('pipeline.smk', **options, dryrun=True, log_handler=[messages.append])
    assert [m['name'] for m in messages if m['level'] == 'job_info'] == [rule]
    assert snakemake.snakemake('pipeline.smk', **options)
    assert raw.read_text() == 'Raw Speed (mm/s)\n1\n2\n'
    assert (behavior_dir / 'signed_worm_speed.csv').read_text().splitlines()[1:] == ['0,-1', '1,2']


def test_changed_ventral_rebuilds_from_retained_mask(finished_behavior):
    """The retained mask and DLC results can regenerate curvature even without the raw videos or splines."""
    import snakemake
    behavior_dir = finished_behavior.parent
    _remove_curvature_inputs(behavior_dir)
    _write_raw_data_config(behavior_dir, ventral='right')
    (behavior_dir / COIL_MASK).touch()
    upstream = ['create_centerline']
    if finished_behavior.name != 'skeleton_spline_K_signed.csv':
        upstream.append('process_skeleton_curvature')
    assert set(_planned_jobs(['behavior'])) == set(upstream + BEHAVIOR_RULES_AFTER_CURVATURE + ['behavior'])
    hilbert = str(behavior_dir / 'hilbert_inst_amplitude.csv')
    assert set(_planned_jobs([hilbert])) == set(upstream + ['invert_curvature_sign', 'hilbert_transform_on_kymogram'])
    # The real run passes the ventral guard, then stops at the independent stage-position check.
    messages = []
    assert not snakemake.snakemake('pipeline.smk', targets=['behavior'], cores=1, log_handler=[messages.append])
    assert any('TablePosRecord.txt' in str(m) and 'raw_worm_speed.csv' in str(m) for m in messages)
    assert finished_behavior.read_text() == 'finished'
