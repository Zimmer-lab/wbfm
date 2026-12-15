"""Snakemake runs of the shipped pipeline.smk on finished projects: nothing should be re-run"""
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


def test_stage_positions_without_raw_video(finished_behavior, monkeypatch, tmp_path):
    """Both -r arguments must select exactly the same file, even for the figure's stricter glob."""
    import sys
    from types import SimpleNamespace
    import snakemake
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    behavior_dir = finished_behavior.parent
    recording = tmp_path / 'recording'
    recording.mkdir()
    cfg = ModularProjectConfig(str(behavior_dir.parent / 'project_config.yaml'))
    cfg.config['red_fname'] = str(recording / 'red')
    cfg.update_self_on_disk()
    (recording / 'raw-TablePosRecord.txt').write_text('recording')
    local = behavior_dir / 'localTablePosRecord.txt'
    local.write_text('project')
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
    for expected in ['project', 'recording']:
        seen.clear()
        assert snakemake.snakemake('pipeline.smk', targets=rules, allowed_rules=rules, forcerun=rules,
                                   cores=1, force_use_threads=True)
        assert seen == {speed: expected, figure: expected}
        if expected == 'project':
            local.unlink()
            (recording / 'recording-BH').mkdir()  # Video directory present, background missing


@pytest.mark.parametrize('ambiguous', [False, True])
def test_unusable_or_ambiguous_stage_positions_preserve_outputs(finished_behavior, ambiguous):
    import snakemake
    behavior_dir = finished_behavior.parent
    (behavior_dir / 'dangling-TablePosRecord.txt').symlink_to(behavior_dir / 'missing')
    (behavior_dir / 'directory-TablePosRecord.txt').mkdir()
    if ambiguous:
        for name in ['one', 'two']:
            (behavior_dir / f'{name}-TablePosRecord.txt').write_text('positions')
    assert _planned_jobs(['behavior']) == []  # No consumers scheduled
    messages = []
    assert not snakemake.snakemake('pipeline.smk', targets=['behavior'], forcerun=['calculate_parameters'],
                                   cores=1, log_handler=[messages.append])
    assert not any(m['level'] == 'job_info' for m in messages)
    assert any('raw_worm_speed.csv' in str(m) and 'behavioral_summary_figure.pdf' in str(m)
               and 'TablePosRecord.txt' in str(m) for m in messages)
    for name in ['raw_worm_speed.csv', 'behavioral_summary_figure.pdf']:
        assert (behavior_dir / name).read_text() == 'finished'


def _remove_curvature_inputs(behavior_dir):
    for fname in ['skeleton_spline_K__equi_dist_segment_2D_smoothed.csv', 'skeleton_spline_X_coords.csv',
                  'skeleton_spline_K.csv']:
        (behavior_dir / fname).unlink(missing_ok=True)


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


def test_changed_ventral_rebuilds_from_retained_mask(finished_behavior):
    """The retained mask and DLC results can regenerate curvature even without the raw videos or splines."""
    import snakemake
    behavior_dir = finished_behavior.parent
    _remove_curvature_inputs(behavior_dir)
    _write_raw_data_config(behavior_dir, ventral='right')
    (behavior_dir / 'raw_stack_AVG_background_subtracted_normalised_worm_segmented_mask_coil_segmented_mask.btf').touch()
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
