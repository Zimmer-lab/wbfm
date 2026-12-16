"""Snakemake runs of the shipped pipeline.smk on finished projects: nothing should be re-run"""
import os
import sys
import time
from pathlib import Path
from unittest.mock import Mock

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
    # Project creation copies the stage positions, which the speed and the figure read
    (behavior_dir / 'stage-TablePosRecord.txt').write_text(STAGE_POSITIONS)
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
    """Without the raw data config or stage positions, finished outputs are kept, even if their inputs are newer"""
    signed = finished_behavior
    (signed.parent / 'raw_data_config.yaml').unlink()
    (signed.parent / 'stage-TablePosRecord.txt').unlink()
    if upstream_changed:
        signed.with_name(signed.name.replace('_signed.csv', '.csv')).write_text('changed')
    assert _planned_jobs(['behavior']) == []


@pytest.mark.parametrize('ventral', [None, 'invalid'])
def test_invalid_ventral_keeps_finished_curvature(finished_behavior, ventral):
    """A blank YAML value loads as None. Neither it nor an unknown side may trigger inversion."""
    _write_raw_data_config(finished_behavior.parent, ventral)
    assert _planned_jobs(['behavior']) == []


def test_stage_positions_from_project_copy(finished_behavior, monkeypatch):
    """Without the raw data, the speed and the figure can be re-made from the project's copy of the stage positions"""
    import snakemake
    behavior_dir = finished_behavior.parent
    speed = behavior_dir / 'raw_worm_speed.csv'
    figure = behavior_dir / 'behavioral_summary_figure.pdf'
    speed.unlink()
    figure.unlink()
    assert _planned_jobs([str(speed)]) == ['calculate_parameters']
    assert sorted(_planned_jobs(['behavior'])) == ['behavior', 'make_behaviour_figure']

    # The rules pass -r inside their Python run blocks, which a dry run skips.
    src = Mock()
    monkeypatch.setitem(sys.modules, 'centerline_behavior_annotation.behavior_analysis.src', src)
    src.calculate_parameters.main.side_effect = lambda args: speed.touch()
    src.make_figure_2.main.side_effect = lambda args: figure.touch()
    rules = ['calculate_parameters', 'make_behaviour_figure']
    assert snakemake.snakemake('pipeline.smk', targets=rules, allowed_rules=rules, cores=1, force_use_threads=True)
    for main in (src.calculate_parameters.main, src.make_figure_2.main):
        main.assert_called_once()
        args, = main.call_args.args
        assert args[args.index('-r') + 1] == str(behavior_dir)


@pytest.mark.parametrize('fname, missing_input', [
    ('skeleton_spline_K__equi_dist_segment_2D_smoothed_signed.csv', 'NOTFOUND_ventral_in_raw_data_config'),
    ('behavioral_summary_figure.pdf', 'NOTFOUND_raw_data_dir'),
])
def test_missing_behavior_output_without_raw_data_fails(workflow_project, fname, missing_input):
    """
    Without the ventral side (signed curvature) or the stage positions (figure), a missing output can't be made:
    Snakemake fails instead of using a placeholder
    """
    pytest.importorskip('snakemake')
    import snakemake
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    sp = workflow_project
    behavior_dir = Path(ModularProjectConfig(str(sp.project_config_fname)).get_behavior_config().absolute_subfolder)
    for name in FINISHED_BEHAVIOR_OUTPUTS:
        (behavior_dir / name).write_text('finished')
    (behavior_dir / fname).unlink()
    messages = []
    assert not snakemake.snakemake('pipeline.smk', targets=[str(behavior_dir / fname)], cores=1, dryrun=True,
                                   log_handler=[messages.append])
    error, = [m['msg'] for m in messages if m['level'] == 'error']
    assert error.startswith('MissingInputException')
    assert str(behavior_dir / fname) in error
    assert missing_input in error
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
