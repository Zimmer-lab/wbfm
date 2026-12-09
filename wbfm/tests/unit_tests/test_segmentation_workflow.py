"""Dry-run the project Snakefiles against small local segmentation stores."""
import os
import pickle
import shutil
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import zarr
from ruamel.yaml import YAML

from wbfm.utils.external.utils_zarr import zip_raw_data_zarr
from wbfm.utils.general import utils_hardcoded
from wbfm.utils.projects.project_config_classes import ModularProjectConfig


PACKAGE = Path(__file__).resolve().parents[2]
ALTERNATIVES = ['barlow_tracklets', 'non_equidistant_kymograph']


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    shutil.copytree(PACKAGE / 'new_project_defaults', root)
    monkeypatch.chdir(root / 'snakemake')
    monkeypatch.setattr(utils_hardcoded, 'load_hardcoded_neural_network_paths',
                        lambda: YAML().load(PACKAGE / 'utils/projects/wbfm_config.yaml'))
    (root / 'behavior/raw_data_config.yaml').write_text('ventral: left\nflyback_saved: true\n')
    cfg = ModularProjectConfig(str(root / 'project_config.yaml'))
    cfg.config['physical_units']['volumes_per_second'] = 3.5
    cfg.update_self_on_disk()
    return cfg


def _plan(*targets, error=None, snakefile=None, dryrun=True, **kwargs):
    snakemake = pytest.importorskip('snakemake')
    jobs = {}
    errors = []

    def record(msg):
        if msg['level'] == 'job_info':
            jobs[msg['name']] = msg
        if msg['level'] == 'error':
            errors.append(msg['msg'])

    ok = snakemake.snakemake(str(snakefile or Path.cwd() / 'pipeline.smk'), targets=list(targets), cores=1,
                             dryrun=dryrun, log_handler=[record], **kwargs)
    if error is None:
        assert ok, errors
    else:
        assert not ok
        assert error in '\n'.join(errors)
    return jobs


def _finish_segmentation(seg, storage):
    folder = Path(seg.resolve_relative_path_from_config('output_masks'))
    zarr.zeros((2, 1, 3, 4), store=str(folder), dtype='uint16')
    if storage == 'zip':
        archive = zip_raw_data_zarr(folder)
        seg.config['output_masks'] = seg.unresolve_absolute_path(str(archive))
        seg.update_self_on_disk()
    Path(seg.resolve_relative_path_from_config('output_metadata')).write_bytes(pickle.dumps({0: [], 1: []}))
    return folder


@pytest.mark.parametrize('storage', ['fresh', 'directory', 'zip'])
@pytest.mark.parametrize('segmentation_type', ['2d', '3d'])
@pytest.mark.parametrize('template', ['default'] + ALTERNATIVES)
def test_freely_moving_traces_dag(project, segmentation_type, storage, template):
    if template != 'default':
        shutil.copyfile(PACKAGE / 'alternative_project_defaults' / template / 'pipeline.smk', 'pipeline.smk')
    seg = project.get_segmentation_config()
    seg.config['segmentation_type'] = segmentation_type
    seg.update_self_on_disk()
    if storage != 'fresh':
        folder = _finish_segmentation(seg, storage)

    jobs = _plan('traces')
    metadata = seg.resolve_relative_path_from_config('output_metadata')
    archive = str(Path(project.project_dir) / '1-segmentation/masks.zarr.zip')
    frames_rule = 'alt_build_frame_objects' if template == 'default' and storage != 'fresh' else 'build_frame_objects'
    # Compare every edge between scheduled jobs, including the additional metadata
    # dependencies in the alternative templates.
    import snakemake.workflow
    dag = snakemake.workflow.workflow.persistence.dag
    edges = {job.name: {dep.name for dep in deps if dep.name in jobs}
             for job, deps in dag.dependencies.items() if job.name in jobs}
    segmentation = {'segmentation'} if storage == 'fresh' else set()
    extra = segmentation if template != 'default' else set()
    expected_edges = {
        frames_rule: segmentation,
        'match_frame_pairs': {frames_rule} | extra,
        'postprocess_matches_to_tracklets': {frames_rule, 'match_frame_pairs'},
        'tracking': {frames_rule} | extra,
        'combine_tracking_and_tracklets': {'tracking', 'postprocess_matches_to_tracklets'},
        'extract_full_traces': {'combine_tracking_and_tracklets'} | extra,
        'traces': {'extract_full_traces'},
    }
    if storage == 'fresh':
        expected_edges.update(preprocessing=set(), segmentation={'preprocessing'})
    assert jobs.keys() == expected_edges.keys()
    assert edges == expected_edges
    if frames_rule == 'build_frame_objects':
        assert metadata in jobs[frames_rule]['input']
        assert (archive in jobs[frames_rule]['input']) == (storage != 'directory')
    else:
        assert jobs[frames_rule]['input'] == [project.absolute_self_path]
    if template != 'default':
        assert metadata in jobs['match_frame_pairs']['input']
        assert (archive in jobs['match_frame_pairs']['input']) == (storage != 'directory')
    if storage != 'fresh':
        # Also plan a single invocation that rebuilds step 1 and runs traces.
        jobs = _plan('segmentation', 'traces', forcerun=['segmentation'])
        assert {'segmentation', 'extract_full_traces'} <= jobs.keys()
        assert metadata in jobs['segmentation']['output']
        if frames_rule == 'build_frame_objects':
            assert metadata in jobs[frames_rule]['input']
        assert all(str(folder) not in job['input'] for job in jobs.values())


@pytest.mark.parametrize('template', ALTERNATIVES)
def test_rebuild_legacy_segmentation_with_tracklets(project, template):
    shutil.copyfile(PACKAGE / 'alternative_project_defaults' / template / 'pipeline.smk', 'pipeline.smk')
    folder = _finish_segmentation(project.get_segmentation_config(), 'directory')
    jobs = _plan('traces', str(folder) + '.zip')
    assert {'segmentation', 'build_frame_objects', 'match_frame_pairs', 'extract_full_traces'} <= jobs.keys()
    assert all(str(folder) not in job['input'] for job in jobs.values())
    metadata = project.get_segmentation_config().resolve_relative_path_from_config('output_metadata')
    assert metadata in jobs['build_frame_objects']['input']
    assert metadata in jobs['match_frame_pairs']['input']


@pytest.mark.parametrize('template', ['default'] + ALTERNATIVES)
def test_configured_segmentation_outputs_and_cleanup(project, monkeypatch, template):
    if template != 'default':
        shutil.copyfile(PACKAGE / 'alternative_project_defaults' / template / 'pipeline.smk', 'pipeline.smk')
    seg = project.get_segmentation_config()
    default_folder = Path(seg.resolve_relative_path_from_config('output_masks'))
    default_folder.mkdir()
    seg.config.update(output_masks='1-segmentation/custom.zarr', output_metadata='1-segmentation/custom.pickle')
    seg.update_self_on_disk()
    folder = Path(seg.resolve_relative_path_from_config('output_masks'))
    zarr.zeros((2, 1, 3, 4), store=str(folder), dtype='uint16')
    partial_folder = folder.with_suffix('.zarr.partial')
    partial_archive = folder.with_suffix('.zarr.zip.partial')
    partial_folder.mkdir()
    partial_archive.touch()

    jobs = _plan('segmentation', 'traces')
    import snakemake.workflow
    monkeypatch.setitem(sys.modules, 'wbfm.scripts.1-segment_video', Mock())
    snakemake.workflow.workflow.globals['_run_helper']('1-segment_video', project.absolute_self_path)
    assert default_folder.is_dir()
    assert not folder.exists()
    assert partial_folder.is_dir()
    assert partial_archive.is_file()
    expected = {str(folder) + '.zip', str(folder.with_suffix('.pickle'))}
    assert set(jobs['segmentation']['output']) == expected
    assert expected <= set(jobs['build_frame_objects']['input'])


@pytest.mark.parametrize('template', ['default'] + ALTERNATIVES)
@pytest.mark.parametrize('location', ['sibling', 'nested', 'nested-relative', 'nested-masks', 'nested-metadata'])
def test_borrowed_masks_are_never_workflow_outputs(project, template, location):
    if template != 'default':
        shutil.copyfile(PACKAGE / 'alternative_project_defaults' / template / 'pipeline.smk', 'pipeline.smk')
    root = Path(project.project_dir)
    owner = root.with_name('owner') if location == 'sibling' else root / 'reference'
    shutil.copytree(root, owner)
    seg = ModularProjectConfig(str(owner)).get_segmentation_config()
    _finish_segmentation(seg, 'directory')
    config_path = Path(seg.absolute_self_path)
    if location == 'nested-relative':
        config_path = config_path.relative_to(root)
    if location in ('nested-masks', 'nested-metadata'):
        local = project.get_segmentation_config()
        _finish_segmentation(local, 'directory')
        key = 'output_masks' if location == 'nested-masks' else 'output_metadata'
        local.config[key] = 'reference/' + seg.config[key]
        local.update_self_on_disk()
    else:
        project.config['subfolder_configs']['segmentation'] = str(config_path)
        project.update_self_on_disk()
    jobs = _plan('traces')
    assert 'extract_full_traces' in jobs
    assert not {'segmentation', 'alt_segmentation'}.intersection(jobs)
    assert all(owner not in Path(out).parents for job in jobs.values() for out in job['output'])
    import snakemake.workflow
    assert 'segmentation' not in {rule.name for rule in snakemake.workflow.workflow.rules}


@pytest.mark.parametrize('template', ['default'] + ALTERNATIVES)
def test_unsafe_sibling_refused_before_rerun(project, template, monkeypatch):
    if template != 'default':
        shutil.copyfile(PACKAGE / 'alternative_project_defaults' / template / 'pipeline.smk', 'pipeline.smk')
    seg = project.get_segmentation_config()
    seg.config['output_masks'] = '1-segmentation/manual'
    (Path(project.project_dir) / 'dat/bounding_boxes.pickle').touch()
    folder = _finish_segmentation(seg, 'zip')
    zarr.ones((2, 1, 3, 4), store=str(folder), dtype='uint16')
    (folder / '.zarray').unlink()  # Interrupted rmtree after the ZIP and config were published.
    annotation = folder / 'annotations.pickle'
    annotation.write_bytes(b'keep me')
    archive = folder.with_suffix('.zip')
    original = archive.read_bytes()
    _finish_behavior_inputs(project, monkeypatch)
    assert 'behavior' in _plan('behavior')
    assert 'segmentation' not in _plan('traces')
    _plan('segmentation', forcerun=['segmentation'], dryrun=False, error='mask store')
    assert annotation.read_bytes() == b'keep me'
    assert project.get_segmentation_config().resolve_relative_path_from_config('output_masks') == str(archive)
    assert Path(seg.resolve_relative_path_from_config('output_metadata')).is_file()
    assert archive.read_bytes() == original


def test_cleanup_rechecks_the_sibling_after_planning(project):
    from wbfm.utils.segmentation.util.utils_paths import SegmentationOutputs
    outputs = SegmentationOutputs(project)
    backup = Path(outputs.folder) / 'data.zarr'
    zarr.zeros((3, 4), store=str(backup))
    with pytest.raises(ValueError, match='mask store'):
        outputs.remove_leftovers()
    assert zarr.open(str(backup), mode='r').shape == (3, 4)


@pytest.mark.parametrize('template', ALTERNATIVES)
@pytest.mark.parametrize('missing', ['key', 'file'])
def test_behavior_without_segmentation_config(project, template, missing, monkeypatch):
    shutil.copyfile(PACKAGE / 'alternative_project_defaults' / template / 'pipeline.smk', 'pipeline.smk')
    if missing == 'key':
        del project.config['subfolder_configs']['segmentation']
        project.update_self_on_disk()
    else:
        Path(project.get_segmentation_config().absolute_self_path).unlink()

    _finish_behavior_inputs(project, monkeypatch)
    assert {'behavior', 'make_behaviour_figure'} <= _plan('behavior').keys()
    error = 'subfolder_configs.segmentation' if missing == 'key' else 'segment_config.yaml'
    _plan('traces', error=error)
    _plan('segmentation', error=error)


@pytest.mark.parametrize('template', ALTERNATIVES)
def test_behavior_with_truncated_masks_zip(project, template, monkeypatch):
    from wbfm.utils.segmentation.util.utils_paths import optional_segmentation_inputs
    shutil.copyfile(PACKAGE / 'alternative_project_defaults' / template / 'pipeline.smk', 'pipeline.smk')
    root = Path(project.project_dir)
    archive = root / '1-segmentation/masks.zarr.zip'
    archive.write_bytes(b'PK')
    (root / 'dat/bounding_boxes.pickle').touch()
    _finish_behavior_inputs(project, monkeypatch)
    assert 'behavior' in _plan('behavior')
    _plan('segmentation', forcerun=['segmentation'], dryrun=False, error='four-dimensional integer')
    assert archive.read_bytes() == b'PK'
    with pytest.raises(ValueError, match='four-dimensional integer'):
        optional_segmentation_inputs(project)  # Older Snakefiles have no onstart hook.


def _finish_behavior_inputs(project, monkeypatch):
    behavior = Path(project.project_dir) / 'behavior'
    monkeypatch.setattr(ModularProjectConfig, 'get_folders_for_behavior_pipeline',
                        lambda self: tuple(str(behavior / p) for p in
                                           ('raw', 'data', '.', 'background.png', 'bg.btf', 'raw_stack.btf')))
    # Finished behavior inputs keep the dry run independent of external models and cameras.
    for fname in ('skeleton_spline_K__equi_dist_segment_2D_smoothed_signed.csv', 'skeleton_spline_K_signed.csv',
                  'principal_components.csv',
                  'beh_annotation.csv', 'signed_worm_speed.csv', 'turns_annotation.csv', 'hilbert_inst_amplitude.csv'):
        (behavior / fname).touch()


def _finish_preprocessing(project):
    pre = project.get_preprocessing_config()
    for channel in ('red', 'green'):
        fname = f'dat/{channel}.zarr'
        zarr.zeros((2, 1, 3, 4), store=pre.resolve_relative_path(fname), dtype='uint16')
        pre.config[f'preprocessed_{channel}_fname'] = fname
    pre.update_self_on_disk()


@pytest.mark.parametrize('channel', ['red', 'green'])
@pytest.mark.parametrize('suffix', ['', '.zip'])
def test_cleanup_preserves_preprocessed_channel(project, channel, suffix):
    from wbfm.utils.segmentation.util.utils_paths import SegmentationOutputs
    _finish_preprocessing(project)
    seg = project.get_segmentation_config()
    video = f'dat/{channel}.zarr'
    seg.config['output_masks'] = video + suffix
    seg.update_self_on_disk()
    with pytest.raises(ValueError, match='preprocessed'):
        SegmentationOutputs(project).remove_leftovers()
    assert zarr.open_array(str(Path(project.project_dir) / video), mode='r').shape == (2, 1, 3, 4)


@pytest.mark.parametrize('template', ['default'] + ALTERNATIVES)
@pytest.mark.parametrize('absolute_config', [False, True])
def test_symlinked_project_zip_target(project, template, absolute_config):
    root = Path(project.project_dir)
    alias = root.with_name('run')
    alias.symlink_to(root, target_is_directory=True)
    if absolute_config:
        seg = project.get_segmentation_config()
        seg.config['output_masks'] = seg.resolve_relative_path_from_config('output_masks')
        seg.update_self_on_disk()
        project.config['subfolder_configs']['segmentation'] = seg.absolute_self_path
        project.update_self_on_disk()
    if template != 'default':
        shutil.copyfile(PACKAGE / 'alternative_project_defaults' / template / 'pipeline.smk', 'pipeline.smk')
    outputs = [str(alias / '1-segmentation' / p) for p in ('metadata.pickle', 'masks.zarr.zip')]
    jobs = _plan(outputs[1], 'traces', snakefile=alias / 'snakemake/pipeline.smk')
    assert list(jobs['segmentation']['output']) == outputs
    assert set(outputs) <= set(jobs['build_frame_objects']['input'])


@pytest.mark.parametrize('template', ['default'] + ALTERNATIVES)
def test_migrated_finished_traces_are_idle(project, template):
    from wbfm.scripts.hardcoded_protocols.fix_old_projects.zip_raw_segmentation import zip_raw_segmentation_of_project
    if template != 'default':
        shutil.copyfile(PACKAGE / 'alternative_project_defaults' / template / 'pipeline.smk', 'pipeline.smk')
    root = Path(project.project_dir)
    (root / 'dat/bounding_boxes.pickle').touch()
    folder = _finish_segmentation(project.get_segmentation_config(), 'directory')
    _plan('traces')
    # Let Snakemake write its own completion records with the inputs from the legacy-folder DAG.
    import snakemake.workflow
    persistence = snakemake.workflow.workflow.persistence
    for level in persistence.dag.toposorted(set(persistence.dag.needrun_jobs(exclude_finished=False))):
        for job in level:
            for output in job.output:
                Path(output).parent.mkdir(parents=True, exist_ok=True)
                Path(output).touch()
            persistence.finished(job)
    assert _plan('traces') == {}
    alias = root.with_name('run')
    alias.symlink_to(root, target_is_directory=True)
    assert zip_raw_segmentation_of_project(alias / 'project_config.yaml').startswith('zipped')
    assert _plan('traces', str(folder) + '.zip') == {}


def test_default_checks_null_metadata_after_preprocessing(project):
    _finish_preprocessing(project)
    seg = project.get_segmentation_config()
    seg.config['output_metadata'] = None
    seg.update_self_on_disk()
    jobs = _plan('traces')
    assert {'alt_preprocessing', 'segmentation', 'build_frame_objects'} <= jobs.keys()
    assert str(Path(project.project_dir) / '1-segmentation/metadata.pickle') in jobs['segmentation']['output']


@pytest.mark.parametrize('storage', ['directory', 'zip'])
def test_default_traces_preserves_completed_masks_after_config_edit(project, storage):
    _finish_preprocessing(project)
    seg = project.get_segmentation_config()
    _finish_segmentation(seg, storage)
    for key in ('output_masks', 'output_metadata'):
        os.utime(seg.resolve_relative_path_from_config(key), (1e9, 1e9))
    project.update_self_on_disk()
    jobs = _plan('traces')
    assert 'alt_build_frame_objects' in jobs
    assert not {'segmentation', 'alt_segmentation'}.intersection(jobs)


def test_hybrid_masks_do_not_require_local_segmentation(project, monkeypatch):
    from wbfm.utils.projects.finished_project_data import ProjectData
    seg = project.get_segmentation_config()
    Path(seg.resolve_relative_path_from_config('output_metadata')).write_bytes(pickle.dumps({0: []}))
    load_project = ProjectData.load_final_project_data

    def load_hybrid(*args, **kwargs):
        data = load_project(*args, **kwargs)
        data.raw_segmentation = zarr.zeros((1, 1, 3, 4), dtype='uint16')
        return data

    monkeypatch.setattr(ProjectData, 'load_final_project_data', staticmethod(load_hybrid))
    jobs = _plan('traces')
    assert jobs['alt_build_frame_objects']['input'] == [project.absolute_self_path]
    assert 'segmentation' not in jobs


def test_default_releases_parse_time_archives(project, monkeypatch):
    from wbfm.utils.projects import finished_project_data
    seg = project.get_segmentation_config()
    _finish_segmentation(seg, 'zip')
    readers = []

    def read_archive(path):
        array = zarr_reader(path)
        readers.append(array.store.zf)
        return array

    zarr_reader = finished_project_data.zarr_reader_folder_or_zipstore
    monkeypatch.setattr(finished_project_data, 'zarr_reader_folder_or_zipstore', read_archive)
    _plan('traces')
    assert readers and all(reader.fp is None for reader in readers)


@pytest.mark.parametrize('mode', ['2d', '3d'])
@pytest.mark.parametrize('use_defaults', [False, True])
def test_step_one_writes_declared_outputs(project, monkeypatch, mode, use_defaults):
    from wbfm.utils.segmentation.util import utils_pipeline as pipeline
    seg = project.get_segmentation_config()
    seg.config.update(output_masks=None, output_metadata=None, output_folder=None)
    if not use_defaults:
        seg.config.update(output_masks=r'1-segmentation\custom.zarr',
                          output_metadata=r'1-segmentation\custom.pickle', output_folder='1-segmentation')
    seg.update_self_on_disk()
    pre = project.get_preprocessing_config()
    pre.config.update(preprocessed_red_fname='dat/red.zarr', bounding_boxes_fname=None)
    video = zarr.ones((1, 2, 3, 4), store=pre.resolve_relative_path('dat/red.zarr'), dtype='uint16')
    pre.update_self_on_disk()
    jobs = _plan('segmentation')
    root = Path(project.project_dir)
    base = root / '1-segmentation'
    metadata = base / ('metadata.pickle' if use_defaults else 'custom.pickle')
    archive = base / ('masks.zarr.zip' if use_defaults else 'custom.zarr.zip')
    assert set(jobs['segmentation']['output']) == {str(metadata), str(archive)}

    # Run both writers with a known mask in place of neural-network inference.
    def first_volume(frames, mask_fname, *args):
        return zarr.ones(video.shape, store=mask_fname, dtype='uint16')

    monkeypatch.setattr(pipeline, 'initialize_stardist_model', lambda *args: None)
    monkeypatch.setattr(pipeline, f'_do_first_volume{mode}', first_volume)
    monkeypatch.setattr(pipeline, f'_segment_full_video_{mode}', lambda *args: None)
    monkeypatch.chdir(root)
    getattr(pipeline, f'segment_video_using_config_{mode}')(pre, seg, project)
    assert archive.is_file()
    assert 0 in pickle.loads(metadata.read_bytes())
    saved = project.get_segmentation_config()
    assert saved.config['output_masks'] == archive.relative_to(root).as_posix()
    assert saved.config['output_metadata'] == metadata.relative_to(root).as_posix()


def test_cleanup_removes_staging_left_by_interrupted_zip(tmp_path):
    from wbfm.utils.segmentation.util.utils_paths import remove_interrupted_zip_staging
    archive = tmp_path / 'masks.zarr.zip'
    stale_zip = tmp_path / '.wbfm-zip-masks.zarr.zip-abc'
    stale_zip.mkdir()
    (stale_zip / archive.name).write_bytes(b'partial')
    stale_unzip = tmp_path / '.wbfm-unzip-masks.zarr-def'
    (stale_unzip / 'store').mkdir(parents=True)
    other_archive = tmp_path / '.wbfm-unzip-masks-1.zarr-ghi'
    (other_archive / 'store').mkdir(parents=True)
    user_folder = tmp_path / '.wbfm-zip-masks.zarr.zip-notes'
    user_folder.mkdir()
    (user_folder / archive.name).write_bytes(b'x')
    (user_folder / 'notes.txt').write_text('keep')

    remove_interrupted_zip_staging(str(archive))

    assert not stale_zip.exists() and not stale_unzip.exists()
    assert other_archive.exists() and user_folder.exists()


def test_rerun_reclaims_exact_leftover_of_published_zip(project):
    """Step 1 died after publishing the ZIP but before deleting its folder: an identical leftover is reclaimed"""
    from wbfm.utils.segmentation.util.utils_paths import SegmentationOutputs
    seg = project.get_segmentation_config()
    folder = Path(seg.resolve_relative_path_from_config('output_masks'))
    zarr.zeros((2, 1, 3, 4), store=str(folder), dtype='uint16')[:] = 1  # Writes a chunk file
    archive = zip_raw_data_zarr(folder, delete_original=False)
    seg.config['output_masks'] = seg.unresolve_absolute_path(str(archive))
    seg.update_self_on_disk()
    Path(seg.resolve_relative_path_from_config('output_metadata')).write_bytes(pickle.dumps({0: [], 1: []}))
    original = archive.read_bytes()
    (folder / '0.0.0.0').unlink()  # Interrupted rmtree

    SegmentationOutputs(project).remove_leftovers()
    assert not folder.exists() and archive.read_bytes() == original

    zarr.ones((2, 1, 3, 4), store=str(folder), dtype='uint16')
    zarr.open_array(str(folder), mode='r+')[0] = 7  # Differs from the archive: not a leftover of it
    with pytest.raises(ValueError, match='differ'):
        SegmentationOutputs(project).remove_leftovers()
    assert folder.is_dir()


def test_unreadable_borrowed_segmentation_config_defers_the_error(project, monkeypatch):
    from wbfm.utils.segmentation.util.utils_paths import optional_segmentation_inputs

    def unreadable():
        raise PermissionError('segment_config.yaml')

    monkeypatch.setattr(project, 'get_segmentation_config', unreadable)
    outputs, masks, metadata = optional_segmentation_inputs(project)
    assert outputs is None and masks == []
    with pytest.raises(ValueError, match='segment_config.yaml'):
        metadata(None)


def test_default_parses_with_float_labels(project, monkeypatch):
    """E.g. NWB conversions can give float labels: readable, so only a scheduled step 1 refuses them"""
    seg = project.get_segmentation_config()
    folder = Path(seg.resolve_relative_path_from_config('output_masks'))
    zarr.zeros((2, 1, 3, 4), store=str(folder), dtype='float32')[:] = 1
    archive = zip_raw_data_zarr(folder)
    seg.config['output_masks'] = seg.unresolve_absolute_path(str(archive))
    seg.update_self_on_disk()
    _finish_behavior_inputs(project, monkeypatch)
    assert 'behavior' in _plan('behavior')
