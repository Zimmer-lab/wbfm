"""Dry-run the project Snakefiles against small local segmentation stores."""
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


def _plan(*targets, **kwargs):
    snakemake = pytest.importorskip('snakemake')
    jobs = {}

    def record(msg):
        if msg['level'] == 'job_info':
            jobs[msg['name']] = msg

    assert snakemake.snakemake(str(Path.cwd() / 'pipeline.smk'), targets=list(targets), cores=1,
                               dryrun=True, log_handler=[record], **kwargs)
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
def test_freely_moving_traces_dag(project, segmentation_type, storage):
    seg = project.get_segmentation_config()
    seg.config['segmentation_type'] = segmentation_type
    seg.update_self_on_disk()
    if storage != 'fresh':
        folder = _finish_segmentation(seg, storage)

    jobs = _plan('traces')
    assert {'tracking', 'match_frame_pairs', 'combine_tracking_and_tracklets', 'extract_full_traces'} <= jobs.keys()
    if storage == 'fresh':
        assert {'preprocessing', 'segmentation', 'build_frame_objects'} <= jobs.keys()
    else:
        assert 'alt_build_frame_objects' in jobs
        assert not {'segmentation', 'alt_segmentation'}.intersection(jobs)
        # Also plan a single invocation that rebuilds step 1 and runs traces.
        jobs = _plan('segmentation', 'traces', forcerun=['segmentation'])
        assert {'segmentation', 'extract_full_traces'} <= jobs.keys()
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
    assert not partial_folder.exists()
    assert not partial_archive.exists()
    expected = {str(folder) + '.zip', str(folder.with_suffix('.pickle'))}
    assert set(jobs['segmentation']['output']) == expected
    assert expected <= set(jobs['build_frame_objects']['input'])


@pytest.mark.parametrize('template', ['default'] + ALTERNATIVES)
def test_borrowed_masks_are_never_workflow_outputs(project, template):
    if template != 'default':
        shutil.copyfile(PACKAGE / 'alternative_project_defaults' / template / 'pipeline.smk', 'pipeline.smk')
    root = Path(project.project_dir)
    owner = root.with_name('owner')
    shutil.copytree(root, owner)
    seg = ModularProjectConfig(str(owner)).get_segmentation_config()
    _finish_segmentation(seg, 'directory')
    project.config['subfolder_configs']['segmentation'] = seg.absolute_self_path
    project.update_self_on_disk()
    jobs = _plan('traces')
    assert 'extract_full_traces' in jobs
    assert not {'segmentation', 'alt_segmentation'}.intersection(jobs)
    assert all(owner not in Path(out).parents for job in jobs.values() for out in job['output'])
