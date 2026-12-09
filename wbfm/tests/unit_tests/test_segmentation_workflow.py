"""Dry-run the traces DAG from each shipped Snakefile on a small project."""
import pickle
import shutil
from pathlib import Path

import pytest
import zarr
from ruamel.yaml import YAML

from wbfm.utils.external.utils_zarr import zip_raw_data_zarr
from wbfm.utils.general import utils_hardcoded
from wbfm.utils.projects.project_config_classes import ModularProjectConfig


PACKAGE = Path(__file__).resolve().parents[2]


@pytest.fixture(params=['default', 'barlow_tracklets', 'non_equidistant_kymograph'])
def workflow(request, tmp_path, monkeypatch):
    root = tmp_path / 'project'
    shutil.copytree(PACKAGE / 'new_project_defaults', root)
    monkeypatch.chdir(root / 'snakemake')
    if request.param != 'default':
        shutil.copyfile(PACKAGE / 'alternative_project_defaults' / request.param / 'pipeline.smk', 'pipeline.smk')
    monkeypatch.setattr(utils_hardcoded, 'load_hardcoded_neural_network_paths',
                        lambda: YAML().load(PACKAGE / 'utils/projects/wbfm_config.yaml'))
    (root / 'behavior/raw_data_config.yaml').write_text('ventral: left\nflyback_saved: true\n')
    cfg = ModularProjectConfig(str(root / 'project_config.yaml'))
    cfg.config['physical_units']['volumes_per_second'] = 3.5
    cfg.update_self_on_disk()
    return request.param, cfg.get_segmentation_config()


def dry_run(*targets):
    import snakemake
    jobs = {}

    def record(event):
        if event['level'] == 'job_info':
            jobs[event['name']] = event

    assert snakemake.snakemake(str(Path.cwd() / 'pipeline.smk'), targets=list(targets),
                               dryrun=True, cores=1, log_handler=[record])
    return jobs


def finish_segmentation(seg, storage):
    folder = Path(seg.resolve_relative_path_from_config('output_masks'))
    zarr.zeros((2, 1, 3, 4), store=str(folder), dtype='uint16')
    if storage == 'zip':
        archive = zip_raw_data_zarr(folder)
        seg.config['output_masks'] = seg.unresolve_absolute_path(str(archive))
        seg.update_self_on_disk()
    Path(seg.resolve_relative_path_from_config('output_metadata')).write_bytes(pickle.dumps({0: [], 1: []}))
    return folder


@pytest.mark.parametrize('storage', ['fresh', 'folder', 'zip'])
@pytest.mark.parametrize('segmentation_type', ['2d', '3d'])
def test_traces_jobs(workflow, segmentation_type, storage):
    template, seg = workflow
    seg.config['segmentation_type'] = segmentation_type
    seg.update_self_on_disk()
    if storage != 'fresh':
        finish_segmentation(seg, storage)

    jobs = dry_run('traces')
    expected = {'traces', 'extract_full_traces', 'combine_tracking_and_tracklets', 'tracking',
                'postprocess_matches_to_tracklets', 'match_frame_pairs'}
    if storage == 'fresh':
        expected.update(['preprocessing', 'segmentation'])
    frames_rule = 'alt_build_frame_objects' if template == 'default' and storage != 'fresh' else 'build_frame_objects'
    assert set(jobs) == expected | {frames_rule}
    archive = str(Path(seg.project_dir) / '1-segmentation/masks.zarr.zip')
    consumers = (frames_rule, 'match_frame_pairs') if template != 'default' else (frames_rule,)
    for rule in consumers:
        if rule == 'alt_build_frame_objects':
            continue
        assert seg.resolve_relative_path_from_config('output_metadata') in jobs[rule]['input']
        assert (archive in jobs[rule]['input']) == (storage != 'folder')


@pytest.mark.parametrize('postprocessed', [False, True])
def test_rebuild_legacy_folder_with_tracklets(workflow, postprocessed):
    template, seg = workflow
    folder = finish_segmentation(seg, 'folder')
    if postprocessed:
        seg.config['output_masks'] = '1-segmentation/masks-1.zarr'
        zarr.zeros((2, 1, 3, 4), store=seg.resolve_relative_path_from_config('output_masks'), dtype='uint16')
        seg.update_self_on_disk()
    archive = str(folder) + '.zip'
    metadata = seg.resolve_relative_path_from_config('output_metadata')
    jobs = dry_run('traces', archive, 'build_frame_objects')
    assert set(jobs['segmentation']['output']) == {metadata, archive}
    assert metadata in jobs['build_frame_objects']['input']
    if template != 'default':
        assert metadata in jobs['match_frame_pairs']['input']
    assert all(str(folder) not in job['input'] for job in jobs.values())
