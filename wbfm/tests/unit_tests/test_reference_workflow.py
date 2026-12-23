"""Plan the real traces workflow from a clean reference-propagation project."""
from pathlib import Path
import shutil

import pytest
from ruamel.yaml import YAML

from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
from wbfm.utils.projects.project_config_classes import ModularProjectConfig


@pytest.fixture
def workflow_project(tmp_path, monkeypatch):
    from wbfm.utils.general import utils_hardcoded
    sp = make_synthetic_project(tmp_path, num_frames=24)
    monkeypatch.chdir(sp.project_dir / 'snakemake')
    defaults = Path(utils_hardcoded.__file__).parents[1] / 'projects' / 'wbfm_config.yaml'
    monkeypatch.setattr(utils_hardcoded, 'load_hardcoded_neural_network_paths', lambda: YAML().load(defaults))
    return sp


def test_reference_dry_run_keeps_recorded_producers(workflow_project):
    import pickle
    snakemake = pytest.importorskip('snakemake')
    from snakemake.persistence import Persistence
    from wbfm.utils.external.utils_zarr import zip_raw_data_zarr
    sp = workflow_project
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    seg = cfg.get_segmentation_config()
    seg.config.update(segmentation_type='reference_propagation',
                      reference_segmentation_params=dict(segment_volumes=None, write_identity_tracks=False))
    seg.update_self_on_disk()
    archive = str(zip_raw_data_zarr(seg.resolve_relative_path_from_config('output_masks')))
    boxes = sp.project_dir / 'dat/bounding_boxes.pickle'
    boxes.write_bytes(pickle.dumps(None))
    # Touch mode records the real rule code and inputs without executing preprocessing or segmentation.
    rules = ['preprocessing', 'segmentation']
    assert snakemake.snakemake('pipeline.smk', targets=[archive], allowed_rules=rules, forcerun=rules,
                               cores=1, touch=True, no_hooks=True)
    records = Persistence()
    assert records.rule(archive) == 'segmentation' and str(boxes) in records.input(archive)
    assert records.rule(str(boxes)) == 'preprocessing'
    messages = []
    assert snakemake.snakemake('pipeline.smk', targets=[archive], cores=1, dryrun=True,
                               log_handler=[messages.append])
    assert [m['name'] for m in messages if m['level'] == 'job_info'] == []


def test_extraction_rule_passes_allocated_threads_to_ppca(workflow_project, monkeypatch):
    from wbfm.pipeline import traces
    from wbfm.utils.tracklets import postprocess_tracking as ppca
    snakemake = pytest.importorskip('snakemake')
    monkeypatch.setattr(traces, 'make_default_summary_plots_using_config', lambda _: None)
    monkeypatch.setattr(ppca, 'usable_cpus', lambda: 16)
    sizes = []
    executor = ppca.ThreadPoolExecutor

    def pool(size):
        sizes.append(size)
        return executor(size)

    monkeypatch.setattr(ppca, 'ThreadPoolExecutor', pool)
    assert snakemake.snakemake('pipeline.smk', targets=['extract_full_traces'], allowed_rules=['extract_full_traces'],
                               cores=1, force_use_threads=True)
    assert len(sizes) >= 2 and set(sizes) == {1}, sizes


@pytest.fixture
def finished_curation_project(tmp_path, monkeypatch):
    from snakemake import snakemake
    from snakemake.persistence import Persistence
    from wbfm.pipeline import traces
    from wbfm.tests.unit_tests.test_reference_segmentation_tracklets import NUM_FRAMES, _run_step_1

    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=NUM_FRAMES)
    cfg = _run_step_1(sp, monkeypatch)
    monkeypatch.chdir(sp.project_dir / 'snakemake')
    monkeypatch.setenv('WBFM_CONFIG_PATH', str(Path(__file__).parents[2] / 'utils/projects/wbfm_config.yaml'))
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '2')
    monkeypatch.setattr(traces, 'make_default_summary_plots_using_config', lambda _: None)
    green = str(sp.project_dir / '4-traces/green_traces.h5')
    automatic = cfg.get_tracking_config().resolve_relative_path_from_config('final_3d_tracks_df')
    assert snakemake('pipeline.smk', targets=['traces'], cores=1, force_use_threads=True)
    assert automatic in Persistence().input(green)

    # The guide launches 3b outside the workflow directory.
    monkeypatch.chdir(sp.project_dir.parent)
    return cfg


def _curate(cfg, **updates):
    from importlib import import_module
    curation = import_module('wbfm.scripts.postprocessing.3b+update_after_manual_annotation')
    curation.ex.run(config_updates={'project_path': str(cfg.absolute_self_path), **updates})


def _trace_products(cfg):
    from wbfm.utils.segmentation.util.utils_paths import trace_output_paths
    return [Path(p) for p in trace_output_paths(cfg.get_traces_config())]


def _swap_manual_matches(cfg):
    import pandas as pd
    tracking = cfg.get_tracking_config()
    matches = pd.read_pickle(tracking.resolve_relative_path_from_config('global2tracklet_matches_fname'))
    matches['neuron_003'], matches['neuron_004'] = matches['neuron_004'], matches['neuron_003']
    tracking.pickle_data_in_local_project(matches, tracking.config['manual_correction_global2tracklet_fname'])


def test_curation_records_selected_tracks(finished_curation_project, monkeypatch):
    from snakemake import snakemake
    from snakemake.persistence import Persistence
    cfg = finished_curation_project
    automatic = cfg.get_tracking_config().resolve_relative_path_from_config('final_3d_tracks_df')
    _curate(cfg)
    selected = cfg.get_tracking_config().resolve_relative_path_from_config('final_3d_tracks_df')
    assert selected != automatic and Path(selected).is_file()
    monkeypatch.chdir(Path(cfg.project_dir) / 'snakemake')
    messages = []
    assert snakemake('pipeline.smk', targets=['traces'], cores=1, dryrun=True, log_handler=[messages.append])
    # Only the quick check of the left / right IDs, which may have changed
    assert sorted(m['name'] for m in messages if m['level'] == 'job_info') == ['lying_side', 'traces']
    assert all(selected in Persistence().input(str(p)) for p in _trace_products(cfg))


def test_curation_missing_green_keeps_published_traces(finished_curation_project):
    cfg = finished_curation_project
    original = {p: p.read_bytes() for p in _trace_products(cfg)}
    cfg.config['dataset_params']['single_channel'] = False
    cfg.update_self_on_disk()
    prep = cfg.get_preprocessing_config()
    prep.config['preprocessed_green_fname'] = 'dat/missing-green.zarr'
    prep.update_self_on_disk()

    with pytest.raises((FileNotFoundError, RuntimeError)) as error:
        _curate(cfg)
    assert all(p.is_file() and p.read_bytes() == contents for p, contents in original.items())
    assert 'green video is missing' in str(error.value)


@pytest.mark.parametrize('problem', ['lock', 'barlow_tracklets', 'outdated'])
def test_curation_warns_if_workflow_cannot_record(finished_curation_project, monkeypatch, caplog, problem):
    import logging
    import pandas as pd
    from snakemake.persistence import Persistence
    cfg = finished_curation_project
    project = Path(cfg.project_dir)
    workflow = project / 'snakemake'
    products = _trace_products(cfg)
    _swap_manual_matches(cfg)
    expected = pd.read_hdf(products[2])[('neuron_004', 'intensity_image')]
    monkeypatch.chdir(workflow)
    records = {p: Persistence().metadata(str(p)) for p in products}
    if problem == 'lock':
        lock = workflow / '.snakemake/locks/0.output.lock'
        lock.write_text(str(products[2]) + '\n')
    elif problem == 'barlow_tracklets':
        shipped = Path(__file__).parents[2] / 'alternative_project_defaults/barlow_tracklets/pipeline.smk'
        shutil.copyfile(shipped, workflow / 'pipeline.smk')
        # The alternative template loads the site module if its run block is executed.
        ml = project / 'ml'
        ml.write_text('#!/bin/sh\nexit 0\n')
        ml.chmod(0o755)
        import os
        monkeypatch.setenv('PATH', str(project) + os.pathsep + os.environ['PATH'])
    else:
        (workflow / 'pipeline.smk').write_text('rule traces:\n    input: "green_traces.h5"\n')
    monkeypatch.chdir(project.parent)
    logger = logging.getLogger('step_after_manual_annotation')
    logger.addHandler(caplog.handler)
    try:
        _curate(cfg)
    finally:
        logger.removeHandler(caplog.handler)
    assert all(p.is_file() for p in products)
    pd.testing.assert_series_equal(pd.read_hdf(products[2])[('neuron_003', 'intensity_image')], expected,
                                   check_names=False)
    selected = cfg.get_tracking_config().resolve_relative_path_from_config('final_3d_tracks_df')
    assert Path(selected).is_file() and selected not in records[products[2]]['input']
    assert any(r.levelno >= logging.WARNING and 'repeat step 4' in r.getMessage() for r in caplog.records)
    monkeypatch.chdir(workflow)
    assert {p: Persistence().metadata(str(p)) for p in products} == records


def test_debug_curation_keeps_published_traces(finished_curation_project, monkeypatch):
    import pickle
    from snakemake import snakemake
    cfg = finished_curation_project
    marker = Path(cfg.project_dir) / '4-traces/raw_traces_complete.npz'
    original = {p: p.stat().st_mtime_ns for p in [*_trace_products(cfg), marker]}
    _swap_manual_matches(cfg)
    _curate(cfg, DEBUG=True)
    assert {p: p.stat().st_mtime_ns for p in original} == original
    with (marker.parent / 'all_matches.debug.pickle').open('rb') as f:
        preview = pickle.load(f)
    assert list(preview) == [0, 1]
    for matches in preview.values():
        assignment = dict(matches[:, :2])
        assert assignment[3] == 4 and assignment[4] == 3
    monkeypatch.chdir(Path(cfg.project_dir) / 'snakemake')
    messages = []
    assert snakemake('pipeline.smk', targets=['traces'], cores=1, dryrun=True, log_handler=[messages.append])
    assert not [m for m in messages if m['level'] == 'job_info']


def test_workflow_logs_detected_project_folder(workflow_project, caplog):
    import logging
    from snakemake import snakemake
    with caplog.at_level(logging.INFO):
        assert snakemake('pipeline.smk', targets=['traces'], dryrun=True, cores=1,
                         allowed_rules=['traces', 'extract_full_traces', 'lying_side'])
    assert f'Detected project folder: {workflow_project.project_dir}' in caplog.messages


@pytest.mark.parametrize('profile', ['long_video', 'short_video'])
def test_alt_segmentation_allocation_matches_segmentation(profile):
    folder = Path(__file__).parents[2] / 'alternative_project_defaults' / profile
    config = YAML().load(folder / 'cluster_config.yaml')
    expected = {**config['__default__'], **config['segmentation']}
    actual = {**config['__default__'], **config.get('alt_segmentation', {})}
    for resource in ('time', 'cpus_per_task', 'mem'):
        assert actual[resource] == expected[resource]


@pytest.mark.parametrize('mode', [['-n'], ['-c'], []], ids=['dry-run', 'local', 'cluster'])
def test_runme_forwards_rerun_triggers(tmp_path, monkeypatch, mode):
    import os
    import subprocess
    launcher = Path(__file__).parents[2] / 'new_project_defaults/snakemake/RUNME.sh'
    stub = tmp_path / 'snakemake'
    stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > arguments\n')
    stub.chmod(0o755)
    # Keep the launcher's temporary SLURM status script in the test directory.
    mktemp = tmp_path / 'mktemp'
    mktemp.write_text('#!/bin/sh\necho "$PWD/slurm_status"\n')
    mktemp.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    triggers = ['--rerun-triggers', 'mtime', 'params', 'software-env']
    subprocess.run(['bash', str(launcher), *mode, '-s', 'traces', *triggers], cwd=tmp_path, check=True)
    args = (tmp_path / 'arguments').read_text().splitlines()
    start = args.index('--rerun-triggers')
    assert args[0] == 'traces' and args[start:start + len(triggers)] == triggers


@pytest.mark.parametrize('identity_tracks,single_reference', [(True, False), (False, False), (True, True)])
@pytest.mark.parametrize('custom_masks', [True, False])
def test_reference_traces_dag(tmp_path, monkeypatch, identity_tracks, single_reference, custom_masks):
    snakemake = pytest.importorskip('snakemake')
    from wbfm.utils.general import utils_hardcoded

    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=3)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    seg = cfg.get_segmentation_config()
    seg.config.update(segmentation_type='reference_propagation',
                      reference_segmentation_params={'write_identity_tracks': identity_tracks})
    if single_reference:
        seg.config['reference_segmentation_params']['segment_volumes'] = None
    tracking = cfg.get_tracking_config()
    automatic = Path(tracking.resolve_relative_path_from_config('final_3d_tracks_df'))
    selected = None
    if custom_masks and identity_tracks:
        # The GUI/step 4 can select an imputed table even while final_3d_tracks_df names the automatic table.
        selected = automatic.with_name('imputed.h5')
        automatic.rename(selected)
        tracking.config.update(missing_data_imputed_df=str(selected), precedence_tracks=['imputed', 'automatic'])
        tracking.update_self_on_disk()
    else:
        automatic.unlink()
    shutil.rmtree(seg.resolve_relative_path_from_config('output_masks'))
    Path(seg.resolve_relative_path_from_config('output_metadata')).unlink()
    if custom_masks:
        seg.config.update(output_masks='1-segmentation/custom_masks.zarr',
                          output_metadata='1-segmentation/custom_metadata.pickle')
    seg.update_self_on_disk()
    snake_dir = sp.project_dir / 'snakemake'
    monkeypatch.chdir(snake_dir)
    defaults = Path(utils_hardcoded.__file__).parents[1] / 'projects' / 'wbfm_config.yaml'
    monkeypatch.setattr(utils_hardcoded, 'load_hardcoded_neural_network_paths', lambda: YAML().load(defaults))
    jobs = []
    manifest = str(sp.project_dir / '1-segmentation/reference_segmentation/segments.npz')

    def record(msg):
        if msg['level'] == 'job_info':
            jobs.append(msg['name'])
            if msg['name'] == 'extract_full_traces':
                assert (manifest in msg['input']) == (not single_reference)
                if selected is not None:
                    assert str(selected) in msg['input']
            if msg['name'] in ('segmentation', 'alt_segmentation'):
                assert (manifest in msg['output']) == (not single_reference)
                assert seg.resolve_relative_path_from_config('output_masks') + '.zip' in msg['output']
                assert seg.resolve_relative_path_from_config('output_metadata') in msg['output']
    assert snakemake.snakemake(str(snake_dir / 'pipeline.smk'), targets=['traces'], cores=1,
                               dryrun=True, log_handler=[record])
    assert 'extract_full_traces' in jobs
    assert 'alt_segmentation' in jobs
    assert 'alt_preprocessing' not in jobs and 'preprocessing' not in jobs
    legacy = {'match_frame_pairs', 'postprocess_matches_to_tracklets', 'combine_tracking_and_tracklets', 'tracking'}
    assert legacy.intersection(jobs) == (set() if identity_tracks else legacy)


@pytest.mark.parametrize('borrow_config', [False, True], ids=['borrowed-filenames', 'borrowed-config'])
def test_refresh_migrates_borrower_input_records(finished_curation_project, monkeypatch, tmp_path, borrow_config):
    from snakemake import snakemake
    from snakemake.persistence import Persistence
    from wbfm.scripts.hardcoded_protocols.fix_old_projects.zip_raw_segmentation import zip_raw_segmentation_of_project
    from wbfm.utils.projects.utils_project import refresh_snakemake_folder
    from wbfm.tests.unit_tests.test_segmentation_zarr_zip import _use_package_project_defaults
    _use_package_project_defaults(monkeypatch)
    cfg = finished_curation_project
    owner = make_synthetic_project(tmp_path, project_name='owner', num_frames=30)
    owner_cfg = ModularProjectConfig(str(owner.project_config_fname)).get_segmentation_config()
    owner_cfg.config.update(segmentation_type='reference_propagation',
                            reference_segmentation_params={'segment_volumes': None})
    owner_cfg.update_self_on_disk()
    masks = owner_cfg.resolve_relative_path_from_config('output_masks')
    if borrow_config:
        cfg.config['subfolder_configs']['segmentation'] = str(owner_cfg.absolute_self_path)
        cfg.update_self_on_disk()
    else:
        seg = cfg.get_segmentation_config()
        seg.config.update(output_masks=masks,
                          output_metadata=owner_cfg.resolve_relative_path_from_config('output_metadata'))
        seg.update_self_on_disk()
    # A curated table belongs to the borrower and has no upstream tracking rule.
    track = cfg.get_tracking_config()
    automatic = Path(track.resolve_relative_path_from_config('final_3d_tracks_df'))
    selected = automatic.with_name('combined_3d_tracks-1.h5')
    shutil.copyfile(automatic, selected)
    track.config['final_3d_tracks_df'] = str(selected)
    track.update_self_on_disk()
    monkeypatch.chdir(Path(cfg.project_dir) / 'snakemake')
    rule = 'extract_full_traces'
    assert snakemake('pipeline.smk', targets=[rule], allowed_rules=[rule], forcetargets=True, touch=True, cores=1)
    products = _trace_products(cfg)
    assert all(masks in Persistence().input(str(p)) for p in products)

    assert zip_raw_segmentation_of_project(owner.project_config_fname).startswith('zipped')
    archive = Path(masks + '.zip')
    import os
    metadata = Path(owner_cfg.resolve_relative_path_from_config('output_metadata'))
    # The owner's migration would backdate the ZIP to this timestamp if run again for stale records.
    os.utime(metadata, (1e9, 1e9))
    protected = [archive, Path(owner_cfg.absolute_self_path), metadata]
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in protected}
    with pytest.raises(RuntimeError, match='records.*zip_raw_segmentation --target'):
        refresh_snakemake_folder(cfg.project_dir, verbose=0)
    zip_raw_segmentation_of_project(cfg.absolute_self_path)
    refresh_snakemake_folder(cfg.project_dir, verbose=0)
    assert {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in protected} == before
    assert all(str(archive) in Persistence().input(str(p)) for p in products)
    messages = []
    assert snakemake('pipeline.smk', targets=['traces'], dryrun=True, cores=1, log_handler=[messages.append])
    assert not [m for m in messages if m['level'] == 'job_info']


@pytest.mark.parametrize('storage,shared_training', [('zip', False), ('directory', False), ('missing', False),
                                                   ('zip', True), ('filenames', False)])
def test_borrowed_segmentation_is_only_an_input(tmp_path, monkeypatch, storage, shared_training):
    import numpy as np
    import pandas as pd
    from wbfm.utils.external.utils_zarr import zip_raw_data_zarr
    from wbfm.utils.general import utils_hardcoded
    snakemake = pytest.importorskip('snakemake')
    borrower = make_synthetic_project(tmp_path, project_name='project', num_frames=3)
    owner = make_synthetic_project(tmp_path, project_name='project_owner', num_frames=3)
    cfg = ModularProjectConfig(str(borrower.project_config_fname))
    source = ModularProjectConfig(str(owner.project_config_fname))
    seg = source.get_segmentation_config()
    seg.config.update(segmentation_type='reference_propagation')
    seg.update_self_on_disk()
    if storage == 'filenames':
        local_seg = cfg.get_segmentation_config()
        local_seg.config.update(segmentation_type='reference_propagation',
                                output_masks=seg.resolve_relative_path_from_config('output_masks'),
                                output_metadata=seg.resolve_relative_path_from_config('output_metadata'))
        local_seg.update_self_on_disk()
    else:
        cfg.config['subfolder_configs']['segmentation'] = str(seg.absolute_self_path)
    if shared_training:
        train = source.get_training_config()
        cfg.config['subfolder_configs']['training_data'] = train.absolute_self_path
        tracklets = owner.project_dir / '2-training_data/all_tracklets.pickle'
        pd.DataFrame({'owner': [1]}).to_pickle(tracklets)
        original_tracklets = tracklets.read_bytes()
    cfg.update_self_on_disk()
    masks = Path(seg.resolve_relative_path_from_config('output_masks'))
    if storage != 'directory':
        masks = zip_raw_data_zarr(masks)
    if storage == 'missing':
        masks.unlink()
    metadata = Path(seg.resolve_relative_path_from_config('output_metadata'))
    refdir = masks.parent / 'reference_segmentation'
    refdir.mkdir()
    manifest = refdir / 'segments.npz'
    import zarr
    from wbfm.tests.unit_tests.test_reference_segmentation_subpixel import _write_run
    _write_run(refdir / 'segment_00', owner.masks[0], np.zeros((3, 6, 2)))
    run_masks = 'segment_00/masks_shared.zarr'
    zarr.save(str(refdir / run_masks), owner.masks)
    np.savez(manifest, bounds=[[0, 3, 0, 3]], ranges=[[0, 3]], n_global=6, n_total=3,
             segment_masks=[run_masks], global_of_00=np.arange(7), blend_traces=True)
    stitched = refdir / 'tracks_stitched.h5'
    automatic = Path(cfg.get_tracking_config().resolve_relative_path_from_config('final_3d_tracks_df'))
    automatic.rename(stitched)
    # A borrower must be able to use a finished project even with an older Snakefile.
    (owner.project_dir / 'snakemake/pipeline.smk').write_text('masks=directory("1-segmentation/masks.zarr")')
    snake_dir = borrower.project_dir / 'snakemake'
    monkeypatch.chdir(snake_dir)
    defaults = Path(utils_hardcoded.__file__).parents[1] / 'projects' / 'wbfm_config.yaml'
    monkeypatch.setattr(utils_hardcoded, 'load_hardcoded_neural_network_paths', lambda: YAML().load(defaults))
    jobs = {}

    def record(msg):
        if msg['level'] == 'job_info':
            jobs[msg['name']] = msg
            assert not any(owner.project_dir in Path(f).parents for f in msg['output'])

    success = snakemake.snakemake(str(snake_dir / 'pipeline.smk'), targets=['traces'], cores=1,
                                  dryrun=True, log_handler=[record])
    assert success == (storage != 'missing')
    assert not {'segmentation', 'alt_segmentation'}.intersection(jobs)
    if success:
        inputs = set(jobs['restore_reference_tracks']['input'])
        assert {str(masks), str(metadata), str(manifest), str(stitched)} <= inputs
        assert {str(masks), str(metadata), str(manifest)} <= set(jobs['extract_full_traces']['input'])
        assert snakemake.snakemake(str(snake_dir / 'pipeline.smk'), targets=['restore_reference_tracks'],
                                   cores=1, force_use_threads=True)
        if shared_training:
            from wbfm.utils.segmentation.util.utils_reference_segmentation import (
                restore_reference_tracks_using_config, write_reference_tracklets_using_config)
            write_reference_tracklets_using_config(cfg)
            assert tracklets.read_bytes() == original_tracklets
            marker = refdir / 'step1.incomplete'
            marker.touch()
            with pytest.raises(ValueError, match='rerun step 1'):
                restore_reference_tracks_using_config(cfg, jobs['restore_reference_tracks']['output'])
            with pytest.raises(ValueError, match='rerun step 1'):
                write_reference_tracklets_using_config(cfg)
            before = automatic.stat().st_mtime_ns
            assert not snakemake.snakemake(str(snake_dir / 'pipeline.smk'), targets=['restore_reference_tracks'],
                                           forcerun=['restore_reference_tracks'], cores=1, force_use_threads=True)
            assert automatic.stat().st_mtime_ns == before
            marker.unlink()
            assert str(tracklets) in inputs
            assert tracklets.read_bytes() == original_tracklets
        from types import SimpleNamespace
        from wbfm.pipeline.traces import _check_reference_step1
        _check_reference_step1(SimpleNamespace(project_config=cfg, num_frames=3))
        pd.testing.assert_frame_equal(pd.read_hdf(automatic), pd.read_hdf(stitched))
        assert all(Path(path).is_file() for path in jobs['restore_reference_tracks']['output'])


@pytest.mark.parametrize('rule', ['segmentation', 'alt_segmentation', 'extract_full_traces', 'missing_preprocessing', 'unscheduled_preprocessing'])
def test_scheduled_recovery_checks_before_output_removal(tmp_path, monkeypatch, caplog, rule):
    import pickle
    import pandas as pd
    from wbfm.tests.unit_tests.test_reference_segmentation_subpixel import _two_runs
    from wbfm.utils.external.utils_zarr import zip_raw_data_zarr
    from wbfm.utils.general import utils_hardcoded
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import run_provenance, write_run_provenance
    snakemake = pytest.importorskip('snakemake')
    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=20)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    seg = cfg.get_segmentation_config()
    seg.config.update(segmentation_type='reference_propagation', reference_segmentation_params={'segment_volumes': 10})
    seg.update_self_on_disk()
    archive = zip_raw_data_zarr(seg.resolve_relative_path_from_config('output_masks'))
    metadata = Path(seg.resolve_relative_path_from_config('output_metadata'))
    refdir = archive.parent / 'reference_segmentation'
    _two_runs(tmp_path)[0].rename(refdir)
    tracks = Path(cfg.get_tracking_config().resolve_relative_path_from_config('final_3d_tracks_df'))
    shutil.copyfile(tracks, refdir / 'tracks_stitched.h5')
    # Complete all rule outputs so that only the requested rule is forced.
    (sp.project_dir / 'dat/bounding_boxes.pickle').write_bytes(pickle.dumps(None))
    pd.DataFrame().to_pickle(sp.project_dir / '2-training_data/all_tracklets.pickle')
    (sp.project_dir / '3-tracking/global2tracklet.pickle').write_bytes(pickle.dumps({}))
    protected = [archive, metadata, refdir / 'segments.npz', tracks]
    if rule == 'extract_full_traces':
        shutil.rmtree(refdir / 'segment_01/masks_shared.zarr')
        folder = sp.project_dir / '4-traces'
        matches = folder / 'all_matches.pickle'
        matches.write_bytes(pickle.dumps({}))
        protected.append(matches)
        for name in ['red_traces.h5', 'green_traces.h5']:
            pd.DataFrame({'curated': [1]}).to_hdf(folder / name, key='df')
            protected.append(folder / name)
        shutil.copyfile(archive, folder / 'reindexed_masks.zarr.zip')
        protected.append(folder / 'reindexed_masks.zarr.zip')
    else:
        run = refdir / 'segment_00'
        shutil.copyfile(tracks, run / 'tracks.h5')
        shutil.copyfile(run / 'masks_ref_shared.npy', run / 'masks_ref.npy')
        video = cfg.get_preprocessing_class().get_path_to_preprocessed_data()
        write_run_provenance(run, run_provenance(video, 0, 20, dict(max_objects=999)))
    originals = {p: p.read_bytes() for p in protected}
    snake_dir = sp.project_dir / 'snakemake'
    monkeypatch.chdir(snake_dir)
    defaults = Path(utils_hardcoded.__file__).parents[1] / 'projects' / 'wbfm_config.yaml'
    monkeypatch.setattr(utils_hardcoded, 'load_hardcoded_neural_network_paths', lambda: YAML().load(defaults))
    messages = []
    if rule == 'missing_preprocessing':
        import sys
        from unittest.mock import Mock
        shutil.rmtree(video)
        (sp.project_dir / 'dat/bounding_boxes.pickle').unlink()
        preprocessing = Mock()
        preprocessing.ex.run.side_effect = RuntimeError('preprocessing started')
        monkeypatch.setitem(sys.modules, 'wbfm.scripts.0b-preprocess_working_copy_of_data', preprocessing)
        assert not snakemake.snakemake(str(snake_dir / 'pipeline.smk'), targets=['segmentation'],
                                       forcerun=['segmentation'], cores=1, force_use_threads=True)
        preprocessing.ex.run.assert_called_once()
        assert 'Skipping reference run cache check' in caplog.text
        return
    if rule == 'unscheduled_preprocessing':
        shutil.rmtree(video)
        rule = 'segmentation'
        diagnostic = 'preprocessed'
    else:
        diagnostic = 'Incomplete reference segmentation' if rule == 'extract_full_traces' else 'other settings'
    assert not snakemake.snakemake(str(snake_dir / 'pipeline.smk'), targets=[rule], forcerun=[rule],
                                   cores=1, force_use_threads=True, log_handler=[messages.append])
    assert all(p.is_file() and p.read_bytes() == data for p, data in originals.items())
    assert any(diagnostic in str(msg) for msg in messages)


def test_borrowed_traces_are_inputs(tmp_path, monkeypatch):
    import pandas as pd
    import snakemake
    from wbfm.pipeline import traces
    owner = make_synthetic_project(tmp_path, project_name='owner', num_frames=3)
    borrower = make_synthetic_project(tmp_path, project_name='borrower', num_frames=3)
    cfg = ModularProjectConfig(str(borrower.project_config_fname))
    folder = owner.project_dir / '4-traces'
    cfg.config['subfolder_configs']['traces'] = str(folder / 'traces_config.yaml')
    cfg.update_self_on_disk()
    for name in ('red_traces.h5', 'green_traces.h5'):
        pd.DataFrame(index=range(3)).to_hdf(folder / name, key='df')
    pd.to_pickle({}, folder / 'all_matches.pickle')
    (folder / 'paper_traces.h5').touch()
    import zarr
    with zarr.ZipStore(str(folder / 'reindexed_masks.zarr.zip'), mode='w') as store:
        zarr.zeros((3, 1, 2, 2), store=store)
    protected = {p: p.read_bytes() for p in folder.iterdir() if p.is_file()}
    for entry in (traces.full_step_4_make_traces_from_config, traces.finish_step_4_paper_traces):
        with pytest.raises(ValueError, match='outside.*project|borrowed'):
            entry(cfg)
        assert all(p.read_bytes() == data for p, data in protected.items())
    snake_dir = borrower.project_dir / 'snakemake'
    monkeypatch.chdir(snake_dir)
    jobs = []
    assert snakemake.snakemake(str(snake_dir / 'pipeline.smk'), targets=['traces'], cores=1,
                               dryrun=True, log_handler=[jobs.append])
    assert not any(msg.get('name') == 'extract_full_traces' for msg in jobs)
    (folder / 'green_traces.h5').unlink()
    assert not snakemake.snakemake(str(snake_dir / 'pipeline.smk'), targets=['traces'], cores=1, dryrun=True)
