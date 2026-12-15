import os
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wbfm.pipeline import traces
from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
from wbfm.utils.general.preprocessing.utils_preprocessing import PreprocessingSettings
from wbfm.utils.projects.finished_project_data import PAPER_TRACE_FILENAMES, ProjectData
from wbfm.utils.projects.project_config_classes import ModularProjectConfig


@pytest.fixture
def completed_project(tmp_path):
    sp = make_synthetic_project(tmp_path, num_frames=24, shape_xy=(24, 24))
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True, make_paper_traces=False)
    prep = cfg.get_preprocessing_config()
    prep.config.update(preprocessed_red_fname=None, preprocessed_green_fname=None)
    prep.update_self_on_disk()
    cfg.config['deprecated_dataset_params']['num_frames'] = None
    cfg.update_self_on_disk()
    return ModularProjectConfig(str(sp.project_config_fname))


@pytest.mark.parametrize('limit,expected', [(None, 24), (20, 20), (30, 24)])
def test_paper_retry_uses_raw_hdf_frame_count(completed_project, monkeypatch, limit, expected):
    cfg = completed_project
    cfg.config['dataset_params']['num_frames'] = limit
    cache = Path(cfg.project_dir) / '.cache'
    (cache / 'paper_traces_f20.h5').touch()

    def offline(*args, **kwargs):
        raise PermissionError('NDTiff index is inaccessible')
    monkeypatch.setattr(PreprocessingSettings, 'open_raw_data_as_4d_dask', offline)

    traces.finish_step_4_paper_traces(cfg)
    for name in PAPER_TRACE_FILENAMES:
        paper = pd.read_hdf(Path(cfg.project_dir) / '4-traces' / name)
        pd.testing.assert_frame_equal(paper, pd.read_hdf(cache / name))
        assert paper.shape == (expected, 6)
        np.testing.assert_allclose(paper.index, np.arange(expected) / 3.5)
    assert pd.read_hdf(cache / 'paper_traces_r20.h5').shape == (expected, 6)
    assert not (cache / 'paper_traces_f20.h5').exists()


def test_paper_retry_limits_empty_traces(completed_project):
    cfg = completed_project
    cfg.config['dataset_params']['num_frames'] = 5
    folder = Path(cfg.project_dir) / '4-traces'
    for channel in ('red', 'green'):
        pd.DataFrame(index=range(10, 34)).to_hdf(folder / f'{channel}_traces.h5', key='df', mode='w')
    traces.finish_step_4_paper_traces(cfg)
    paper = pd.read_hdf(folder / 'paper_traces.h5')
    assert paper.shape == (5, 0)
    np.testing.assert_allclose(paper.index, np.arange(5) / 3.5)


@pytest.mark.parametrize('failure', ['calculation', 'write', 'publication'])
def test_failed_paper_retry_restores_full_cache(completed_project, monkeypatch, failure):
    cfg = completed_project
    cache = Path(cfg.project_dir) / '.cache'
    folder = Path(cfg.project_dir) / '4-traces'
    # Include the inactive mode and PPCA mask, both cleared by paper recalculation.
    cache_names = (*PAPER_TRACE_FILENAMES, 'paper_traces_r20.h5', 'paper_traces_f20.h5',
                   'paper_traces_residual.h5', 'paper_traces_global.h5', 'paper_traces_global_1.h5')
    for name in cache_names:
        pd.DataFrame({'old': [name]}).to_hdf(cache / name, key='df')
    np.save(cache / 'invalid_indices.npy', np.array([3]))
    (cache / 'paper_traces_before_curation.h5').write_bytes(b'curated')
    for name in PAPER_TRACE_FILENAMES:
        (folder / name).write_bytes((cache / name).read_bytes())
    paths = [*cache.iterdir(), *(folder / name for name in PAPER_TRACE_FILENAMES)]
    before = {path: path.read_bytes() for path in paths}

    def fail(project):
        Path(project.data_cacher.paper_traces_cache_fname_r20()).write_bytes(b'partial')
        assert (cache / 'paper_traces_r20.h5').read_bytes() == before[cache / 'paper_traces_r20.h5']
        raise OSError('paper calculation interrupted')

    to_hdf = pd.DataFrame.to_hdf

    def fail_write(table, path, *args, **kwargs):
        if Path(path).name == 'paper_traces_r20.h5':
            Path(path).write_bytes(b'partial')
            raise PermissionError('paper write interrupted')
        return to_hdf(table, path, *args, **kwargs)

    fail_next_publication = True

    def fail_publish(replace):
        def replace_unless_interrupted(src, dest, *args, **kwargs):
            nonlocal fail_next_publication
            if fail_next_publication and Path(dest) == cache / 'paper_traces_residual.h5':
                fail_next_publication = False  # Allow rollback to restore the previous file.
                raise OSError('paper publication interrupted')
            return replace(src, dest, *args, **kwargs)
        return replace_unless_interrupted

    if failure == 'calculation':
        monkeypatch.setattr(ProjectData, 'calc_all_paper_traces', fail)
    elif failure == 'write':
        monkeypatch.setattr(pd.DataFrame, 'to_hdf', fail_write)
    else:
        # A previous interruption can leave both the old cache and an incomplete replacement.
        old = cache / 'paper_traces_global.h5'
        old.replace(cache / 'paper_traces_global.h5.previous')
        old.write_bytes(b'partial')
        # On Python 3.8 pathlib captures os.replace at import time.
        monkeypatch.setattr(os, 'replace', fail_publish(os.replace))
        monkeypatch.setattr(Path, 'replace', fail_publish(Path.replace))
    with pytest.raises(OSError, match=f'paper {failure} interrupted'):
        traces.finish_step_4_paper_traces(cfg)
    for path, data in before.items():
        assert path.is_file() and path.read_bytes() == data, path
    assert set(cache.iterdir()) == {path for path in before if path.parent == cache}


def test_refresh_without_videos_and_check_only(completed_project):
    script = Path(traces.__file__).parents[1] / 'scripts/postprocessing/4+refresh_paper_trace_cache.py'
    refresh = runpy.run_path(str(script))['ex']
    root = Path(completed_project.project_dir)
    options = {'project_path': str(root / 'project_config.yaml')}
    # A configured video may have been archived, leaving an unusable store behind.
    prep = completed_project.get_preprocessing_config()
    (root / 'dat/archived.zarr.zip').touch()
    prep.config['preprocessed_red_fname'] = 'dat/archived.zarr.zip'
    prep.update_self_on_disk()
    residual = root / '.cache/paper_traces_residual.h5'
    residual.write_bytes(b'old variant')
    refresh.run(config_updates={**options, 'check_only': True})
    assert residual.read_bytes() == b'old variant'
    assert not (root / '4-traces/paper_traces.h5').exists()
    refresh.run(config_updates=options)
    assert pd.read_hdf(residual).shape == (24, 6)
    assert np.ptp(pd.read_hdf(root / '4-traces/paper_traces.h5').iloc[:, 0]) > 0.1


def test_failed_refresh_preserves_finished_variants(completed_project):
    cfg = completed_project
    root = Path(cfg.project_dir)
    traces.finish_step_4_paper_traces(cfg)
    paths = [*root.glob('.cache/paper_traces*.h5'), *root.glob('4-traces/paper_traces*.h5')]
    before = {path: path.read_bytes() for path in paths}
    prep = cfg.get_preprocessing_config()
    prep.config.update(preprocessed_red_fname='dat/red.zarr', preprocessed_green_fname='dat/green.zarr')
    prep.update_self_on_disk()
    for channel in ('red', 'green'):
        path = root / '4-traces' / f'{channel}_traces.h5'
        # Every trace calculation needs the measured intensity (positions can also come from the tracks)
        pd.read_hdf(path).drop('intensity_image', level=1, axis=1).to_hdf(path, key='df', mode='w')
    script = Path(traces.__file__).parents[1] / 'scripts/postprocessing/4+refresh_paper_trace_cache.py'
    with pytest.raises((KeyError, ValueError)):
        runpy.run_path(str(script))['ex'].run(config_updates={'project_path': str(root / 'project_config.yaml')})
    for path, data in before.items():
        assert path.is_file() and path.read_bytes() == data, path


def test_frame_limit_interpolates_in_range_ppca_outliers(tmp_path):
    frames, limit = 60, 48
    sp = make_synthetic_project(tmp_path, num_frames=frames, shape_xy=(24, 24))
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    np.random.seed(123)
    traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True, make_paper_traces=False)
    folder = sp.project_dir / '4-traces'
    red = pd.read_hdf(folder / 'red_traces.h5')
    # A low-dimensional trajectory with occasional large tracking errors.
    rng = np.random.default_rng(42)
    n = len(sp.neuron_names)
    xyz = rng.normal(50, 10, (n, 3)) + rng.normal(0, .3, (frames, n, 3))
    xyz += np.einsum('tr,rnc->tnc', rng.normal(size=(frames, 3)), rng.normal(size=(3, n, 3)))
    outliers = rng.random((frames, n)) < .05
    xyz[outliers] += rng.normal(0, 30, (outliers.sum(), 3))
    for j, name in enumerate(sp.neuron_names):
        for i, coord in enumerate(('x', 'y', 'z')):
            red[name, coord] = xyz[:, j, i]
    red.to_hdf(folder / 'red_traces.h5', key='df', mode='w')
    cfg.config['dataset_params']['num_frames'] = limit
    traces.finish_step_4_paper_traces(cfg, cpu_limit=2)
    mask = np.load(sp.project_dir / '.cache/invalid_indices.npy')[:limit]
    assert (mask & outliers[:limit]).any()
    unmasked = pd.read_hdf(folder / 'paper_traces_no_interpolation.h5')
    expected = unmasked.mask(mask).interpolate()
    expected = expected.fillna(expected.mean())
    pd.testing.assert_frame_equal(pd.read_hdf(folder / 'paper_traces.h5'), expected)


def test_paper_retry_uses_local_volume_calibration(completed_project, monkeypatch):
    cfg = completed_project
    cfg.config['red_fname'] = str(Path(cfg.project_dir) / 'microscope/recording_Ch0')
    cfg.config['physical_units']['volumes_per_second'] = 2.5
    cfg.update_self_on_disk()

    def offline(self):
        raise PermissionError('microscope config.yaml is inaccessible')
    monkeypatch.setattr(ModularProjectConfig, 'get_remote_raw_data_config_filename', offline)
    traces.finish_step_4_paper_traces(ModularProjectConfig(str(Path(cfg.project_dir) / 'project_config.yaml')))
    paper = pd.read_hdf(Path(cfg.project_dir) / '4-traces/paper_traces.h5')
    np.testing.assert_allclose(paper.index, np.arange(24) / 2.5)
    assert np.ptp(paper.iloc[:, 0]) > 0.1


@pytest.mark.parametrize('replace_raw', [False, True])
def test_interrupted_publication_after_failed_retry(completed_project, monkeypatch, replace_raw):
    cfg = completed_project
    root = Path(cfg.project_dir)
    folder = root / '4-traces'
    traces.finish_step_4_paper_traces(cfg)
    paths = [*folder.glob('paper_traces*.h5'), *(root / '.cache').glob('paper_traces*.h5')]
    original = {p: p.read_bytes() for p in paths}
    for path in paths:
        path.replace(path.with_suffix('.h5.previous'))
    # Some, but not all, of the staged replacements have been published.
    (folder / 'paper_traces.h5').write_bytes(b'partial')
    (root / '.cache/paper_traces.h5').write_bytes(b'partial')

    def fail(_):
        raise OSError('calculation failed')
    monkeypatch.setattr(traces, 'calc_paper_traces_using_config', fail)
    if replace_raw:
        prep = cfg.get_preprocessing_config()
        prep.config.update(preprocessed_red_fname='dat/red.zarr', preprocessed_green_fname='dat/green.zarr')
        prep.update_self_on_disk()
        cfg.config['dataset_params']['num_frames'] = 16
        cfg.update_self_on_disk()
        monkeypatch.setattr(traces, 'make_default_summary_plots_using_config', lambda _: None)
        traces.full_step_4_make_traces_from_config(ModularProjectConfig(str(root / 'project_config.yaml')),
                                                   allow_only_global_tracker=True)
        assert len(pd.read_hdf(folder / 'red_traces.h5')) == 16
        assert not any(path.exists() for path in paths)
    else:
        with pytest.raises(OSError, match='calculation failed'):
            traces.finish_step_4_paper_traces(cfg)
        for path, content in original.items():
            assert path.is_file() and path.read_bytes() == content, path
    assert not any(path.with_suffix('.h5.previous').exists() for path in paths)


def test_overlapping_retries_preserve_successful_publication(completed_project):
    from multiprocessing import get_context
    from unittest.mock import patch
    root = Path(completed_project.project_dir)
    cfg_path = str(root / 'project_config.yaml')
    for color in ('red', 'green'):
        pd.DataFrame(index=range(24)).to_hdf(root / '4-traces' / f'{color}_traces.h5', key='df', mode='w')
    ctx = get_context('fork')
    calculating, attempting, overlapping, release, published = (ctx.Event() for _ in range(5))
    calculate = traces.calc_paper_traces_using_config

    def succeed():
        def hold(project):
            calculating.set()
            assert release.wait(20)
            calculate(project)
        with patch.object(traces, 'calc_paper_traces_using_config', hold):
            traces.finish_step_4_paper_traces(ModularProjectConfig(cfg_path))
        published.set()

    def fail():
        def interrupt(_):
            overlapping.set()
            assert published.wait(20)
            raise OSError('second calculation failed')
        attempting.set()
        with patch.object(traces, 'calc_paper_traces_using_config', interrupt):
            with pytest.raises(OSError):
                traces.finish_step_4_paper_traces(ModularProjectConfig(cfg_path))

    first, second = ctx.Process(target=succeed), ctx.Process(target=fail)
    first.start()
    try:
        assert calculating.wait(20)
        second.start()
        assert attempting.wait(20)
        overlapping.wait(1)  # Give an unprotected writer time to enter the calculation.
        release.set()
        for process in (first, second):
            process.join(30)
            assert process.exitcode == 0
    finally:
        release.set()
        for process in (first, second):
            if process.is_alive():
                process.kill()
                process.join()
    for name in PAPER_TRACE_FILENAMES:
        table = pd.read_hdf(root / '4-traces' / name)
        pd.testing.assert_frame_equal(table, pd.read_hdf(root / '.cache' / name))
        assert table.shape == (24, 0)


def test_documented_background_transfer_reproduces_borrowed_traces(completed_project, tmp_path):
    import shutil
    owner = completed_project
    src = Path(owner.project_dir) / '4-traces'
    # Legacy HDFs require the guide's manual calibration transfer.
    for channel in ('red', 'green'):
        with pd.HDFStore(src / f'{channel}_traces.h5', mode='a') as store:
            del store.get_storer('df_with_missing').attrs.background_per_pixel
    traces.finish_step_4_paper_traces(owner)
    sp = make_synthetic_project(tmp_path, project_name='borrower', num_frames=24, background_per_pixel=74)
    borrower = ModularProjectConfig(str(sp.project_config_fname))
    dest = sp.project_dir / '4-traces'
    tc = borrower.get_traces_config()
    for channel in ('red', 'green'):
        tc.config['traces'][channel] = str(src / f'{channel}_traces.h5')
    tc.config['reference_traces'] = {'offset': 74}
    tc.update_self_on_disk()
    shutil.copyfile(src / 'raw_traces_complete.npz', dest / 'raw_traces_complete.npz')

    # Apply the guide's calibration example to the selected raw sums.
    guide = Path(traces.__file__).parents[2] / 'docs/immobilized_reference_segmentation.md'
    borrowing = guide.read_text().partition('### Borrowing raw HDFs')[2]
    example = borrowing.partition('```python\n')[2].partition('```')[0]
    exec(example, {'owner': owner, 'borrower': borrower})
    traces.finish_step_4_paper_traces(ModularProjectConfig(str(sp.project_config_fname)))
    pd.testing.assert_frame_equal(pd.read_hdf(dest / 'paper_traces.h5'), pd.read_hdf(src / 'paper_traces.h5'))


@pytest.mark.parametrize('mode', ['direct', 'refreshed', 'full'])
def test_extraction_refreshes_video_paths_and_calibration(tmp_path, mode):
    import zarr
    sp = make_synthetic_project(tmp_path, num_frames=12, shape_xy=(24, 24))
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    if mode != 'full':
        traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True, make_paper_traces=False)
    cached = ProjectData.load_final_project_data(cfg)
    assert cached.background_per_pixel == 75
    pre = ModularProjectConfig(str(sp.project_config_fname)).get_preprocessing_config()
    offsets = {'red': 0, 'green': 60}
    for channel, offset in offsets.items():
        path = f'dat/new_{channel}.zarr'
        zarr.save_array(str(sp.project_dir / path), np.full(cached.red_data.shape, offset + 11, dtype='uint16'))
        pre.config[f'preprocessed_{channel}_fname'] = path
    pre.config.update(background_subtraction_applied=True, background_offsets=offsets)
    pre.update_self_on_disk()
    if mode == 'refreshed':
        traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True, make_paper_traces=False)
    if mode != 'full':
        traces.extract_traces_using_config(cached)
    else:
        traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True, make_paper_traces=False)
    project = ProjectData.load_final_project_data(str(sp.project_config_fname))
    assert project.background_per_pixel == offsets
    for channel in offsets:
        _, y = project.calculate_traces(channel, 'integration', sp.neuron_names[0], bleach_correct=False)
        np.testing.assert_allclose(y, 11 * getattr(project, f'{channel}_traces')[sp.neuron_names[0]].area)


def test_single_channel_extraction_uses_green_offset_when_red_is_missing(tmp_path):
    import zarr
    sp = make_synthetic_project(tmp_path, num_frames=12, shape_xy=(24, 24))
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    cfg.config['dataset_params']['single_channel'] = True
    cfg.update_self_on_disk()
    pre = cfg.get_preprocessing_config()
    pre.config.update(preprocessed_red_fname=None, background_offsets={'red': 0, 'green': 60})
    pre.update_self_on_disk()
    zarr.open(str(sp.project_dir / 'dat/green.zarr'), mode='r+')[:] = 71
    traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True, make_paper_traces=False)
    project = ProjectData.load_final_project_data(str(sp.project_config_fname))
    for channel in ('red', 'green'):
        table = getattr(project, f'{channel}_traces')
        assert table.attrs['background_per_pixel'] == 60
        _, y = project.calculate_traces(channel, 'integration', sp.neuron_names[0], bleach_correct=False)
        np.testing.assert_allclose(y, 11 * table[sp.neuron_names[0]].area)


@pytest.mark.parametrize('same_config', [False, True])
def test_direct_extraction_reopens_replaced_archives_with_shared_config(tmp_path, same_config):
    import zarr
    from wbfm.utils.external.utils_zarr import zip_raw_data_zarr

    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=12, shape_xy=(24, 24))
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    path = sp.project_dir / 'dat/data.zarr'
    shape = zarr.open(str(path), mode='r').shape
    archive = str(zip_raw_data_zarr(path))
    prep = cfg.get_preprocessing_class()
    prep.cfg_preprocessing.config.update(preprocessed_red_fname=archive, preprocessed_green_fname=archive)
    prep.cfg_preprocessing.update_self_on_disk()
    traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True, make_paper_traces=False)
    cached = ProjectData.load_final_project_data(cfg)
    prep = cfg.get_preprocessing_class()
    if not same_config:
        prep.record_background_subtraction(None)
    offset = 75 if same_config else 43
    zarr.save_array(str(path), np.full(shape, offset + 11, dtype='uint16'))
    zip_raw_data_zarr(path)
    if not same_config:
        prep.record_background_subtraction(True, {'red': offset, 'green': offset})
    traces.extract_traces_using_config(cached)
    project = ProjectData.load_final_project_data(str(sp.project_config_fname))
    _, y = project.calculate_traces('red', 'integration', sp.neuron_names[0], bleach_correct=False)
    np.testing.assert_allclose(y, 11 * project.red_traces[sp.neuron_names[0]].area)


def test_direct_extraction_rejects_borrowed_trace_config(completed_project, tmp_path):
    owner = completed_project
    sp = make_synthetic_project(tmp_path, project_name='borrower', num_frames=24, shape_xy=(24, 24),
                                background_per_pixel=51)
    borrower = ModularProjectConfig(str(sp.project_config_fname))
    borrower.config['subfolder_configs']['traces'] = str(owner.get_traces_config().absolute_self_path)
    borrower.update_self_on_disk()
    project = ProjectData.load_final_project_data(borrower)
    outputs = [Path(owner.project_dir) / f'4-traces/{channel}_traces.h5' for channel in ('red', 'green')]
    before = [path.read_bytes() for path in outputs]
    with traces._trace_output_lock(owner):
        with pytest.raises(ValueError, match='Cannot write borrowed trace outputs'):
            traces.extract_traces_using_config(project)
    assert [path.read_bytes() for path in outputs] == before


def test_direct_extraction_uses_fallback_from_zipped_video_config(tmp_path):
    from wbfm.pipeline.project_initialization import zip_zarr_using_config

    sp = make_synthetic_project(tmp_path, num_frames=12, shape_xy=(24, 24))
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True, make_paper_traces=False)
    cached = cfg.get_preprocessing_class()
    assert cached.reset_background_per_pixel == 75
    pre = cfg.get_preprocessing_config()
    pre.config.update(reset_background_per_pixel=51, background_offsets=None)
    pre.update_self_on_disk()
    zip_zarr_using_config(cached)
    traces.extract_traces_using_config(ProjectData.load_final_project_data(cfg))
    loaded = ProjectData.load_final_project_data(str(sp.project_config_fname))
    for table in (loaded.red_traces, loaded.green_traces):
        assert table.attrs['background_per_pixel'] == 51


def test_inaccessible_optional_video_allows_reading_traces(completed_project, tmp_path, caplog, monkeypatch):
    private = tmp_path / 'private/red.zarr'
    pre = completed_project.get_preprocessing_config()
    pre.config['preprocessed_red_fname'] = str(private)
    pre.update_self_on_disk()
    stat = Path.stat

    def restricted_stat(path, *args, **kwargs):
        if path == private:
            raise PermissionError("No access to shared directory")
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'stat', restricted_stat)
    project = ProjectData.load_final_project_data(completed_project)
    assert project.red_data is None
    assert project.red_traces is not None
    assert str(private) in caplog.text
    with pytest.raises(FileNotFoundError, match='red video is missing'):
        traces.extract_traces_using_config(project)


def test_extract_from_read_only_borrowed_preprocessing(tmp_path):
    owner = make_synthetic_project(tmp_path, num_frames=12, shape_xy=(24, 24), background_per_pixel=51)
    local = make_synthetic_project(tmp_path, project_name='borrower', num_frames=12, shape_xy=(24, 24))
    prep = owner.project_dir / 'dat/preprocessing_config.yaml'
    cfg = ModularProjectConfig(str(local.project_config_fname))
    cfg.config['subfolder_configs']['preprocessing'] = str(prep)
    cfg.update_self_on_disk()
    prep.chmod(0o444)
    prep.parent.chmod(0o555)
    try:
        traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True, make_paper_traces=False)
        traces.extract_traces_using_config(ProjectData.load_final_project_data(cfg))
        assert ProjectData.load_final_project_data(str(local.project_config_fname)).background_per_pixel == 51
        assert (local.project_dir / '4-traces/green_traces.h5').is_file()
        assert not prep.with_suffix('.lock').exists()
    finally:
        prep.parent.chmod(0o755)
        prep.chmod(0o644)


@pytest.mark.parametrize('direct', [False, True])
def test_measurement_excludes_concurrent_preprocessing(tmp_path, monkeypatch, direct):
    from wbfm.utils.general.preprocessing.utils_preprocessing import preprocessing_writer

    sp = make_synthetic_project(tmp_path, num_frames=12, shape_xy=(24, 24))
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    other = ModularProjectConfig(str(sp.project_config_fname))
    if direct:
        traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True, make_paper_traces=False)
    measure = traces.region_props_all_volumes
    calls = []

    def competing_writer(**kwargs):
        with pytest.raises(RuntimeError, match='preprocessing.*in progress'):
            with preprocessing_writer(other):
                pass
        with pytest.raises(TimeoutError, match='paper-traces'):
            traces.extract_traces_using_config(ProjectData.load_final_project_data(other))
        calls.append(True)
        return measure(**kwargs)

    monkeypatch.setattr(traces, 'region_props_all_volumes', competing_writer)

    def extract():
        if direct:
            traces.extract_traces_using_config(ProjectData.load_final_project_data(cfg))
        else:
            traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True, make_paper_traces=False)

    extract()
    assert calls
    green = sp.project_dir / '4-traces/green_traces.h5'
    previous = green.read_bytes()
    with preprocessing_writer(other):
        with pytest.raises(RuntimeError, match='preprocessing.*in progress'):
            extract()
    assert green.read_bytes() == previous


def test_extracted_offsets_follow_hdfs_across_reruns_and_borrowing(tmp_path, monkeypatch):
    sp = make_synthetic_project(tmp_path, num_frames=12, shape_xy=(24, 24))
    owner = ModularProjectConfig(str(sp.project_config_fname))
    pre = owner.get_preprocessing_config()
    offsets = {'red': 0, 'green': 60}
    pre.config.update(background_subtraction_applied=True, background_offsets=offsets)
    pre.update_self_on_disk()
    traces.full_step_4_make_traces_from_config(owner, allow_only_global_tracker=True, make_paper_traces=False)

    def check_calibration(project):
        assert project.background_per_pixel == offsets
        name = sp.neuron_names[0]
        for channel, offset in offsets.items():
            frame = getattr(project, f'{channel}_traces')[name]
            _, y = project.calculate_traces(channel, 'integration', name, bleach_correct=False)
            np.testing.assert_allclose(y, frame.intensity_image - offset * frame.area)

    # Both an interrupted rerun and a successful change leave these measurements untouched.
    for current in (None, {'red': 40, 'green': 50}):
        pre.config.update(background_offsets=current, background_subtraction_applied=True if current else None)
        pre.update_self_on_disk()
        check_calibration(ProjectData.load_final_project_data(str(sp.project_config_fname)))

    other = make_synthetic_project(tmp_path, project_name='borrower', num_frames=12, background_per_pixel=74)
    borrower = ModularProjectConfig(str(other.project_config_fname))
    tc = borrower.get_traces_config()
    tc.config['traces']['subtracted_offsets'] = {'red': 74, 'green': 74}  # From the borrower's own extraction.
    for channel in offsets:
        tc.config['traces'][channel] = str(sp.project_dir / '4-traces' / f'{channel}_traces.h5')
    tc.update_self_on_disk()
    check_calibration(ProjectData.load_final_project_data(borrower))
    monkeypatch.setattr(traces, 'calc_paper_traces_using_config', check_calibration)
    traces.finish_step_4_paper_traces(borrower)

    # A new extraction using only the red video must calibrate both copies from the current red channel.
    owner = ModularProjectConfig(str(sp.project_config_fname))
    owner.config['dataset_params']['single_channel'] = True
    owner.update_self_on_disk()
    traces.full_step_4_make_traces_from_config(owner, allow_only_global_tracker=True, make_paper_traces=False)
    assert ProjectData.load_final_project_data(owner).background_per_pixel == 40


def test_invalid_trace_offset_is_not_replaced_by_config(completed_project):
    with pd.HDFStore(Path(completed_project.project_dir) / '4-traces/red_traces.h5', mode='a') as store:
        store.get_storer('df_with_missing').attrs.background_per_pixel = np.nan
    with pytest.raises(ValueError, match='Invalid background_per_pixel.*red_traces.h5'):
        traces.finish_step_4_paper_traces(completed_project)
