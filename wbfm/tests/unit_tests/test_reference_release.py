"""Release contracts at the project entry points, before expensive registration and extraction."""
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import zarr
from ruamel.yaml import YAML

from wbfm.utils.segmentation.util import utils_reference_segmentation as ref


@pytest.fixture
def inputs(tmp_path):
    red = np.arange(5 * 4 * 12 * 12, dtype=np.uint16).reshape(5, 4, 12, 12)
    zarr.save(str(tmp_path / 'red.zarr'), red)
    zarr.save(str(tmp_path / 'green.zarr'), red)
    prep = SimpleNamespace(get_path_to_preprocessed_data=lambda red_not_green: 'red.zarr' if red_not_green else 'green.zarr')
    project = SimpleNamespace(config={'dataset_params': {}}, project_dir=tmp_path, logger=logging.getLogger('preflight'),
                              is_single_channel=False, get_preprocessing_class=lambda: prep, num_frames=None,
                              start_volume=0)
    segment = SimpleNamespace(config={'segmentation_params': {}, 'reference_segmentation_params': {}})
    return segment, project


@pytest.mark.parametrize('key,value', [
    ('segment_volumes', 0), ('segment_volumes', -2), ('segment_volumes', 1.5), ('segment_volumes', False),
    ('segment_parallel_runs', 0), ('segment_parallel_runs', True), ('segment_parallel_runs', 2.5),
    ('segment_parallel_runs', 'automatic'), ('segment_overlap', -1), ('max_number_of_objects', 0), ('n_workers', 0), ('segment_carry_runs', -1),
    ('track_z', 'false'), ('contact_gap', 'false'), ('write_identity_tracks', 1), ('segment_link_gated', 1),
    ('segment_shared_cut_overlaps', 'true'), ('flow_refine', 'no'), ('flow_z_edge', 'pad'),
    ('anchor', 'end'), ('motion_model', 'rigid'), ('flow_z_interp', 'spline'), ('flow_slab_mode', 'linked'),
    ('flow_chain', 'cycle'), ('segment_shared_centre', 'mid'), ('segment_shared_centre_tol', -1),
    ('segment_shared_max_dev', [1, 2]), ('segment_link_reid', ['bad']), ('segment_min_iou', float('nan')),
])
def test_bad_options_fail_at_preflight(inputs, key, value):
    seg, project = inputs
    seg.config['reference_segmentation_params'][key] = value
    with pytest.raises(ValueError, match=key):
        ref.segment_video_using_reference(None, seg, project)


@pytest.mark.parametrize('patch, xy_shape', [(1, (12, 12)), (8, (1, 1))])
def test_preflight_rejects_single_sample_matching_patch(inputs, patch, xy_shape):
    seg, project = inputs
    project.is_single_channel = True
    zarr.save(str(project.project_dir / 'red.zarr'), np.ones((5, 1, *xy_shape), np.uint16))
    seg.config['reference_segmentation_params']['flow_mask_patch'] = patch
    with pytest.raises(ValueError, match='flow_mask_patch'):
        ref.preflight_reference_segmentation(seg, project)


def test_unknown_key_suggests_actual_spelling_and_lists_known_keys(inputs):
    seg, project = inputs
    seg.config['reference_segmentation_params'] = {'segmnt_overlap': 20}
    with pytest.raises(ValueError, match=r"segmnt_overlap.*Close matches: .*segment_overlap.*Known keys: .*track_z"):
        ref.preflight_reference_segmentation(seg, project)
    seg.config['reference_segmentation_params'] = {'segment_blend_traces': False}
    with pytest.raises(ValueError, match='no longer supported'):
        ref.preflight_reference_segmentation(seg, project)


@pytest.mark.parametrize('green_key,section', [('segment_and_track_on_green_channel', 'dataset_params'),
                                               ('segment_on_green', 'segmentation_params'), ('segment_on_green', 'dataset_params')])
def test_channel_selection_and_conflict(inputs, green_key, section):
    seg, project = inputs
    (project if section == 'dataset_params' else seg).config[section][green_key] = True
    assert ref.preflight_reference_segmentation(seg, project)[1].endswith('green.zarr')
    seg.config['segmentation_params']['sum_red_and_green_channels'] = True
    with pytest.raises(ValueError, match='sum_red_and_green_channels conflicts'):
        ref.preflight_reference_segmentation(seg, project)


def test_summed_preflight_uses_the_combined_float_scale(inputs):
    seg, project = inputs
    seg.config['segmentation_params']['sum_red_and_green_channels'] = True
    red = np.arange(5 * 4 * 12 * 12, dtype=np.float32).reshape(5, 4, 12, 12)
    zarr.save(str(project.project_dir / 'red.zarr'), red)
    zarr.save(str(project.project_dir / 'green.zarr'), 2 * red)
    _, _, _, scale = ref.preflight_reference_segmentation(seg, project)
    mips = (3 * red).max(axis=1)
    bright = np.percentile(mips, 99.9, axis=(1, 2))
    background = np.median(mips, axis=(1, 2))
    assert scale == pytest.approx(np.median(bright - background) / 255)


def test_channel_metadata_and_single_channel(inputs):
    seg, project = inputs
    seg.config['segmentation_params']['sum_red_and_green_channels'] = 'false'
    with pytest.raises(ValueError, match='YAML boolean'):
        ref.preflight_reference_segmentation(seg, project)
    seg.config['segmentation_params'].clear()
    other = project.project_dir / 'green.zarr'
    other.rename(other.with_suffix('.original'))
    with pytest.raises(FileNotFoundError, match='preprocessed green'):
        ref.preflight_reference_segmentation(seg, project)
    project.is_single_channel = True
    assert ref.preflight_reference_segmentation(seg, project)[1].endswith('red.zarr')
    project.is_single_channel = False
    zarr.save(str(other), np.ones((5, 1, 2, 1)))
    with pytest.raises(ValueError, match='channel shapes differ'):
        ref.preflight_reference_segmentation(seg, project)


@pytest.mark.parametrize('frames', [0, -1, 6, 2.5, True])
def test_frame_range(inputs, frames):
    seg, project = inputs
    project.num_frames = frames
    with pytest.raises(ValueError, match='num_frames.*1 to 5'):
        ref.preflight_reference_segmentation(seg, project)


def test_start_volume_and_valid_prefix(inputs):
    seg, project = inputs
    seg.config['reference_segmentation_params']['segment_volumes'] = None
    project.config['deprecated_dataset_params'] = {'start_volume': 1}
    with pytest.raises(ValueError, match='Set start_volume to 0'):
        ref.preflight_reference_segmentation(seg, project)
    project.config['deprecated_dataset_params'].clear()
    project.num_frames = 3
    assert ref.preflight_reference_segmentation(seg, project)[2:] == (3, None)


def test_debug_frame_range_is_persistent(inputs):
    seg, project = inputs
    project.is_single_channel = True
    zarr.save(str(project.project_dir / 'red.zarr'), np.zeros((51, 2, 4, 4), dtype='uint16'))
    with pytest.raises(ValueError, match='DEBUG.*step 4'):
        ref.preflight_reference_segmentation(seg, project, debug=True)
    project.num_frames = 10
    assert ref.preflight_reference_segmentation(seg, project, debug=True)[2] == 10


def test_blank_samples(inputs, caplog):
    seg, project = inputs
    red = zarr.open(str(project.project_dir / 'red.zarr'), mode='a')
    red[0] = 0
    red[2, 1] = 0
    red[4] = np.full(red.shape[1:], 70, dtype=red.dtype)
    red[4, 1, 3, 5] = 71
    with caplog.at_level(logging.WARNING):
        ref.preflight_reference_segmentation(seg, project)
    assert 'Blank sampled red volume 0' in caplog.text
    assert 'Blank interior z plane(s) [1] in sampled red volume 2' in caplog.text
    assert 'Near-empty red reference signal in sampled volume 4' in caplog.text


@pytest.mark.parametrize('tile_size', [32, 96])
def test_normalized_float_tile_thresholds(inputs, tile_size):
    """Cover both the tiled detector and the small-crop fallback with normalized float intensities."""
    from scipy.ndimage import gaussian_filter
    seg, project = inputs
    project.is_single_channel = True
    field = np.zeros((96, 96))
    if tile_size == 32:
        field[38:55:12, 38:55:12] = 9000     # one bright tile, many background pixels
    else:
        field[15::12, 15::12] = 9000          # dense crop needs the high-frequency noise fallback
    mip = gaussian_filter(field, 1.5).astype(np.uint16)
    grid = ref.TileGrid((3, *mip.shape), size=tile_size, stride=tile_size)
    # Ordinary integer acquisition: no scale override is passed to the historical detector.
    assert ref.preflight_reference_segmentation(seg, project)[3] is None
    expected = ref.active_tiles_2d(mip.astype('f4'), grid)
    assert expected.any()
    normalized = mip.astype('f4') / mip.max()
    zarr.save(str(project.project_dir / 'red.zarr'), np.broadcast_to(normalized, (5, 3, *mip.shape)).copy())
    unit = ref.preflight_reference_segmentation(seg, project)[3]
    assert not ref.active_tiles_2d(normalized, grid).any()
    np.testing.assert_array_equal(ref.active_tiles_2d(normalized, grid, intensity_unit=unit), expected)


def test_production_and_short_presets():
    root = Path(ref.__file__).parents[3]
    load = YAML(typ='safe').load
    production = load(root / 'alternative_project_defaults/immobilized_reference/segment_config.yaml')
    short = load(root / 'scripts/hardcoded_protocols/tests/immobilized_reference/segment_config.yaml')
    assert production['segmentation_type'] == short['segmentation_type'] == 'reference_propagation'
    assert production['reference_segmentation_params'] == dict(segment_volumes=150, segment_overlap=150,
        segment_shared_centre='chain_tight', segment_shared_centre_tol=.75, segment_carry_runs=0, max_number_of_objects=220)
    assert short['reference_segmentation_params'] == dict(segment_volumes=20, segment_overlap=20)
    assert load(root / 'new_project_defaults/1-segmentation/segment_config.yaml')['segmentation_type'] == '3d'


@pytest.mark.parametrize('damage', ['missing manifest', 'truncated manifest', 'missing bounds', 'missing identity map',
                                     'missing ranges', 'missing last run', 'missing run masks', 'missing motion',
                                     'missing mask_shifts', 'missing shared shape', 'wrong frame count',
                                     'empty shifts', 'invalid motion', 'invalid shared shape', 'invalid shifts shape',
                                     'missing ok', 'truncated stitched tracks'])
def test_step4_refuses_incomplete_step1(tmp_path, damage):
    from wbfm.pipeline.traces import _check_reference_step1
    from wbfm.tests.unit_tests.test_reference_segmentation_subpixel import _two_runs
    d, red, _, _, _, _ = _two_runs(tmp_path)
    pd.DataFrame(index=range(len(red))).to_hdf(d / 'tracks_stitched.h5', key='df')
    manifest = d / 'segments.npz'
    with np.load(manifest) as f:
        data = dict(f)
    seg = SimpleNamespace(config=dict(segmentation_type='reference_propagation', output_folder='.'),
                          resolve_relative_path=lambda *a, **k: d.parent)
    if d.name != 'reference_segmentation':
        d = d.rename(d.with_name('reference_segmentation'))
        manifest = d / 'segments.npz'
    cfg = SimpleNamespace(get_segmentation_config=lambda: seg, get_traces_config=lambda: SimpleNamespace(config={}),
                          start_volume=0)
    project = SimpleNamespace(project_config=cfg, num_frames=len(red))
    _check_reference_step1(project)
    if damage == 'missing manifest':
        manifest.unlink()
    elif damage == 'truncated manifest':
        manifest.write_bytes(b'PK')
    elif damage == 'missing run masks':
        Path(d / str(data['segment_masks'][0])).rename(d / 'saved-masks.zarr')
    elif damage.startswith('missing ') and damage.split()[-1] in ('motion', 'mask_shifts', 'shape'):
        name = {'shape': 'masks_ref_shared.npy', 'motion': 'motion.npz', 'mask_shifts': 'mask_shifts.npz'}[damage.split()[-1]]
        (d / 'segment_00' / name).unlink()
    elif damage == 'empty shifts':
        (d / 'segment_00/mask_shifts.npz').write_bytes(b'')
    elif damage == 'invalid motion':
        np.savez(d / 'segment_00/motion.npz', start=[0, 1])
    elif damage == 'invalid shared shape':
        np.savez_compressed(d / 'segment_00/masks_ref_shared.npz', labels=np.ones((2, 2)))
    elif damage in ('invalid shifts shape', 'missing ok'):
        path = d / 'segment_00/mask_shifts.npz'
        with np.load(path) as archive:
            arrays = dict(archive)
        if damage == 'missing ok':
            del arrays['ok']
        else:
            arrays['shifts'] = arrays['shifts'][:, :, :1]
        np.savez(path, **arrays)
    elif damage == 'truncated stitched tracks':
        (d / 'tracks_stitched.h5').write_bytes(b'')
    else:
        if damage == 'wrong frame count':
            project.num_frames += 1
        elif damage == 'missing last run':
            data['segment_masks'] = data['segment_masks'][:-1]
        else:
            del data[{'missing bounds': 'bounds', 'missing identity map': 'global_of_01', 'missing ranges': 'ranges'}[damage]]
        np.savez(manifest, **data)
    with pytest.raises(ValueError, match='Incomplete reference segmentation.*rerun step 1'):
        _check_reference_step1(project)


def test_explicit_single_reference_compatibility_and_displayed_masks(tmp_path, monkeypatch, caplog):
    from wbfm.tests.unit_tests.test_reference_segmentation_subpixel import _fake_project
    from wbfm.pipeline.traces import _blend_reference_segment_traces, _check_reference_step1
    project = _fake_project(tmp_path, dict(placement='rounded', voxels='per_volume', crossfade=False, offset=None))
    monkeypatch.setattr(ref, 'reference_segmentation_dir', lambda *_: tmp_path)
    qc = []
    red = pd.DataFrame({'stitched': [1234]})
    with caplog.at_level(logging.INFO):
        assert _blend_reference_segment_traces(project, red, red, (), 0, qc=qc)[0] is red
        assert qc[0]['crossfade'] is False
        (tmp_path / 'segments.npz').unlink()
        project.project_config.get_segmentation_config().config['reference_segmentation_params']['segment_volumes'] = None
        _check_reference_step1(project)
        assert _blend_reference_segment_traces(project, red, red, (), 0)[0] is red
    assert 'Single-reference compatibility' in caplog.text


@pytest.mark.parametrize('reference', [True, False])
def test_gui_trace_progress_depends_on_actual_outputs(tmp_path, monkeypatch, reference):
    from wbfm.gui import progress_gui as gui
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=3)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    seg = cfg.get_segmentation_config()
    seg.config['segmentation_type'] = 'reference_propagation' if reference else '3d'
    seg.update_self_on_disk()
    ui = Mock(cfg=cfg)
    monkeypatch.setattr(gui, 'check_all_needed_data_for_step', lambda *args, **kwargs: True)
    gui.UiMainWindow.check_project_status(ui)
    ui.tracesProgress.setValue.assert_called_with(0)
    for name in ('red_traces.h5', 'green_traces.h5'):
        (sp.project_dir / '4-traces' / name).touch()
    gui.UiMainWindow.check_project_status(ui)
    ui.tracesProgress.setValue.assert_called_with(100)
    (sp.project_dir / '4-traces/raw_traces_complete.partial.npz').touch()
    gui.UiMainWindow.check_project_status(ui)
    ui.tracesProgress.setValue.assert_called_with(0)


@pytest.mark.parametrize('fail_copy', [True, False])
def test_paper_cleanup_preserves_user_saved_traces(tmp_path, monkeypatch, fail_copy):
    from wbfm.pipeline import traces
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=5)
    cfg = ModularProjectConfig(str(sp.project_config_fname), log_to_file=True)
    logger = cfg.setup_logger('step_4.log')
    folder = sp.project_dir / '4-traces'
    for name in ('paper_traces.h5', 'paper_traces_red.h5', 'paper_traces_green.h5', 'paper_traces_no_interpolation.h5'):
        (folder / name).write_bytes(b'old run')

    saved = folder / 'paper_traces_before_curation.h5'
    saved.write_bytes(b'curated')
    def copy(_):
        assert set(folder.glob('paper_traces*.h5')) == {saved}
        if not fail_copy:
            return
        (folder / 'paper_traces.h5').write_bytes(b'interrupted copy')
        raise RuntimeError('paper cache unavailable')
    cached = sp.project_dir / '.cache/paper_traces.h5'
    cached.parent.mkdir(exist_ok=True)
    cached.touch()
    mark_complete = traces._mark_raw_traces_complete
    def check_publication(marker, single_channel):
        assert set(folder.glob('paper_traces*.h5')) == {saved}
        assert not cached.exists()
        # A kill here used to leave all the targets present while raw publication was still in progress.
        assert not (folder / 'green_traces.h5').exists()
        pd.testing.assert_frame_equal(pd.read_hdf(folder / 'red_traces.h5'),
                                      pd.read_hdf(folder / 'green_traces.partial.h5'))
        mark_complete(marker, single_channel)
    monkeypatch.setattr(traces, '_mark_raw_traces_complete', check_publication)
    monkeypatch.setattr(traces, 'calc_paper_traces_using_config', copy)
    monkeypatch.setattr(traces, 'make_default_summary_plots_using_config', lambda _: None)
    traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True)
    assert set(folder.glob('paper_traces*.h5')) == {saved}
    assert saved.read_bytes() == b'curated'
    with np.load(folder / 'raw_traces_complete.npz') as marker:
        assert marker['single_channel'].item() is True
    assert len(pd.read_hdf(folder / 'red_traces.h5')) == 5
    log = next(h for h in logger.handlers if isinstance(h, logging.FileHandler) and str(sp.project_dir) in h.baseFilename)
    message = Path(log.baseFilename).read_text()
    assert message.index('raw traces complete') < message.index('paper traces FAILED (raw traces are fine)' if fail_copy else 'paper traces complete')


def test_inactive_epoch_and_historical_null_options(inputs):
    seg, project = inputs
    seg.config['reference_segmentation_params'].update(motion_model=None, max_number_of_objects=None,
                                                       epoch_volumes=None, epoch_step=100)
    params, *_ = ref.preflight_reference_segmentation(seg, project)
    assert params['motion_model'] == 'flow' and params['max_number_of_objects'] == 220


def test_paper_retry_replays_rng_and_preserves_raw_outputs(tmp_path, monkeypatch):
    from wbfm.pipeline import traces
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=24)
    cfg = ModularProjectConfig(str(sp.project_config_fname), log_to_file=True)
    folder = sp.project_dir / '4-traces'
    saved = folder / 'paper_traces_before_curation.h5'
    saved.write_bytes(b'curated')
    draws = []
    def fail(_):
        draws.append(np.random.randn(4))
        assert set(folder.glob('paper_traces*.h5')) == {saved}
        (folder / 'paper_traces.h5').write_bytes(b'interrupted copy')
        raise RuntimeError('paper cache unavailable')
    paper = traces.calc_paper_traces_using_config
    monkeypatch.setattr(traces, 'calc_paper_traces_using_config', fail)
    plot = Mock()
    monkeypatch.setattr(traces, 'make_default_summary_plots_using_config', plot)
    traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True)
    plot.assert_called_once()
    assert set(folder.glob('paper_traces*.h5')) == {saved}
    assert len(pd.read_hdf(folder / 'red_traces.h5')) == 24
    raw = {p: p.stat().st_mtime_ns for p in (folder / 'red_traces.h5', folder / 'green_traces.h5',
                                              folder / 'reindexed_masks.zarr.zip', folder / 'raw_traces_complete.npz')}
    np.random.randn(10)
    with pytest.raises(RuntimeError, match='paper cache unavailable'):
        traces.finish_step_4_paper_traces(cfg)
    np.testing.assert_array_equal(draws[0], draws[1])
    monkeypatch.setattr(traces, 'calc_paper_traces_using_config', paper)
    traces.finish_step_4_paper_traces(cfg)
    assert (folder / 'paper_traces.h5').is_file()
    assert saved.read_bytes() == b'curated'
    assert all(p.stat().st_mtime_ns == mtime for p, mtime in raw.items())

    def interrupt(*args, **kwargs):
        raise RuntimeError('interrupted raw extraction')
    green = folder / 'green_traces.h5'
    previous = green.with_suffix('.previous.h5')
    original = green.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(traces, 'match_segmentation_and_tracks_using_config', interrupt)
        for _ in range(2):
            with pytest.raises(RuntimeError, match='interrupted raw extraction'):
                traces.full_step_4_make_traces_from_config(cfg, make_paper_traces=False)
            assert previous.read_bytes() == original
    assert not (folder / 'green_traces.h5').exists()  # Snakemake's traces target
    assert not (folder / 'raw_traces_complete.npz').exists()
    with pytest.raises(RuntimeError, match='Raw trace extraction is incomplete'):
        traces.finish_step_4_paper_traces(cfg)
    traces.full_step_4_make_traces_from_config(cfg, make_paper_traces=False)
    assert green.is_file() and not previous.exists()


def test_paper_table_publication_is_atomic(tmp_path, monkeypatch):
    import shutil
    from wbfm.utils.projects.finished_project_data import ProjectData
    cache, folder = tmp_path / 'cache', tmp_path / '4-traces'
    cache.mkdir()
    folder.mkdir()
    source = cache / 'paper_traces.h5'
    target = folder / source.name
    source.write_bytes(b'new table')
    target.write_bytes(b'previous table')
    project = SimpleNamespace(data_cacher=SimpleNamespace(cache_dir=cache), project_config=Mock())
    project.project_config.get_traces_config.return_value.absolute_subfolder = folder

    def interrupt(src, dst):
        Path(dst).write_bytes(b'partial')
        raise OSError('interrupted copy')

    with monkeypatch.context() as patch:
        patch.setattr(shutil, 'copy', interrupt)
        with pytest.raises(OSError, match='interrupted copy'):
            ProjectData.copy_paper_traces_to_main_folder(project)
    assert target.read_bytes() == b'previous table'
    ProjectData.copy_paper_traces_to_main_folder(project)
    assert target.read_bytes() == source.read_bytes()


def test_reindex_retry_clears_unmatched_volumes_and_protects_raw_masks(tmp_path):
    import os
    from wbfm.pipeline.traces import reindex_segmentation_using_config
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    sp = make_synthetic_project(tmp_path, num_frames=3)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    traces_cfg = cfg.get_traces_config()
    raw_path = cfg.get_segmentation_config().resolve_relative_path_from_config('output_masks')
    raw = zarr.open(raw_path, mode='r')
    project = SimpleNamespace(project_config=cfg, raw_segmentation=raw)
    matches = traces_cfg.resolve_relative_path_from_config('all_matches')
    pd.to_pickle({0: [[9, 1]], 1: [[9, 1]]}, matches)
    output = reindex_segmentation_using_config(project)
    assert zarr.open(output, mode='r')[1].max() == 9
    pd.to_pickle({0: [[8, 1]]}, matches)
    reindex_segmentation_using_config(project)
    result = zarr.open(output, mode='r')
    assert result[0].max() == 8 and result[1].max() == 0
    traces_cfg.config['reindexed_masks'] = raw_path + '.zip'
    traces_cfg.update_self_on_disk()
    with pytest.raises(ValueError, match='raw masks'):
        reindex_segmentation_using_config(project)
    np.testing.assert_array_equal(raw[:], sp.masks)
    if os.name == 'posix':
        # A raw ZIP can point at the archive that step 4 would publish after reindexing.
        traces_cfg.config['reindexed_masks'] = output
        traces_cfg.update_self_on_disk()
        Path(raw_path + '.zip').symlink_to(output + '.zip')
        with pytest.raises(ValueError, match='raw masks'):
            reindex_segmentation_using_config(project)


@pytest.mark.parametrize('marker,channel,damage', [(True, 'red', 'missing'), (False, 'green', 'missing'),
                                                   (True, 'green', 'corrupt'), (False, 'red', 'schema')])
def test_paper_retry_requires_both_configured_tables(tmp_path, marker, channel, damage):
    from wbfm.pipeline import traces
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=3)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    tc = cfg.get_traces_config()
    folder = sp.project_dir / '4-traces'
    for color in ('red', 'green'):
        path = folder / f'custom_{color}.h5'
        tc.config['traces'][color] = str(path)
        if color != channel:
            pd.DataFrame(index=range(3)).to_hdf(path, key='df')
        elif damage == 'corrupt':
            path.write_bytes(b'broken')
        elif damage == 'schema':
            pd.DataFrame({'wrong': [1]}).to_hdf(path, key='df')
    tc.update_self_on_disk()
    if marker:
        traces._mark_raw_traces_complete(folder / 'raw_traces_complete.npz', cfg.is_single_channel)
    paper = folder / 'paper_traces.h5'
    paper.write_bytes(b'published')
    with pytest.raises(ValueError, match=f'step-4 {channel}.*custom_{channel}'):
        traces.finish_step_4_paper_traces(cfg, allow_hybrid_loading=True)
    assert paper.read_bytes() == b'published'


def test_single_reference_checks_snakefile_before_marker_and_caps_workers(tmp_path, monkeypatch):
    import os
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=3)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    seg = cfg.get_segmentation_config()
    seg.config.update(segmentation_type='reference_propagation', reference_segmentation_params={'segment_volumes': None})
    snake = sp.project_dir / 'snakemake/pipeline.smk'
    original = snake.read_text()
    snake.write_text('masks=directory("1-segmentation/masks.zarr")')
    marker = sp.project_dir / '1-segmentation/reference_segmentation' / ref.STEP1_INCOMPLETE
    from wbfm.utils.projects.utils_snakemake_compatibility import OutdatedSnakefileError
    with pytest.raises(OutdatedSnakefileError, match='[Ss]nakefile'):
        ref.segment_video_using_reference(cfg.get_preprocessing_config(), seg, cfg, cpu_limit=1)
    assert not marker.exists()
    snake.write_text(original)
    monkeypatch.setenv('OMP_NUM_THREADS', '4')
    def check(*args, **kwargs):
        assert marker.exists() and kwargs['n_workers'] == 1 and os.environ['OMP_NUM_THREADS'] == '1'
        raise RuntimeError('checked single reference')
    monkeypatch.setattr(ref, 'run_reference_segmentation', check)
    with pytest.raises(RuntimeError, match='checked single reference'):
        ref.segment_video_using_reference(cfg.get_preprocessing_config(), seg, cfg, cpu_limit=1)


def test_paper_retry_uses_configured_step4_measurements(tmp_path, monkeypatch):
    from wbfm.pipeline import traces
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    sp = make_synthetic_project(tmp_path, num_frames=3)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    tc = cfg.get_traces_config()
    for channel, intensity in [('red', 12.), ('green', 34.)]:
        relative = f'4-traces/custom_{channel}.h5'
        df = pd.DataFrame({('neuron_001', 'intensity_image'): [intensity] * 3})
        df.to_hdf(sp.project_dir / relative, key='df_with_missing')
        tc.config['traces'][channel] = relative
    tc.update_self_on_disk()
    nwb = cfg.get_nwb_config()
    nwb.config['nwb_filename'] = 'nwb/recording.nwb'
    (sp.project_dir / nwb.config['nwb_filename']).touch()
    nwb.update_self_on_disk()
    def check(p):
        assert (p.red_traces['neuron_001', 'intensity_image'] == 12.).all()
        assert (p.green_traces['neuron_001', 'intensity_image'] == 34.).all()
    monkeypatch.setattr(traces, 'calc_paper_traces_using_config', check)
    traces.finish_step_4_paper_traces(cfg, allow_hybrid_loading=True)


def test_step4_refuses_xyz_only_before_invalidating_traces(tmp_path):
    from wbfm.pipeline import traces
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    sp = make_synthetic_project(tmp_path, num_frames=3)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    path = cfg.get_tracking_config().resolve_relative_path_from_config('final_3d_tracks_df')
    df = pd.read_hdf(path).drop('raw_segmentation_id', axis=1, level=1)
    df.to_hdf(path, key='df_with_missing', mode='w')
    folder = sp.project_dir / '4-traces'
    green = folder / 'green_traces.h5'
    df.to_hdf(green, key='df')
    paper = folder / 'paper_traces.h5'
    paper.touch()
    with pytest.raises((NotImplementedError, ValueError), match='raw_segmentation_id'):
        traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True)
    assert green.is_file() and paper.is_file()
    assert not (folder / 'raw_traces_complete.partial.npz').exists()


@pytest.mark.parametrize('bad_columns', [[], [('other', 'intensity_image')],
                                         [('neuron_001', 'intensity_image'), ('neuron_001', 'area')]])
def test_paper_retry_refuses_different_measurements(tmp_path, bad_columns):
    from wbfm.pipeline import traces
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    sp = make_synthetic_project(tmp_path, num_frames=3)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    tc = cfg.get_traces_config()
    for channel, columns in [('red', bad_columns), ('green', [('neuron_001', 'intensity_image')])]:
        relative = f'4-traces/{channel}_traces.h5'
        df = pd.DataFrame({col: [12.] * 3 for col in columns}, index=range(3))
        df.to_hdf(sp.project_dir / relative, key='df')
        tc.config['traces'][channel] = relative
    tc.update_self_on_disk()
    paper = sp.project_dir / '4-traces/paper_traces.h5'
    paper.write_bytes(b'published')
    with pytest.raises(ValueError, match='columns'):
        traces.finish_step_4_paper_traces(cfg)
    assert paper.read_bytes() == b'published'


def test_cache_invalidation_failure_preserves_green(tmp_path, monkeypatch):
    from wbfm.pipeline import traces
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.general.utils_paper import PaperDataCache
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    sp = make_synthetic_project(tmp_path, num_frames=3)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    green = sp.project_dir / '4-traces/green_traces.h5'
    pd.DataFrame(index=range(3)).to_hdf(green, key='df')
    before = green.read_bytes()
    monkeypatch.setattr(PaperDataCache, 'clear_disk_cache', Mock(side_effect=OSError('cache unavailable')))
    with pytest.raises(OSError, match='cache unavailable'):
        traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True, make_paper_traces=False)
    assert green.read_bytes() == before


def test_unsearchable_paper_cache_refuses_raw_publication(tmp_path):
    import os
    from wbfm.pipeline import traces
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    sp = make_synthetic_project(tmp_path, num_frames=3)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    cache = sp.project_dir / '.cache'
    cache.mkdir(exist_ok=True)
    (cache / 'paper_traces.h5').touch()
    green = sp.project_dir / '4-traces/green_traces.h5'
    pd.DataFrame(index=range(3)).to_hdf(green, key='df')
    before = green.read_bytes()
    cache.chmod(0)
    try:
        if os.access(cache, os.X_OK):
            pytest.skip('current account bypasses directory search permissions')
        with pytest.raises(PermissionError):
            traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True, make_paper_traces=False)
        assert green.read_bytes() == before
    finally:
        cache.chmod(0o700)


def test_empty_barlow_ensemble_rejected_only_when_enabled(inputs):
    seg, project = inputs
    params = seg.config['reference_segmentation_params']
    params.update(segment_link_reid=['superglue'], segment_link_reid_barlow_networks=[])
    ref.preflight_reference_segmentation(seg, project)
    params['segment_link_reid'].append('barlow')
    with pytest.raises(ValueError, match='segment_link_reid_barlow_networks'):
        ref.preflight_reference_segmentation(seg, project)
