"""Seed traces in a project (wbfm/pipeline/seed_traces.py): options, files written, stitching, single channel."""
import shutil
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from wbfm.pipeline import seed_traces as pst


def _cfg(block):
    return SimpleNamespace(config={} if block == 'missing' else dict(seed_traces=block))


def test_seed_trace_options_defaults_and_validation():
    from wbfm.utils.traces.seed_footprints import SeedTrackingOptions
    for block in ('missing', None, {}):
        opts = pst.seed_trace_options(_cfg(block))
        assert opts['enabled'] is False and opts['device'] == 'auto' and opts['tracking'] == SeedTrackingOptions()
    opts = pst.seed_trace_options(_cfg(dict(enabled=True, n_workers=4, tracking=dict(iterations=50))))
    assert opts['enabled'] and opts['n_workers'] == 4 and opts['tracking'].iterations == 50
    for block, match in ((dict(enable=True), 'Unknown seed_traces'), ([1], 'mapping'), (dict(enabled='yes'), 'boolean'),
                         (dict(device='gpu'), 'device'), (dict(n_workers=0), 'n_workers'),
                         (dict(min_overlap=True), 'min_overlap'), (dict(tracking=dict(iters=3)), 'tracking options')):
        with pytest.raises(ValueError, match=match):
            pst.seed_trace_options(_cfg(block))


def test_only_reference_preset_defaults_to_seeds():
    import yaml
    import wbfm
    root = Path(wbfm.__file__).parent
    defaults = root / 'new_project_defaults'
    traces = SimpleNamespace(config=yaml.safe_load((defaults / '4-traces/traces_config.yaml').read_text()))
    moving = yaml.safe_load((defaults / '1-segmentation/segment_config.yaml').read_text())
    preset = yaml.safe_load((root / 'alternative_project_defaults/immobilized_reference/segment_config.yaml').read_text())
    assert not pst.seed_trace_options(traces, moving)['enabled']
    assert pst.seed_trace_options(traces, preset)['enabled']
    assert not pst.seed_trace_options(_cfg(dict(enabled=False)), preset)['enabled']
    assert not pst.seed_trace_options(traces, dict(segmentation_type='reference_propagation'))['enabled']
    with pytest.raises(ValueError, match='reference segmentation in runs'):
        pst.seed_trace_options(_cfg(dict(enabled=True)), moving)


def _stub_stages(monkeypatch, n_runs, gids, single_channel):
    """Fake run means, tracking and per-run solves: run k's level = (k + 1) x a smooth signal per seed, over its
    window [150 k, 150 k + 300)."""
    from wbfm.utils.traces import seed_footprints, seed_traces
    calls = dict(means=[], solved=[], fitted_channels=[])
    T = 150 * (n_runs + 1)
    signal = 100 + 10 * np.sin(np.arange(T)[:, None] / 9 + np.arange(len(gids))[None])

    def means(run_dir, videos, n_workers=1):
        k = int(str(run_dir)[-2:])
        calls['means'].append((k, sorted(videos)))
        return {c: np.full((2, 3, 3), 10.0 * (k + 1)) for c in videos}

    def track(refseg_dir, mean_images, out_dir=None, options=None, device='auto', logger=None, after_run=None):
        for k in range(n_runs):
            m = mean_images(k)
            calls['fitted_channels'].append(sorted(m))
            after_run(k, dict(k=k), m)
        return {}, [dict(run=k, seeds=len(gids)) for k in range(n_runs)]

    def solve(run_dir, footprints, videos, means=None, n_workers=1):
        k = footprints['k']
        assert int(str(run_dir)[-2:]) == k and all(m[0, 0, 0] == 10.0 * (k + 1) for m in means.values())
        calls['solved'].append((k, sorted(videos), sorted(means)))
        t = np.arange(150 * k, 150 * k + 300)
        out = dict(t=t, gids=np.array(gids))
        for c in videos:
            out[f'level_{c}'] = (signal[t] * (k + 1) * (2 if c == 'green' else 1)).astype(np.float32)
            out[f'amp_{c}'] = out[f'level_{c}']
        return out

    monkeypatch.setattr(seed_footprints, 'run_mean_images', means)
    monkeypatch.setattr(seed_footprints, 'track_seeds', track)
    monkeypatch.setattr(seed_traces, 'run_seed_amplitudes', solve)
    return calls, signal


def _segments(tmp_path, n_runs, **extra):
    ref = tmp_path / 'refseg'
    ref.mkdir()
    ranges = [[0, 225]] + [[150 * k + 75, 150 * k + 225] for k in range(1, n_runs - 1)] + \
             [[150 * (n_runs - 1) + 75, 150 * (n_runs + 1)]]
    np.savez(ref / 'segments.npz', ranges=np.array(ranges), **extra)
    return ref


def test_calc_seed_traces_two_channels(tmp_path, monkeypatch):
    gids = [3, 7, 12]
    calls, signal = _stub_stages(monkeypatch, 3, gids, single_channel=False)
    ref = _segments(tmp_path, 3)
    out = tmp_path / '4-traces'
    written = pst.calc_seed_traces(ref, dict(red='r.zarr', green='g.zarr'), out, n_volumes=610, single_channel=False)
    assert written == {c: out / f'{c}_traces.h5' for c in ('red', 'green')}
    assert not list(out.glob('*_seed_traces.h5'))
    assert calls['means'] == [(k, ['green', 'red']) for k in range(3)]
    assert calls['solved'] == [(k, ['green', 'red'], ['green', 'red']) for k in range(3)]
    red, green = pd.read_hdf(written['red']), pd.read_hdf(written['green'])
    assert red.columns.tolist() == ['neuron_003', 'neuron_007', 'neuron_012'] and red.shape == (610, 3)
    assert np.allclose(red.iloc[:600], signal[:600], rtol=1e-5)          # stitched to run 0's level
    assert np.allclose(green.iloc[:600], 2 * signal[:600], rtol=1e-5)
    assert red.iloc[600:].isna().all().all()
    for k in range(3):
        assert (out / 'seed_traces' / f'amplitudes_k{k:02d}.npz').exists()
    qc = pd.read_csv(out / 'seed_traces' / 'qc_seed_tracking.csv')
    assert qc.run.tolist() == [0, 1, 2]
    scales = pd.read_csv(out / 'seed_traces' / 'qc_seed_stitching.csv')
    assert len(scales) == 2 * 3 * 3
    assert np.allclose(scales.query("run == 2 and channel == 'red'").scale, 1 / 3, rtol=1e-5)


def test_calc_seed_traces_single_channel(tmp_path, monkeypatch):
    calls, signal = _stub_stages(monkeypatch, 2, [1, 2], single_channel=True)
    ref = _segments(tmp_path, 2)
    out = tmp_path / '4-traces'
    written = pst.calc_seed_traces(ref, dict(red='r.zarr', green='r.zarr'), out, n_volumes=450, single_channel=True)
    assert calls['means'] == [(0, ['red']), (1, ['red'])]
    # the fit sees the one channel twice (red + green as the scripts); the solve only the one channel
    assert calls['fitted_channels'] == [['green', 'red'], ['green', 'red']]
    assert calls['solved'] == [(0, ['red'], ['red']), (1, ['red'], ['red'])]
    red, green = pd.read_hdf(written['red']), pd.read_hdf(written['green'])
    pd.testing.assert_frame_equal(red, green)
    assert np.allclose(red.values, signal[:450], rtol=1e-5)


def test_calc_seed_traces_names_with_step1_width(tmp_path, monkeypatch):
    _stub_stages(monkeypatch, 2, [5, 1200], single_channel=True)
    ref = _segments(tmp_path, 2, n_global=1200, neuron_name_width=4)
    written = pst.calc_seed_traces(ref, dict(red='r.zarr'), tmp_path / '4-traces', n_volumes=450, single_channel=True)
    assert pd.read_hdf(written['red']).columns.tolist() == ['neuron_0005', 'neuron_1200']


def test_calc_seed_traces_using_config_needs_runs(monkeypatch):
    segment = SimpleNamespace(config=dict(segmentation_type='stardist'))
    traces = SimpleNamespace(config={})
    project = SimpleNamespace(get_traces_config=lambda: traces, get_segmentation_config=lambda: segment)
    with pytest.raises(ValueError, match='reference segmentation in runs'):
        pst.calc_seed_traces_using_config(project)


def test_read_legacy_seed_pair_alongside_masks(tmp_path):
    mask = pd.DataFrame({('neuron_001', 'area'): [8]})
    seeds = pd.DataFrame({'neuron_001': [0.]})
    for color in ('red', 'green'):
        mask.to_hdf(tmp_path / f'{color}_traces.h5', key='df')
        seeds.to_hdf(tmp_path / f'{color}_seed_traces.h5', key='df')
    cfg = _cfg(dict(enabled=True))
    cfg.absolute_subfolder = tmp_path
    segment = dict(segmentation_type='reference_propagation')
    assert not pst.check_trace_mode(cfg, segment, after_curation=True)
    pd.testing.assert_frame_equal(pst.read_seed_traces(tmp_path)['green'], seeds)
    with pytest.raises(ValueError, match='overwrite mask'):
        pst.calc_seed_traces(tmp_path, {}, tmp_path, 1, True)
    for color in ('red', 'green'):
        (tmp_path / f'{color}_traces.h5').unlink()
    with pytest.raises(ValueError, match='Legacy seed traces'):
        pst.check_trace_mode(cfg, segment)
    (tmp_path / 'green_seed_traces.h5').unlink()
    with pytest.raises(FileNotFoundError, match='green seed traces'):
        pst.read_seed_traces(tmp_path)


def test_refuse_mixed_or_mismatched_traces(tmp_path):
    pd.DataFrame({'neuron_001': [1.]}).to_hdf(tmp_path / 'red_traces.h5', key='df')
    green = tmp_path / 'green_traces.h5'
    pd.DataFrame({('neuron_001', 'area'): [3]}).to_hdf(green, key='df')
    with pytest.raises(ValueError, match='Mixed'):
        pst.read_seed_traces(tmp_path)
    pd.DataFrame({'neuron_002': [1.]}).to_hdf(green, key='df', mode='w')
    with pytest.raises(ValueError, match='different volumes or neuron names'):
        pst.read_seed_traces(tmp_path)


def test_refuse_ambiguous_destinations(tmp_path):
    cfg = _cfg(dict(enabled=True))
    cfg.absolute_subfolder = tmp_path
    segment = dict(segmentation_type='reference_propagation')
    red = tmp_path / 'red_traces.h5'
    red.write_bytes(b'broken')
    with pytest.raises(ValueError, match='Cannot identify.*red_traces.h5'):
        pst.check_trace_mode(cfg, segment)
    pd.DataFrame({'neuron_001': [0.]}).to_hdf(red, key='df', mode='w')
    (tmp_path / 'red_mask_traces.h5').symlink_to(red)
    with pytest.raises(ValueError, match='symlink'):
        pst.check_trace_mode(cfg, segment)
    shutil.copy(red, tmp_path / 'red_seed_traces.h5')
    with pytest.raises(ValueError, match='both current and legacy'):
        pst.read_seed_traces(tmp_path)


def test_seed_publication_stages_both_channels(tmp_path, monkeypatch):
    _, signal = _stub_stages(monkeypatch, 2, [1], single_channel=True)
    ref = _segments(tmp_path, 2)
    written = pst.calc_seed_traces(ref, dict(red='r'), tmp_path, 450, True)
    previous = {p: p.read_bytes() for p in written.values()}
    signal += 100  # A premature red replacement must differ from the first fit.
    write = pd.DataFrame.to_hdf

    def fail_green(df, path, **kwargs):
        if path.name == 'green_traces.h5':
            raise OSError('disk full')
        write(df, path, **kwargs)

    monkeypatch.setattr(pd.DataFrame, 'to_hdf', fail_green)
    with pytest.raises(OSError, match='disk full'):
        pst.calc_seed_traces(ref, dict(red='r'), tmp_path, 450, True)
    assert all(p.read_bytes() == contents for p, contents in previous.items())


@pytest.fixture
def seed_project(tmp_path, monkeypatch):
    from wbfm.pipeline import traces
    from wbfm.tests.fixtures.reference_detector import install_synthetic_detector
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util import utils_reference_segmentation as ref

    monkeypatch.setattr(traces, 'make_default_summary_plots_using_config', lambda _: None)
    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=24)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    prep = cfg.get_preprocessing_config()
    prep.config['bounding_boxes_fname'] = None
    prep.update_self_on_disk()
    preset = Path(__file__).parents[2] / 'alternative_project_defaults/immobilized_reference/segment_config.yaml'
    shutil.copy(preset, sp.project_dir / '1-segmentation')
    seg = cfg.get_segmentation_config()
    seg.config['reference_segmentation_params'].update(n_workers=1, tile_size=32, tile_stride=16, z_block=4)
    seg.update_self_on_disk()
    tracking = cfg.get_tracking_config()
    tracking.config['final_3d_tracks_df'] = None
    tracking.update_self_on_disk()
    with monkeypatch.context() as patch:
        install_synthetic_detector(patch)
        ref.segment_video_using_reference(prep, seg, cfg)
    tc = cfg.get_traces_config()
    tc.config['seed_traces'] = dict(device='cpu', n_workers=1, tracking=dict(iterations=2))
    tc.update_self_on_disk()
    monkeypatch.setenv('WBFM_CONFIG_PATH', str(Path(__file__).parents[2] / 'utils/projects/wbfm_config.yaml'))
    return cfg


def test_reference_preset_with_mask_traces_only(seed_project):
    from wbfm.pipeline import traces

    tc = seed_project.get_traces_config()
    tc.config['seed_traces']['enabled'] = False
    tc.update_self_on_disk()
    traces.full_step_4_make_traces_from_config(seed_project, make_paper_traces=False)
    folder = Path(seed_project.project_dir) / '4-traces'
    assert not (folder / 'seed_traces').exists()
    for channel in ('red', 'green'):
        table = pd.read_hdf(folder / f'{channel}_traces.h5')
        assert {'area', 'intensity_image'} <= set(table.columns.get_level_values(1))


def test_step4_publishes_seeds_and_curation_keeps_them(seed_project, monkeypatch):
    from snakemake.persistence import Persistence
    from wbfm.pipeline import traces
    from wbfm.tests.unit_tests.test_reference_workflow import _curate
    from wbfm.utils.projects.finished_project_data import ProjectData

    cfg = seed_project
    folder = Path(cfg.project_dir) / '4-traces'
    traces.full_step_4_make_traces_from_config(cfg, make_paper_traces=False)
    seeds = pst.read_seed_traces(folder)
    pd.testing.assert_frame_equal(seeds['red'], seeds['green'])
    assert len(seeds['red']) == 24 and not seeds['red'].empty
    original = {p: p.read_bytes() for p in (folder / 'red_traces.h5', folder / 'green_traces.h5')}
    for color in ('red', 'green'):
        assert cfg.get_traces_config().config['traces'][color] == f'4-traces/{color}_mask_traces.h5'
    data = ProjectData.load_final_project_data(cfg, require_step4_traces=True)
    assert 'area' in data.red_traces.columns.get_level_values(1)
    monkeypatch.setattr(pst, 'calc_seed_traces', lambda *a: pytest.fail('curation refitted seeds'))
    _curate(cfg)
    monkeypatch.chdir(folder.parent / 'snakemake')
    assert all(Persistence().rule(str(path)) == 'extract_full_traces' for path in original)
    assert (folder / 'paper_traces.h5').is_file()
    tc = cfg.get_traces_config()
    tc.config['seed_traces']['enabled'] = False
    tc.update_self_on_disk()
    with pytest.raises(ValueError, match='overwrite seed'):
        traces.full_step_4_make_traces_from_config(cfg, after_curation=True)
    assert all(p.read_bytes() == before for p, before in original.items())


def test_old_snakefile_preserves_legacy_masks_and_seeds(seed_project, monkeypatch):
    from snakemake import snakemake
    from snakemake.persistence import Persistence
    from wbfm.tests.unit_tests.test_reference_workflow import _curate

    cfg = seed_project
    folder = Path(cfg.project_dir) / '4-traces'
    tc = cfg.get_traces_config()
    tc.config['seed_traces']['enabled'] = True
    for channel in ('red', 'green'):
        tc.config['traces'][channel] = f'4-traces/{channel}_traces.h5'
        pd.DataFrame({('neuron_001', 'area'): [8]}).to_hdf(folder / f'{channel}_traces.h5', key='df')
        pd.DataFrame({'neuron_001': [1.]}).to_hdf(folder / f'{channel}_seed_traces.h5', key='df')
    tc.update_self_on_disk()
    seeds = {p: p.read_bytes() for p in folder.glob('*_seed_traces.h5')}
    monkeypatch.chdir(folder.parent / 'snakemake')
    # Existing projects have the step-1 preflight but no trace-mode check in onstart.
    workflow = Path('pipeline.smk')
    source = workflow.read_text()
    start = source.index("    if 'extract_full_traces' in scheduled:")
    workflow.write_text(source[:start] + source[source.index('def _choose_tracker()'):])
    rule = 'extract_full_traces'
    _curate(cfg)
    assert Persistence().rule(str(folder / 'green_traces.h5')) == rule
    assert all(p.read_bytes() == data for p, data in seeds.items())

    original = {p: p.read_bytes() for p in folder.iterdir() if p.is_file()}
    messages = []
    assert not snakemake(str(workflow), targets=[rule], allowed_rules=[rule], forcetargets=True,
                         cores=1, force_use_threads=True, log_handler=[messages.append])
    assert all(p.read_bytes() == data for p, data in original.items())
    assert any('overwrite mask' in str(m) for m in messages)
    assert pst.read_seed_traces(folder)['red'].iloc[0, 0] == 1.


def test_seed_failure_fails_step4_without_publishing_masks_as_seeds(seed_project, monkeypatch):
    from wbfm.pipeline import traces
    from wbfm.utils.projects.utils_project_status import check_traces

    cfg = seed_project
    folder = Path(cfg.project_dir) / '4-traces'

    def fail(*args):
        raise RuntimeError('fit failed')

    with monkeypatch.context() as patch:
        patch.setattr(pst, 'calc_seed_traces', fail)
        with pytest.raises(RuntimeError, match='fit failed'):
            traces.full_step_4_make_traces_from_config(cfg)
    assert not check_traces(cfg)
    assert (folder / 'red_mask_traces.h5').is_file()
    assert not (folder / 'red_traces.h5').exists() and not (folder / 'green_traces.h5').exists()
    with pytest.raises(FileNotFoundError, match='seed traces'):
        traces.full_step_4_make_traces_from_config(cfg, after_curation=True)
    retry = import_module('wbfm.scripts.postprocessing.4+calc_seed_traces')
    retry.ex.run(config_updates={'project_path': str(cfg.absolute_self_path)})
    assert check_traces(cfg)
    assert len(pst.read_seed_traces(folder)['green']) == 24


def test_seed_retry_does_not_complete_missing_step4_products(seed_project, monkeypatch):
    from snakemake import snakemake

    cfg = seed_project
    folder = Path(cfg.project_dir) / '4-traces'
    monkeypatch.chdir(folder.parent / 'snakemake')
    products = [folder / 'all_matches.pickle', folder / 'reindexed_masks.zarr.zip']

    def fail(*args):
        assert all(path.is_file() for path in products)
        raise RuntimeError('fit failed')

    with monkeypatch.context() as patch:
        patch.setattr(pst, 'calc_seed_traces', fail)
        messages = []
        assert not snakemake('pipeline.smk', targets=['traces'], cores=1, force_use_threads=True,
                             log_handler=[messages.append])
        assert any('fit failed' in str(m) for m in messages)
    assert not any(path.exists() for path in products)
    pst.calc_seed_traces_using_config(cfg)
    assert len(pst.read_seed_traces(folder)['red']) == 24
    messages = []
    assert snakemake('pipeline.smk', targets=['traces'], dryrun=True, cores=1, log_handler=[messages.append])
    jobs = {m['name']: m for m in messages if m['level'] == 'job_info'}
    assert 'extract_full_traces' in jobs
    assert set(map(str, products)) <= set(jobs['traces']['input'])
