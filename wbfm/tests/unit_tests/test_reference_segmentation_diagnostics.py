"""The reference diagnostics must find a known residual shift between two references, and none between equal ones."""
import numpy as np
import pytest
from scipy import ndimage

from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import tile_residuals


def _blobs(seed=0, shape=(12, 128, 128), n=60):
    rng = np.random.default_rng(seed)
    v = np.zeros(shape, dtype=np.float32)
    for z, y, x in zip(rng.integers(2, shape[0] - 2, n), rng.integers(8, shape[1] - 8, n),
                       rng.integers(8, shape[2] - 8, n)):
        v[z, y, x] = 100
    return ndimage.gaussian_filter(v, (1, 2.5, 2.5)) + 10


def test_known_shift_is_found():
    ref = _blobs()
    moved = ndimage.shift(ref, (0, 3, -2), order=1, mode='nearest')
    tiles = [(0, 128, 0, 128)]
    sh, ncc = tile_residuals(ref, moved, tiles, np.array([True]))
    np.testing.assert_allclose(np.abs(sh[0]), [0, 3, 2], atol=0.3)
    sh0, ncc0 = tile_residuals(ref, ref, tiles, np.array([True]))
    np.testing.assert_allclose(sh0[0], 0, atol=1e-6)
    assert ncc0[0] > 0.999 and ncc[0] < ncc0[0]



def test_maxproj_check_finds_a_blurred_region(tmp_path, caplog, monkeypatch):
    """The blur map is ~1 where the corrected mean is as sharp as the middle volumes, < 1 where it is blurred
    (motion left in one half), and the uncorrected mean (blurred everywhere) is < 1 everywhere."""
    import pandas as pd
    from matplotlib.figure import Figure
    from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import maxproj_check, \
        save_maxproj_diagnostic
    mid = _blobs(shape=(6, 128, 128), n=120).max(0)
    corrected = mid.copy()
    corrected[:, 64:] = ndimage.gaussian_filter(mid, 2.5)[:, 64:]
    raw = ndimage.gaussian_filter(mid, 2.5)
    c = maxproj_check(corrected, raw, mid, block=16)
    left, right = c['ratio'][:, :4], c['ratio'][:, 4:]
    assert np.nanmedian(left) > 0.95 and np.nanmedian(right) < 0.7
    assert np.nanmedian(c['ratio_raw']) < 0.7 and c['corrected_p10'] < 0.7
    # figure + table from per-run files
    for k in range(2):
        d = tmp_path / f'segment_{k:02d}'
        d.mkdir()
        np.savez(d / 'maxproj.npz', corrected=corrected, raw=raw, middle=mid, start=100 * k, end=100 * k + 150,
                 **maxproj_check(corrected, raw, mid))
    with caplog.at_level('INFO'):
        df = save_maxproj_diagnostic(tmp_path, title='test')
    assert len(df) == 2 and (tmp_path / 'diagnostics' / 'maxproj.png').exists()
    summary = pd.read_csv(tmp_path / 'diagnostics' / 'maxproj_summary.csv')
    assert dict(zip(summary.run, summary.start)) == {1: 0, 2: 100}
    assert 'worst run 1,' in caplog.text
    assert save_maxproj_diagnostic(tmp_path / 'segment_01').run.tolist() == [2]
    # A missing check must not change the surviving run's identifier.
    np.savez(tmp_path / 'segments.npz', bounds=[[0, 100, 0, 150], [100, 250, 100, 250]])
    (tmp_path / 'segment_00' / 'maxproj.npz').unlink()
    titles = []
    monkeypatch.setattr(Figure, 'savefig', lambda fig, *a, **kw: titles.extend(ax.get_title() for ax in fig.axes))
    assert save_maxproj_diagnostic(tmp_path).run.tolist() == [2]
    assert titles[0].startswith('run 2 (100-250)')
    assert save_maxproj_diagnostic(tmp_path / 'segment_01').run.tolist() == [2]
    direct = pd.read_csv(tmp_path / 'segment_01' / 'diagnostics' / 'maxproj_summary.csv')
    assert direct.run.tolist() == [2]


@pytest.mark.parametrize('segmented', [True, False])
def test_borrowed_diagnostics_use_owner_video_and_local_output(tmp_path, monkeypatch, segmented):
    from pathlib import Path
    from types import SimpleNamespace
    import json
    import pandas as pd
    from wbfm.utils.external.utils_zarr import SummedZarrVideos
    from wbfm.utils.projects import project_config_classes as pc
    from wbfm.utils.segmentation.util import reference_segmentation_diagnostics as diag

    project = tmp_path / 'borrower'
    owner = tmp_path / 'owner'
    masks = owner / '1-segmentation' / 'masks.zarr'
    root = masks.parent / 'reference_segmentation'
    run = root / 'segment_00' if segmented else root
    run.mkdir(parents=True)
    red, green = (str(owner / name) for name in ('red.zarr', 'green.zarr'))
    (run / 'run_params.json').write_text(json.dumps({'video': [red, green],
                                                    'params': {'sum_red_and_green_channels': 'True'}}))
    if segmented:
        np.savez(root / 'segments.npz', segment_masks=['segment_00/masks_shared.zarr'])
    seg = SimpleNamespace(config={'output_masks': str(masks)}, project_dir=project,
                          resolve_relative_path_from_config=lambda _: str(masks),
                          resolve_relative_path=lambda name, **_: str(project / name))
    cfg = SimpleNamespace(config={}, project_dir=project, is_single_channel=False, get_segmentation_config=lambda: seg,
                          get_preprocessing_class=lambda: SimpleNamespace(get_path_to_preprocessed_data=
                              lambda red_not_green: 'red.zarr' if red_not_green else 'green.zarr'))
    monkeypatch.setattr(pc, 'ModularProjectConfig', lambda _: cfg)
    calls = []

    def record(directory, video, run_masks, out_dir=None, **kw):
        calls.append((video, Path(out_dir) if out_dir is not None else directory / 'diagnostics'))
        assert directory == run and Path(run_masks) == (run / 'masks_shared.zarr' if segmented else masks)
        return pd.DataFrame({'epoch': [0]})

    monkeypatch.setattr(diag, 'save_reference_diagnostics', record)
    diag.save_reference_diagnostics_of_project(project)
    diag.save_reference_diagnostics_of_project(project, out_dir=tmp_path / 'custom')
    subdir = run.relative_to(root)
    assert calls == [(SummedZarrVideos(red, green),
                      project / '1-segmentation' / 'reference_segmentation' / subdir / 'diagnostics'),
                     (SummedZarrVideos(red, green), tmp_path / 'custom' / subdir)]
    (run / 'run_params.json').unlink()
    with pytest.raises(ValueError, match='original registration video'):
        diag.save_reference_diagnostics_of_project(project)


def test_single_volume_sharpness(tmp_path):
    """Noisy volumes of one still worm: their mean is as sharp as one volume once the noise is removed from the
    measure (ratio ~ 1, as the floor), a blurred mean is not."""
    import zarr
    from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import single_volume_sharpness
    rng = np.random.default_rng(0)
    clean = _blobs(shape=(8, 128, 128), n=150) * 20
    n_t = 30
    video = str(tmp_path / 'v.zarr')
    z = zarr.open(video, mode='w', shape=(n_t,) + clean.shape, chunks=(1,) + clean.shape, dtype=np.float32)
    vols = np.stack([rng.poisson(clean).astype(np.float32) for _ in range(n_t)])
    z[:] = vols
    mean = vols.mean(0)
    s = single_volume_sharpness(video, mean, 15, 0, n_t, n_mean=n_t)
    assert abs(s['single_med'] - 1) < 0.05 and abs(s['floor_med'] - 1) < 0.05, s
    blurred = ndimage.gaussian_filter(mean, (0, 1.0, 1.0))
    sb = single_volume_sharpness(video, blurred, 15, 0, n_t, n_mean=n_t)
    assert sb['single_med'] < 0.85, sb


def test_single_volume_sharpness_with_a_jump_at_the_anchor(tmp_path):
    """A stage jump (20 px) one volume before the anchor: the reference is in the frame of the volumes before it
    (jump offsets removed). Without the offsets the volumes around the anchor do not line up with the reference
    (low ratio); with them, ratio ~ 1 as without a jump."""
    import zarr
    from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import single_volume_sharpness
    rng = np.random.default_rng(1)
    clean = _blobs(shape=(8, 128, 256), n=300) * 20
    n_t, t_jump = 30, 14
    offsets = np.zeros((n_t, 2))
    offsets[t_jump:] = (0, 20)
    video = str(tmp_path / 'v.zarr')
    z = zarr.open(video, mode='w', shape=(n_t,) + clean.shape, chunks=(1,) + clean.shape, dtype=np.float32)
    shifted = ndimage.shift(clean, (0, 0, 20), order=0, mode='nearest')     # vol(r) = clean(r - 20): offset +20
    vols = np.stack([rng.poisson(shifted if t >= t_jump else clean).astype(np.float32) for t in range(n_t)])
    z[:] = vols
    ref = np.stack([rng.poisson(clean).astype(np.float32) for _ in range(n_t)]).mean(0)
    s = single_volume_sharpness(video, ref, 15, 0, n_t, n_mean=n_t, offsets=offsets)
    assert abs(s['single_med'] - 1) < 0.07 and abs(s['floor_med'] - 1) < 0.07, s
    s0 = single_volume_sharpness(video, ref, 15, 0, n_t, n_mean=n_t)
    assert s0['single_p10'] < s['single_p10'] - 0.1, (s0, s)


def test_warp_volume_nearest_plane():
    from wbfm.utils.segmentation.util import utils_reference_segmentation_flow as F
    vol = np.arange(5, dtype=np.float32)[:, None, None] * np.ones((5, 8, 8), np.float32)
    flow = np.zeros((2, 8, 8), np.float32)
    lin, _ = F.warp_volume(vol, flow, np.full((8, 8), 0.3, np.float32))
    near, _ = F.warp_volume(vol, flow, np.full((8, 8), 0.3, np.float32), z_interp='nearest')
    assert np.allclose(lin[1], 1.3) and np.allclose(near[1], 1.0)
    near, _ = F.warp_volume(vol, flow, np.full((8, 8), 0.7, np.float32), z_interp='nearest')
    assert np.allclose(near[1], 2.0) and np.allclose(near[4], 4.0)


@pytest.fixture
def reference_project(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from wbfm.tests.fixtures.reference_detector import install_synthetic_detector
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util import utils_reference_segmentation as ref

    sp = make_synthetic_project(tmp_path, project_name='owner', num_frames=12, shape_xy=(48, 48))
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    seg, prep = cfg.get_segmentation_config(), cfg.get_preprocessing_config()
    prep.config['bounding_boxes_fname'] = None
    seg.config.update(segmentation_type='reference_propagation',
                      reference_segmentation_params=dict(segment_overlap=4, segment_parallel_runs=1, n_workers=1,
                                                         write_identity_tracks=False, flow_slabs=0, track_z=False,
                                                         tile_size=48, tile_stride=24, min_tile_quality=-1))
    seg.config['segmentation_params']['sum_red_and_green_channels'] = True
    install_synthetic_detector(monkeypatch)
    monkeypatch.setattr(ref, 'process_pool', lambda *args, **kw: ThreadPoolExecutor(1))

    def publish(segment_volumes):
        seg.config['reference_segmentation_params']['segment_volumes'] = segment_volumes
        seg.update_self_on_disk()
        ref.segment_video_using_reference(prep, seg, cfg, cpu_limit=1)
        return ref.reference_segmentation_dir(seg)

    return sp.project_dir, seg, publish


def _check_summed_diagnostics(project, owner, cache):
    import zarr
    from wbfm.utils.external.utils_zarr import SummedZarrVideos
    from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import save_reference_diagnostics_of_project

    result = save_reference_diagnostics_of_project(project, n_epochs=1, short_window=1, n_workers=1,
                                                   n_placement_volumes=2)
    with np.load(cache / 'diagnostics' / 'references.npz') as data:
        expected = SummedZarrVideos(*(str(owner / 'dat' / f'{c}.zarr') for c in ('red', 'green')))
        assert str(data['video']) == str(expected)
        start, end = data['epochs'][0]
        mean = sum(zarr.open(p, mode='r')[start:end].mean(0) for p in (expected.red, expected.green))
        np.testing.assert_allclose(data['uncorrected'], mean, rtol=1e-5)
    return result


def test_single_reference_diagnostics_use_published_source(reference_project, tmp_path):
    from shutil import copytree
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig

    owner, seg, publish = reference_project
    root = publish(None)
    seg.config['segmentation_params']['sum_red_and_green_channels'] = False
    seg.update_self_on_disk()
    borrower = tmp_path / 'borrower'
    copytree(owner, borrower)
    borrowed_seg = ModularProjectConfig(str(borrower / 'project_config.yaml')).get_segmentation_config()
    borrowed_seg.config['output_masks'] = seg.resolve_relative_path_from_config('output_masks')
    borrowed_seg.update_self_on_disk()

    result = _check_summed_diagnostics(borrower, owner, borrower / root.relative_to(owner))
    assert not (root / 'diagnostics' / 'references.npz').exists()
    assert result.run.tolist() == [1]
    _check_summed_diagnostics(owner, owner, root)


@pytest.mark.parametrize('legacy', [False, True], ids=['owner-relative', 'legacy-absolute'])
def test_diagnostics_follow_relocated_registration_videos(reference_project, tmp_path, legacy):
    import json
    from pathlib import Path
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util import utils_reference_segmentation as ref
    import pandas as pd

    owner, seg, publish = reference_project
    root = publish(6)
    for path in root.glob('segment_*/run_params.json'):
        signature = json.loads(path.read_text())
        if legacy:
            # The original signature only recorded absolute video paths.
            signature = {k: signature[k] for k in ('video_fingerprint', 'start', 'end', 'params', 'code')}
            signature['video'] = [str(owner / 'dat' / f'{color}.zarr') for color in ('red', 'green')]
            path.write_text(json.dumps(signature))
        else:
            assert [Path(p) for p in signature['video']] == [Path('dat/red.zarr'), Path('dat/green.zarr')]

    moved = owner.rename(tmp_path / 'renamed')
    root = moved / root.relative_to(owner)
    cfg = ModularProjectConfig(str(moved / 'project_config.yaml'))
    seg = cfg.get_segmentation_config()
    seg.config['segmentation_params']['sum_red_and_green_channels'] = False
    seg.update_self_on_disk()
    _check_summed_diagnostics(moved, moved, root / 'segment_01')
    seg.config['segmentation_params']['sum_red_and_green_channels'] = True
    # Cache reuse must also work after the owner has refreshed its project path.
    cfg.config['project_path'] = str(moved / 'project_config.yaml')
    cfg.update_self_on_disk()
    ref.segment_video_using_reference(cfg.get_preprocessing_config(), seg, cfg, cpu_limit=1)
    assert pd.read_csv(root / 'qc_runs.csv').cached.tolist() == [True, True]


def test_single_reference_replaces_segmented_qc(reference_project):
    import pandas as pd
    _, _, publish = reference_project
    root = publish(6)
    assert pd.read_csv(root / 'qc_runs.csv').run.tolist() == [1, 2]
    publish(None)
    qc = pd.read_csv(root / 'qc_runs.csv')
    projections = pd.read_csv(root / 'diagnostics' / 'maxproj_summary.csv')
    assert list(qc[['run', 'run_start', 'run_end']].itertuples(index=False, name=None)) == [(1, 0, 12)]
    assert list(projections[['run', 'start', 'end']].itertuples(index=False, name=None)) == [(1, 0, 12)]
    with np.load(root / 'mask_shifts.npz') as shifts:
        assert qc.detections_after_cap.item() == len(shifts['labels'])
        assert qc.mean_presence.item() == pytest.approx(shifts['ok'].mean(), abs=0.0001)
