"""Full-resolution behavior video archiving and access without the raw data mount."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import dask.array as da
import numpy as np
import pytest
import tifffile
import zarr
from numcodecs import Blosc

from wbfm.scripts.archive_behavior_video import main
from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
from wbfm.utils.external.custom_errors import RawDataFormatError
from wbfm.utils.general.postures.behavior_video import archive_behavior_video
from wbfm.utils.general.postures.centerline_classes import WormFullVideoPosture
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.projects.project_config_classes import ModularProjectConfig


@pytest.fixture
def frames():
    # A moving high-contrast feature on noisy background, with a partial last chunk.
    frames = np.random.default_rng(42).normal(120, 2.1, (23, 48, 56)).round().astype(np.uint8)
    for t, frame in enumerate(frames):
        frame[10:20, t:t+5] += 60
    return frames


@pytest.fixture
def project(tmp_path, frames):
    folder = tmp_path / 'project'
    (folder / 'behavior').mkdir(parents=True)
    (folder / 'behavior/behavior_config.yaml').write_text('behavior_video_filter: none\n')
    raw = tmp_path / 'acquisition' / 'worm-Ch0-BH'
    raw.mkdir(parents=True)
    tifffile.imwrite(raw / 'raw_stack.btf', frames, bigtiff=True, photometric='minisblack')
    (folder / 'project_config.yaml').write_text(f"red_fname: {raw.parent / 'worm-Ch0'}\n")
    return ModularProjectConfig(str(folder)), raw


def test_cli_unfiltered_round_trip_and_layout(project, frames):
    cfg, raw = project
    main([cfg.project_dir, '--workers', '2'])
    output = Path(cfg.project_dir) / 'behavior/raw_stack.zarr.zip'
    with zarr.ZipStore(str(output), mode='r') as store:
        video = zarr.open_array(store, mode='r')
        assert video.attrs['filter'] == 'none'
        assert video.chunks == (10, 48, 56)
        assert video.dtype == frames.dtype
        assert video.compressor == Blosc(cname='zstd', clevel=5, shuffle=Blosc.NOSHUFFLE)
        np.testing.assert_array_equal(video[:], frames)
    with pytest.raises(FileExistsError, match='already exists'):
        archive_behavior_video(cfg)
    raw.rename(raw.with_name('offline'))
    with pytest.raises(FileNotFoundError, match='Restore'):
        archive_behavior_video(cfg, overwrite=True)
    assert output.exists()


def test_default_nlm_is_one_whole_video_filter_applied_in_bounded_chunks(project, frames, monkeypatch):
    cfg, _ = project
    # Projects created before the filter key was introduced get the same default.
    Path(cfg.get_behavior_config().absolute_self_path).write_text('manual_behavior_annotation: null\n')
    sizes = []
    compute = da.Array.compute

    def track_read(array, *args, **kwargs):
        sizes.append(len(array))
        return compute(array, *args, **kwargs)

    monkeypatch.setattr(da.Array, 'compute', track_read)
    output = archive_behavior_video(cfg, workers=3)
    assert max(sizes) <= 10
    assert sizes[-3:] == [10, 10, 3]
    with zarr.ZipStore(str(output), mode='r') as store:
        video = zarr.open_array(store, mode='r')
        params = video.attrs
        assert params['filter'] == 'nlm'
        assert params['sigma'] == pytest.approx(2.1, abs=0.1)
        assert params['h'] == 1.5 * params['sigma']
        assert params['templateWindowSize'] == 5 and params['searchWindowSize'] == 11
        expected = np.stack([cv2.fastNlMeansDenoising(f, None, params['h'], 5, 11) for f in frames])
        assert not np.array_equal(expected, frames)
        np.testing.assert_array_equal(video[:], expected)


def test_failed_filter_preserves_existing_archive(project, monkeypatch):
    cfg, _ = project
    output = archive_behavior_video(cfg)
    original = output.read_bytes()
    settings = Path(cfg.get_behavior_config().absolute_self_path)
    settings.write_text('behavior_video_filter: typo\n')
    with pytest.raises(ValueError, match='typo'):
        archive_behavior_video(cfg, overwrite=True)
    settings.write_text('behavior_video_filter: nlm\n')
    previous_threads = cv2.getNumThreads()
    monkeypatch.setattr(cv2, 'fastNlMeansDenoising', Mock(side_effect=RuntimeError('filter failed')))
    with pytest.raises(RuntimeError, match='filter failed'):
        archive_behavior_video(cfg, overwrite=True)
    assert output.read_bytes() == original
    assert not output.with_name(output.name + '.partial').exists()
    assert cv2.getNumThreads() == previous_threads


def test_ndtiff_round_trip(project, frames):
    from ndstorage import NDTiffDataset

    cfg, raw = project
    (raw / 'raw_stack.btf').unlink()
    dataset = NDTiffDataset(str(raw), writable=True)
    dataset.initialize({})
    for t, frame in enumerate(frames):
        dataset.put_image(dict(position=0, time=t, channel=0, z=0), frame, {})
    dataset.finish()
    dataset.close()
    posture = WormFullVideoPosture(raw_behavior_subfolder=str(raw))
    assert posture.behavior_video_ndtiff_fname() == raw
    np.testing.assert_array_equal(posture.raw_behavior_video.compute(), frames)
    with zarr.ZipStore(str(archive_behavior_video(cfg)), mode='r') as store:
        np.testing.assert_array_equal(zarr.open_array(store, mode='r')[:], frames)


def test_pipeline_resolves_existing_bigtiff_relative_to_acquisition(project, monkeypatch):
    cfg, raw = project
    legacy = raw / 'worm-Ch0-BH_bigtiff.btf'
    (raw / 'raw_stack.btf').rename(legacy)
    (raw / 'raw_stack_AVG_background_subtracted.btf').touch()
    monkeypatch.chdir(cfg.project_dir)
    *_, btf = cfg.get_folders_for_behavior_pipeline(crash_if_no_background=False)
    assert Path(btf) == legacy
    assert WormFullVideoPosture(project_config=cfg).behavior_video_btf_fname(raw=True) == legacy


@pytest.mark.parametrize('key', ['behavior_bigtiff_fname', 'behavior_fname', 'red_bigtiff_fname'])
def test_project_reload_after_raw_folder_deleted(tmp_path, frames, key):
    sp = make_synthetic_project(tmp_path)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    raw = tmp_path / 'worm-BH'
    raw.mkdir()
    btf = raw / 'raw_stack.btf'
    tifffile.imwrite(btf, frames, bigtiff=True, photometric='minisblack')
    paths = dict(behavior_bigtiff_fname=btf, behavior_fname=raw,
                 red_bigtiff_fname=tmp_path / 'worm-Ch0' / 'red.btf')
    cfg.config[key] = str(paths[key])
    cfg.update_self_on_disk()
    output = archive_behavior_video(cfg, workers=2)
    posture = ProjectData.load_final_project_data_from_config(sp.project_dir).worm_posture_class
    np.testing.assert_array_equal(posture.raw_behavior_video.compute(), frames)
    raw.rename(tmp_path / 'offline')
    with zarr.ZipStore(str(output), mode='r') as store:
        expected = zarr.open_array(store, mode='r')[:]
    assert not np.array_equal(expected, frames)
    reloaded = ProjectData.load_final_project_data_from_config(sp.project_dir).worm_posture_class
    for obj in (posture, reloaded):
        assert obj.behavior_video_btf_fname(raw=True) is None
        assert isinstance(obj.raw_behavior_video, da.Array)
        np.testing.assert_array_equal(obj.raw_behavior_video.compute(), expected)


def test_missing_video_and_gui_warning(project, monkeypatch):
    from wbfm.gui.utils import napari_trace_explorer as gui

    cfg, raw = project
    processed = raw / 'raw_stack_AVG_background_subtracted.btf'
    (raw / 'raw_stack.btf').rename(processed)
    posture = WormFullVideoPosture(project_config=cfg, behavior_subfolder=raw)
    assert posture.behavior_video_btf_fname() == processed
    assert posture.behavior_video_btf_fname(raw=True) is None
    with pytest.raises(FileNotFoundError, match='raw_stack.zarr.zip'):
        _ = posture.raw_behavior_video
    assert 'False' in repr(posture)
    monkeypatch.setattr(ProjectData, 'load_final_project_data_from_config',
                        lambda _: SimpleNamespace(worm_posture_class=posture))
    warn, view = Mock(), Mock()
    monkeypatch.setattr(gui, 'show_warning', warn)
    monkeypatch.setattr(gui.napari, 'view_image', view)
    gui.napari_behavior_explorer_from_config(cfg.project_dir)
    warn.assert_called_once()
    assert 'raw_stack.zarr.zip' in warn.call_args.args[0]
    view.assert_not_called()


@pytest.mark.parametrize('extra', ['other_raw_stack.btf', 'NDTiff.index', 'other-BH'])
def test_ambiguous_raw_video_is_rejected(project, extra):
    cfg, raw = project
    archive_behavior_video(cfg)
    if extra.endswith('BH'):
        (raw.parent / extra).mkdir()
    else:
        (raw / extra).touch()
    with pytest.raises(RawDataFormatError, match='Multiple raw behavior'):
        archive_behavior_video(cfg, overwrite=True)
    with pytest.raises(RawDataFormatError, match='Multiple raw behavior'):
        _ = WormFullVideoPosture(project_config=cfg).raw_behavior_video


def test_broken_raw_does_not_fall_back_and_broken_zip_reports_path(project):
    cfg, raw = project
    output = archive_behavior_video(cfg)
    (raw / 'raw_stack.btf').write_bytes(b'broken')
    posture = WormFullVideoPosture(project_config=cfg)
    with pytest.raises(RawDataFormatError, match='raw_stack.btf'):
        _ = posture.raw_behavior_video
    raw.rename(raw.with_name('offline'))
    output.write_bytes(b'broken')
    with pytest.raises(ValueError, match='raw_stack.zarr.zip'):
        _ = posture.raw_behavior_video


def test_incomplete_zip_does_not_supply_zero_frames(project):
    cfg, raw = project
    raw.rename(raw.with_name('offline'))
    output = Path(cfg.project_dir) / 'behavior/raw_stack.zarr.zip'
    with zarr.ZipStore(str(output), mode='w') as store:
        video = zarr.create(shape=(20, 12, 12), chunks=(10, 12, 12), dtype='uint8', store=store)
        video[:10] = 100
    with pytest.raises(ValueError, match='1/2 chunks'):
        _ = WormFullVideoPosture(project_config=cfg).raw_behavior_video


def test_conflicting_config_and_unavailable_drive(project, frames, monkeypatch):
    cfg, raw = project
    cfg.config.update(behavior_fname=str(raw), behavior_bigtiff_fname=str(raw / 'raw_stack.btf'))
    with pytest.raises(RawDataFormatError, match='Specify only one'):
        archive_behavior_video(cfg)
    del cfg.config['behavior_fname']
    archive_behavior_video(cfg)
    monkeypatch.setattr(cfg, 'resolve_relative_path_from_config', Mock(side_effect=FileNotFoundError('offline')))
    np.testing.assert_array_equal(WormFullVideoPosture(project_config=cfg).raw_behavior_video.compute(), frames)


def test_reject_color_stack_and_missing_config(project, frames):
    cfg, raw = project
    tifffile.imwrite(raw / 'raw_stack.btf', frames[:3], photometric='rgb', planarconfig='separate')
    with pytest.raises(RawDataFormatError, match='grayscale'):
        archive_behavior_video(cfg)
    Path(cfg.get_behavior_config().absolute_self_path).unlink()
    with pytest.raises(FileNotFoundError, match='behavior_config.yaml'):
        archive_behavior_video(cfg)


def test_archive_rule_without_background(tmp_path, monkeypatch, frames):
    from snakemake import snakemake

    sp = make_synthetic_project(tmp_path)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    raw = tmp_path / 'worm-BH'
    raw.mkdir()
    tifffile.imwrite(raw / 'raw_stack.btf', frames, bigtiff=True, photometric='minisblack')
    cfg.config['behavior_fname'] = str(raw)
    cfg.update_self_on_disk()
    (sp.project_dir / 'behavior/behavior_config.yaml').write_text('behavior_video_filter: none\n')
    monkeypatch.chdir(sp.project_dir / 'snakemake')
    monkeypatch.setenv('WBFM_CONFIG_PATH', str(Path(__file__).parents[2] / 'utils/projects/wbfm_config.yaml'))
    assert snakemake('pipeline.smk', targets=['archive_behavior_video'], cores=2, force_use_threads=True)
    raw.rename(tmp_path / 'offline')
    assert snakemake('pipeline.smk', targets=['archive_behavior_video'], cores=2, force_use_threads=True,
                     forcetargets=True)
    with zarr.ZipStore(str(sp.project_dir / 'behavior/raw_stack.zarr.zip'), mode='r') as store:
        np.testing.assert_array_equal(zarr.open_array(store, mode='r')[:], frames)
