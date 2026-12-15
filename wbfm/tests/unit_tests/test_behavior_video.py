"""Full-resolution behavior video archiving and access without the raw data mount."""
import os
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
from wbfm.utils.general.postures.behavior_video import archive_behavior_video, validate_archive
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
    validate_archive(output, cfg)  # Compare against the original pixels even when the archive is filtered.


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
    assert not list(output.parent.glob('.behavior-video-*'))
    assert cv2.getNumThreads() == previous_threads


def test_retry_with_abandoned_partial_does_not_allow_concurrent_writes(project, monkeypatch):
    from wbfm.utils.general.postures import behavior_video

    cfg, _ = project
    output = Path(cfg.project_dir) / 'behavior/raw_stack.zarr.zip'
    output.with_name(output.name + '.partial').write_bytes(b'interrupted')
    archive_behavior_video(cfg)
    original = output.read_bytes()
    write = behavior_video._write_chunks

    def competing_writer(*args):
        with pytest.raises(TimeoutError, match='raw_stack'):
            archive_behavior_video(cfg, overwrite=True)
        assert output.read_bytes() == original
        return write(*args)

    monkeypatch.setattr(behavior_video, '_write_chunks', competing_writer)
    main([cfg.project_dir, '--overwrite'])


def _write_ndtiff(raw, frames, axis='time', times=None):
    from ndstorage import NDTiffDataset

    (raw / 'raw_stack.btf').unlink()
    with NDTiffDataset(str(raw), writable=True) as dataset:
        dataset.initialize({})
        for i, frame in enumerate(frames):
            coordinates = dict(position=2, time=0, channel=1, z=3)
            coordinates[axis] = i if times is None else times[i]
            dataset.put_image(coordinates, frame, {})
        dataset.finish()


@pytest.mark.parametrize('length', [1, 23])
def test_ndtiff_round_trip(project, frames, length):
    cfg, raw = project
    frames = frames[:length]
    _write_ndtiff(raw, frames)
    posture = WormFullVideoPosture(raw_behavior_subfolder=str(raw))
    assert posture.behavior_video_ndtiff_fname() == raw
    np.testing.assert_array_equal(posture.raw_behavior_video.compute(), frames)
    output = archive_behavior_video(cfg)
    validate_archive(output, cfg)
    with zarr.ZipStore(str(output), mode='r') as store:
        np.testing.assert_array_equal(zarr.open_array(store, mode='r')[:], frames)


@pytest.mark.parametrize('axis', ['channel', 'position', 'z'])
def test_ndtiff_non_time_axis_cannot_become_time(project, frames, axis):
    cfg, raw = project
    _write_ndtiff(raw, frames[:2], axis)
    with pytest.raises(RawDataFormatError, match=axis):
        archive_behavior_video(cfg)
    with pytest.raises(RawDataFormatError, match=axis):
        _ = WormFullVideoPosture(project_config=cfg).raw_behavior_video


def test_ndtiff_rejects_missing_time_points(project, frames):
    cfg, raw = project
    _write_ndtiff(raw, frames[:3], times=[0, 2, 3])
    with pytest.raises(RawDataFormatError, match='time'):
        archive_behavior_video(cfg)
    with pytest.raises(RawDataFormatError, match='time'):
        _ = WormFullVideoPosture(project_config=cfg).raw_behavior_video


@pytest.mark.parametrize('extra', [False, True])
def test_ndtiff_rejects_inconsistent_image_coordinates(project, frames, extra):
    from ndstorage import NDTiffDataset

    cfg, raw = project
    (raw / 'raw_stack.btf').unlink()
    coordinates = [{'time': 0}, {'time': 1, 'channel': 0}]
    if extra:
        coordinates.insert(1, {'time': 0, 'channel': 0})
    with NDTiffDataset(str(raw), writable=True) as dataset:
        dataset.initialize({})
        for coords, frame in zip(coordinates, frames):
            dataset.put_image(coords, frame, {})
        dataset.finish()
    with pytest.raises(RawDataFormatError, match='NDTiff.*coordinates'):
        _ = WormFullVideoPosture(project_config=cfg).raw_behavior_video
    with pytest.raises(RawDataFormatError, match='NDTiff.*coordinates'):
        archive_behavior_video(cfg)


@pytest.mark.parametrize('first_dtype,second_dtype', [('uint8', 'uint16'), ('uint16', 'uint8')])
def test_ndtiff_rejects_mixed_pixel_types_before_stacking(project, frames, first_dtype, second_dtype):
    cfg, raw = project
    second = np.full(frames.shape[1:], 2000 if second_dtype == 'uint16' else 100, dtype=second_dtype)
    _write_ndtiff(raw, [frames[0].astype(first_dtype), second])
    with pytest.raises(RawDataFormatError, match=f'time 1.*{second_dtype}.*{first_dtype}'):
        archive_behavior_video(cfg)
    assert not (Path(cfg.project_dir) / 'behavior/raw_stack.zarr.zip').exists()


@pytest.mark.parametrize('axes', ['ZYX', 'TZYX'])
def test_bigtiff_z_planes_cannot_become_time(project, frames, axes):
    cfg, raw = project
    stack = frames if axes == 'ZYX' else frames[None]
    tifffile.imwrite(raw / 'raw_stack.btf', stack, bigtiff=True, photometric='minisblack', metadata={'axes': axes})
    with pytest.raises(RawDataFormatError, match='Z'):
        archive_behavior_video(cfg)
    with pytest.raises(RawDataFormatError, match='Z'):
        _ = WormFullVideoPosture(project_config=cfg).raw_behavior_video


def test_bigtiff_rejects_missing_ome_page(project, frames):
    cfg, raw = project
    # OME declares three times but maps only the first and last to real pages.
    description = """<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
      <Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYCZT" Type="uint8"
          SizeX="56" SizeY="48" SizeC="1" SizeZ="1" SizeT="3">
        <Channel ID="Channel:0:0" SamplesPerPixel="1"/>
        <TiffData IFD="0" FirstT="0" PlaneCount="1"/>
        <TiffData IFD="1" FirstT="2" PlaneCount="1"/>
      </Pixels></Image></OME>"""
    tifffile.imwrite(raw / 'raw_stack.btf', frames[[0, 2]], bigtiff=True, photometric='minisblack',
                     metadata=None, description=description)
    with pytest.raises(RawDataFormatError, match='Missing TIFF page 1'):
        archive_behavior_video(cfg)
    with pytest.raises(RawDataFormatError, match='Missing TIFF page 1'):
        _ = WormFullVideoPosture(project_config=cfg).raw_behavior_video


def test_ndtiff_archiving_reads_frames_directly(project, frames, monkeypatch):
    from ndstorage import NDTiffDataset

    cfg, raw = project
    _write_ndtiff(raw, frames)
    read = NDTiffDataset.read_image
    times = []

    def track_read(reader, **coords):
        times.append(coords['time'])
        return read(reader, **coords)

    monkeypatch.setattr(NDTiffDataset, 'read_image', track_read)
    monkeypatch.setattr(da.Array, 'compute', Mock(side_effect=AssertionError('computing the full graph')))
    archive_behavior_video(cfg)
    assert times == list(range(len(frames)))


@pytest.mark.parametrize('key', ['behavior_fname', 'behavior_bigtiff_fname'])
def test_pipeline_uses_configured_acquisition_instead_of_red_sibling(project, frames, key):
    cfg, inferred = project
    configured = inferred.parent.parent / 'other' / 'camera'
    configured.mkdir(parents=True)
    btf = configured / 'raw_stack.btf'
    tifffile.imwrite(btf, frames[::-1], bigtiff=True, photometric='minisblack')
    if key == 'behavior_bigtiff_fname':
        (configured / 'other.btf').touch()
    cfg.config[key] = str(btf if key == 'behavior_bigtiff_fname' else configured)
    parent, folder, *_, pipeline_btf = cfg.get_folders_for_behavior_pipeline(crash_if_no_background=False)
    assert (Path(parent), Path(folder), Path(pipeline_btf)) == (configured.parent, configured, btf)
    with zarr.ZipStore(str(archive_behavior_video(cfg)), mode='r') as store:
        np.testing.assert_array_equal(zarr.open_array(store, mode='r')[:], frames[::-1])


def test_unique_bigtiff_is_preferred_over_archive_and_ambiguity_fails(project, frames):
    cfg, raw = project
    archive_behavior_video(cfg)
    (raw / 'raw_stack.btf').unlink()
    recording = raw / 'recording.btf'
    tifffile.imwrite(recording, frames[::-1], bigtiff=True, photometric='minisblack')
    posture = WormFullVideoPosture(project_config=cfg)
    np.testing.assert_array_equal(posture.raw_behavior_video.compute(), frames[::-1])
    assert Path(cfg.get_folders_for_behavior_pipeline(False)[-1]) == recording
    (raw / 'second.btf').touch()
    with pytest.raises(RawDataFormatError, match='Multiple raw behavior'):
        cfg.get_folders_for_behavior_pipeline(False)
    with pytest.raises(RawDataFormatError, match='Multiple raw behavior'):
        archive_behavior_video(cfg, overwrite=True)


@pytest.mark.parametrize('ndtiff', [False, True])
def test_pipeline_ignores_generated_mask(project, frames, ndtiff):
    cfg, raw = project
    if ndtiff:
        _write_ndtiff(raw, frames)
    mask = raw / 'raw_stack_mask.btf'
    mask.touch()
    _, folder, *_, btf = cfg.get_folders_for_behavior_pipeline(crash_if_no_background=False)
    assert (Path(btf) if Path(btf).exists() else Path(folder)) == (raw if ndtiff else raw / 'raw_stack.btf')
    archive_behavior_video(cfg)
    cfg.config['behavior_bigtiff_fname'] = str(mask)
    with pytest.raises(RawDataFormatError, match='raw_stack_mask'):
        cfg.get_folders_for_behavior_pipeline(False)


def test_pipeline_resolves_existing_bigtiff_relative_to_acquisition(project, monkeypatch):
    cfg, raw = project
    legacy = raw / 'worm-Ch0-BH_bigtiff.btf'
    (raw / 'raw_stack.btf').rename(legacy)
    (raw / 'raw_stack_AVG_background_subtracted.btf').touch()
    monkeypatch.chdir(cfg.project_dir)
    *_, btf = cfg.get_folders_for_behavior_pipeline(crash_if_no_background=False)
    assert Path(btf) == legacy
    assert WormFullVideoPosture(project_config=cfg).behavior_video_btf_fname(raw=True) == legacy


@pytest.mark.parametrize('key,red', [('red_fname', 'acq/Ch0'), ('red_bigtiff_fname', 'acq/Ch0/red.btf')])
def test_inferred_video_relative_to_project_not_launch_directory(project, frames, monkeypatch, key, red):
    cfg, raw = project
    folder = Path(cfg.project_dir)
    (folder / 'project_config.yaml').write_text(f'{key}: {red}\n')
    raw.parent.rename(folder / 'acq')
    other = folder.parent / 'acq' / 'other-BH'
    other.mkdir(parents=True)
    tifffile.imwrite(other / 'raw_stack.btf', frames[::-1], bigtiff=True, photometric='minisblack')
    monkeypatch.chdir(folder.parent)
    main([str(folder)])
    with zarr.ZipStore(str(folder / 'behavior/raw_stack.zarr.zip'), mode='r') as store:
        np.testing.assert_array_equal(zarr.open_array(store, mode='r')[:], frames)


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


def test_analysis_cleanup_preserves_only_copy_of_recording(project, frames):
    from wbfm.utils.projects.utils_project import delete_all_analysis_files

    cfg, raw = project
    output = archive_behavior_video(cfg)
    (raw / 'raw_stack.btf').unlink()
    result = output.parent / 'hilbert_inst_amplitude.csv'
    result.touch()
    delete_all_analysis_files(str(Path(cfg.project_dir) / 'project_config.yaml'))
    assert not result.exists()
    np.testing.assert_array_equal(WormFullVideoPosture(project_config=cfg).raw_behavior_video.compute(), frames)


def test_posture_reopens_replaced_archive(project, frames):
    cfg, raw = project
    settings = Path(cfg.get_behavior_config().absolute_self_path)
    settings.write_text('behavior_video_filter: nlm\n')
    archive_behavior_video(cfg)
    offline = raw.rename(raw.with_name('offline'))
    posture = WormFullVideoPosture(project_config=cfg)
    assert not np.array_equal(posture.raw_behavior_video.compute(), frames)
    offline.rename(raw)
    settings.write_text('behavior_video_filter: none\n')
    archive_behavior_video(cfg, overwrite=True)
    raw.rename(offline)
    np.testing.assert_array_equal(posture.raw_behavior_video.compute(), frames)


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


@pytest.mark.parametrize('key', ['1.0.0', '8.0.0'])
def test_archive_validation_rejects_bad_data_even_with_correct_chunk_count(tmp_path, key):
    output = tmp_path / 'raw_stack.zarr.zip'
    with zarr.ZipStore(str(output), mode='w') as store:
        video = zarr.create(shape=(20, 12, 12), chunks=(10, 12, 12), dtype='uint8', store=store)
        video[:10] = 100
        store[key] = b'broken'
        assert video.nchunks_initialized == video.nchunks
    with pytest.raises(ValueError, match='raw_stack.zarr.zip.*--overwrite'):
        validate_archive(output)


def test_archive_without_checksum_is_only_reusable_offline(project, frames):
    cfg, raw = project
    output = Path(cfg.project_dir) / 'behavior/raw_stack.zarr.zip'
    with zarr.ZipStore(str(output), mode='w') as store:
        video = zarr.array(frames, store=store)
        video.attrs.update(axes='TYX', filter='none')
    with pytest.raises(ValueError, match='checksum.*--overwrite'):
        validate_archive(output, cfg)
    raw.rename(raw.with_name('offline'))
    validate_archive(output, cfg)


def test_unfiltered_archive_checks_decoded_pixels_online_and_offline(project, frames):
    cfg, raw = project
    output = archive_behavior_video(cfg)
    with zarr.ZipStore(str(output), mode='r') as store:
        attrs = dict(zarr.open_array(store, mode='r').attrs)
    with zarr.ZipStore(str(output), mode='w') as store:
        video = zarr.array(np.zeros_like(frames), chunks=(10, *frames.shape[1:]), store=store)
        video.attrs.update(attrs)
    with pytest.raises(ValueError, match='checksum.*--overwrite'):
        validate_archive(output, cfg)
    raw.rename(raw.with_name('offline'))
    with pytest.raises(ValueError, match='checksum.*--overwrite'):
        validate_archive(output, cfg)


def test_conflicting_config_and_unavailable_drive(project, frames, monkeypatch):
    cfg, raw = project
    cfg.config.update(behavior_fname=str(raw), behavior_bigtiff_fname=str(raw / 'raw_stack.btf'))
    with pytest.raises(RawDataFormatError, match='Specify only one'):
        archive_behavior_video(cfg)
    with pytest.raises(RawDataFormatError, match='Specify only one'):
        cfg.get_folders_for_behavior_pipeline(False)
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


@pytest.fixture
def workflow_project(tmp_path, monkeypatch, frames):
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
    return cfg, raw


def test_archive_rule_without_background(workflow_project, tmp_path, frames):
    from snakemake import snakemake

    cfg, raw = workflow_project
    assert snakemake('pipeline.smk', targets=['archive_behavior_video'], cores=2, force_use_threads=True)
    raw.rename(tmp_path / 'offline')
    assert snakemake('pipeline.smk', targets=['archive_behavior_video'], cores=2, force_use_threads=True,
                     forcetargets=True)
    with zarr.ZipStore(str(Path(cfg.project_dir) / 'behavior/raw_stack.zarr.zip'), mode='r') as store:
        np.testing.assert_array_equal(zarr.open_array(store, mode='r')[:], frames)


@pytest.mark.parametrize('redirect', [True, False])
def test_workflow_rejects_changed_acquisition(workflow_project, frames, redirect):
    from snakemake import snakemake

    cfg, raw = workflow_project
    output = archive_behavior_video(cfg)
    original = output.read_bytes()
    replacement = raw / ('replacement.btf' if redirect else 'raw_stack.btf')
    tifffile.imwrite(replacement, frames[:12] if redirect else frames[::-1], bigtiff=True, photometric='minisblack')
    if redirect:
        cfg.config.update(behavior_fname=None, behavior_bigtiff_fname=str(replacement))
        cfg.update_self_on_disk()
    messages = []
    assert not snakemake('pipeline.smk', targets=['archive_behavior_video'], cores=1, force_use_threads=True,
                         log_handler=[messages.append])
    assert 'acquisition' in str(messages) and '--overwrite' in str(messages)
    assert output.read_bytes() == original


def test_workflow_protects_archive_published_before_job_preparation(workflow_project, monkeypatch):
    from snakemake import snakemake
    from snakemake.jobs import Job

    cfg, raw = workflow_project
    prepare = Job.prepare
    published = []

    def publish_first(job):
        if job.name == 'archive_behavior_video':
            output = archive_behavior_video(cfg)
            published.append((output, output.read_bytes()))
            raw.rename(raw.with_name('offline'))
        prepare(job)

    monkeypatch.setattr(Job, 'prepare', publish_first)
    success = snakemake('pipeline.smk', targets=['archive_behavior_video'], cores=1, force_use_threads=True)
    [(path, data)] = published
    assert path.read_bytes() == data
    assert success


def test_workflow_marker_cannot_replace_missing_archive(workflow_project):
    from snakemake import snakemake

    cfg, _ = workflow_project
    (Path(cfg.project_dir) / 'behavior/raw_stack.zarr.zip.done').touch()
    for target in ('archive_behavior_video', 'behavior'):
        messages = []
        assert not snakemake('pipeline.smk', targets=[target], cores=1, dryrun=True, log_handler=[messages.append])
        assert 'Missing behavior archive' in str(messages)


def test_completed_behavior_targets_without_raw_video(workflow_project):
    from snakemake import snakemake

    cfg, raw = workflow_project
    archive = archive_behavior_video(cfg)
    (raw / 'raw_stack.btf').unlink()
    for filename in ('behavioral_summary_figure.pdf', 'hilbert_inst_amplitude.csv'):
        (archive.parent / filename).write_text('done')
    for target in ('behavior', 'traces_and_behavior'):
        assert snakemake('pipeline.smk', targets=[target], cores=1, dryrun=True)
    assert not snakemake('pipeline.smk', targets=['tiff2avi'], cores=1, dryrun=True)


@pytest.fixture
def completed_behavior(workflow_project):
    cfg, raw = workflow_project
    folder = Path(cfg.project_dir) / 'behavior'
    for name in ('skeleton_spline_K__equi_dist_segment_2D_smoothed_signed.csv', 'principal_components.csv',
                 'beh_annotation.csv', 'raw_worm_speed.csv', 'signed_worm_speed.csv', 'turns_annotation.csv',
                 'behavioral_summary_figure.pdf', 'hilbert_regenerated_carrier.csv', 'hilbert_inst_freq.csv',
                 'hilbert_inst_phase.csv', 'hilbert_inst_amplitude.csv'):
        path = folder / name
        path.write_text('existing')
        os.utime(path, (1, 1))
    archive_behavior_video(cfg)
    raw.rename(raw.with_name('offline'))
    return folder


def test_archiving_does_not_invalidate_hilbert_results(completed_behavior):
    from snakemake import snakemake

    messages = []
    assert snakemake('pipeline.smk', targets=['behavior'], cores=1, dryrun=True, log_handler=[messages.append])
    assert not [m for m in messages if m['level'] == 'job_info']


@pytest.mark.parametrize('local_copy', [True, False])
def test_stage_is_an_input_to_speed_and_figure_offline(completed_behavior, tmp_path, local_copy):
    from snakemake import snakemake

    stage = tmp_path / 'worm-TablePosRecord.txt'
    stage.touch()
    if local_copy:
        stage = completed_behavior / stage.name
        stage.touch()
    messages = []
    assert snakemake('pipeline.smk', targets=['behavior'], cores=1, dryrun=True, log_handler=[messages.append])
    jobs = {m['name']: m['input'] for m in messages if m['level'] == 'job_info'}
    for name in ('calculate_parameters', 'make_behaviour_figure'):
        assert str(stage) in jobs[name]


@pytest.mark.parametrize('target,count', [('behavior', 0), ('behavior', 2), ('calculate_parameters', 0)])
def test_offline_rerun_protects_results_without_unique_stage_file(completed_behavior, target, count):
    from snakemake import snakemake

    for i in range(count):
        (completed_behavior / f'{i}-TablePosRecord.txt').touch()
    (completed_behavior / 'turns_annotation.csv').touch()
    messages = []
    assert not snakemake('pipeline.smk', targets=[target], cores=1, force_use_threads=True,
                         forcetargets=target == 'calculate_parameters', log_handler=[messages.append])
    assert (completed_behavior / 'behavioral_summary_figure.pdf').read_text() == 'existing'
    assert (completed_behavior / 'raw_worm_speed.csv').read_text() == 'existing'
    assert 'TablePosRecord.txt' in str(messages)


def test_inaccessible_behavior_folder_only_blocks_behavior_targets(workflow_project, monkeypatch):
    from snakemake import snakemake

    _, raw = workflow_project
    iterdir = Path.iterdir

    def deny_raw(path):
        if path == raw:
            raise PermissionError(f'Permission denied: {path}')
        return iterdir(path)

    monkeypatch.setattr(Path, 'iterdir', deny_raw)
    assert snakemake('pipeline.smk', targets=['traces'], cores=1, dryrun=True)
    for target in ('archive_behavior_video', 'behavior', 'tiff2avi'):
        messages = []
        assert not snakemake('pipeline.smk', targets=[target], cores=1, dryrun=True, log_handler=[messages.append])
        assert 'Permission denied' in str(messages) and str(raw) in str(messages)


def test_workflow_rejects_broken_archive_only_for_behavior_targets(tmp_path, monkeypatch):
    from snakemake import snakemake

    sp = make_synthetic_project(tmp_path)
    archive = sp.project_dir / 'behavior/raw_stack.zarr.zip'
    archive.write_bytes(b'broken')
    monkeypatch.chdir(sp.project_dir / 'snakemake')
    monkeypatch.setenv('WBFM_CONFIG_PATH', str(Path(__file__).parents[2] / 'utils/projects/wbfm_config.yaml'))
    assert snakemake('pipeline.smk', targets=['traces'], cores=1, dryrun=True)
    for target in ('archive_behavior_video', 'behavior', 'traces_and_behavior'):
        messages = []
        assert not snakemake('pipeline.smk', targets=[target], cores=1, force_use_threads=True,
                            log_handler=[messages.append])
        assert '--overwrite' in str(messages)
        assert archive.read_bytes() == b'broken'
