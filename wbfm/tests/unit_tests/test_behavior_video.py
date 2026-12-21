"""Project copy of the full-resolution behavior video (wbfm/scripts/archive_behavior_video.py)."""
import cv2
import dask.array as da
import numpy as np
import pytest
import tifffile
import zarr
from numcodecs import Blosc

from wbfm.scripts.archive_behavior_video import main
from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
from wbfm.utils.general.postures import behavior_video
from wbfm.utils.general.postures.behavior_video import open_behavior_video_zarr, write_behavior_video_zarr
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.projects.project_config_classes import ModularProjectConfig


@pytest.fixture
def frames():
    # Gaussian noise (sigma 2.1) plus a moving bright feature; 23 frames gives a partial last chunk
    frames = np.random.default_rng(42).normal(120, 2.1, (23, 48, 56)).round().astype(np.uint8)
    for t, frame in enumerate(frames):
        frame[10:20, t:t + 5] += 60
    return frames


def _attrs(fname):
    with zarr.ZipStore(str(fname), mode='r') as store:
        z = zarr.open_array(store, mode='r')
        return dict(z.attrs), z.chunks, z.compressor


def test_unfiltered_round_trip_is_exact(tmp_path, frames):
    fname = write_behavior_video_zarr(frames, tmp_path / 'video.zarr.zip', filter_mode='none', num_workers=2)
    np.testing.assert_array_equal(open_behavior_video_zarr(fname).compute(), frames)
    attrs, chunks, compressor = _attrs(fname)
    assert attrs == {'filter': 'none'}
    assert chunks == (10, 48, 56)
    assert compressor == Blosc(cname='zstd', clevel=5, shuffle=Blosc.NOSHUFFLE)
    assert not (tmp_path / 'video.zarr.zip.tmp').exists()


def test_nlm_frames_and_attrs(tmp_path, frames):
    fname = write_behavior_video_zarr(frames, tmp_path / 'video.zarr.zip', num_workers=3)
    attrs, _, _ = _attrs(fname)
    assert attrs['filter'] == 'nlm'
    assert attrs['sigma'] == pytest.approx(2.1, abs=0.15)
    assert attrs['h'] == pytest.approx(1.5 * attrs['sigma'])
    assert (attrs['templateWindowSize'], attrs['searchWindowSize']) == (5, 11)
    expected = np.stack([cv2.fastNlMeansDenoising(f, None, attrs['h'], 5, 11) for f in frames])
    assert not np.array_equal(expected, frames)
    np.testing.assert_array_equal(open_behavior_video_zarr(fname).compute(), expected)


def test_chunked_input_equals_whole_video(tmp_path, frames):
    whole = write_behavior_video_zarr(frames, tmp_path / 'whole.zarr.zip', num_workers=1)
    chunked = write_behavior_video_zarr(da.from_array(frames, chunks=(3, -1, -1)), tmp_path / 'chunked.zarr.zip')
    assert _attrs(whole)[0] == _attrs(chunked)[0]
    np.testing.assert_array_equal(open_behavior_video_zarr(whole).compute(),
                                  open_behavior_video_zarr(chunked).compute())


def test_failed_write_leaves_existing_output(tmp_path, frames, monkeypatch):
    fname = write_behavior_video_zarr(frames, tmp_path / 'video.zarr.zip', filter_mode='none')
    original = fname.read_bytes()

    def fail(*args, **kwargs):
        raise RuntimeError('filter failed')

    monkeypatch.setattr(behavior_video, '_nlm_filter_frames', fail)
    with pytest.raises(RuntimeError, match='filter failed'):
        write_behavior_video_zarr(frames, fname)
    assert fname.read_bytes() == original


def test_project_falls_back_to_copy_after_raw_deleted(tmp_path, frames, caplog):
    sp = make_synthetic_project(tmp_path)
    raw = tmp_path / 'worm-BH'
    raw.mkdir()
    tifffile.imwrite(raw / 'raw_stack.btf', frames, bigtiff=True, photometric='minisblack')
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    cfg.config['behavior_bigtiff_fname'] = str(raw / 'raw_stack.btf')
    cfg.update_self_on_disk()

    def load_posture():
        return ProjectData.load_final_project_data_from_config(sp.project_dir).worm_posture_class

    np.testing.assert_array_equal(load_posture().raw_behavior_video.compute(), frames)
    main([str(sp.project_dir), '--filter', 'none', '--workers', '2'])
    with pytest.raises(FileExistsError):
        main([str(sp.project_dir)])

    raw.rename(tmp_path / 'deleted')
    posture = load_posture()
    np.testing.assert_array_equal(posture.raw_behavior_video.compute(), frames)

    posture.behavior_video_zarr_fname().unlink()
    assert load_posture().raw_behavior_video is None
    assert 'No behavior video found' in caplog.text


def test_missing_behavior_fname_folder_uses_archive(tmp_path, frames):
    sp = make_synthetic_project(tmp_path)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    cfg.config['behavior_fname'] = str(tmp_path / 'deleted-BH')
    cfg.update_self_on_disk()
    write_behavior_video_zarr(frames, sp.project_dir / 'behavior' / 'raw_stack.zarr.zip', filter_mode='none')

    posture = ProjectData.load_final_project_data_from_config(sp.project_dir).worm_posture_class
    np.testing.assert_array_equal(posture.raw_behavior_video.compute(), frames)


def test_raw_behavior_video_uses_archive_when_only_avg_remains(tmp_path, frames):
    sp = make_synthetic_project(tmp_path)
    raw = tmp_path / 'worm-BH'
    raw.mkdir()
    tifffile.imwrite(raw / 'raw_stack_AVG_background_subtracted.btf', np.zeros_like(frames),
                     bigtiff=True, photometric='minisblack')
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    cfg.config['behavior_bigtiff_fname'] = str(raw / 'raw_stack.btf')
    cfg.update_self_on_disk()
    write_behavior_video_zarr(frames, sp.project_dir / 'behavior' / 'raw_stack.zarr.zip', filter_mode='none')

    posture = ProjectData.load_final_project_data_from_config(sp.project_dir).worm_posture_class
    np.testing.assert_array_equal(posture.raw_behavior_video.compute(), frames)
