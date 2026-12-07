"""Watershed segmentation from GT centroids (the Harvard / Leifer converters) on a synthetic volume."""
import numpy as np

from wbfm.utils.nwb.utils_nwb_export import _iter_segment_video


def _video():
    video = np.zeros((1, 12, 12, 6), dtype=np.uint16)
    video[0, 2:5, 2:5, 1:4] = 20  # a bright object around (3, 3, 2)
    video[0, 8, 8, 3] = 2         # a dim one: its centroid voxel is at or below the noise threshold
    return video


def test_dim_centroid_gets_a_mask_without_changing_the_video():
    video = _video()
    before = video.copy()
    seg = _iter_segment_video(video, np.array([[3., 3., 2.], [8., 8., 3.]]), 0, 3, np.uint16, 0.5).compute()
    # the input is the array the converters also write as image data, so it must not change
    np.testing.assert_array_equal(video, before)
    assert seg[3, 3, 2] == 1 and seg[8, 8, 3] == 2
    assert (seg == 2).sum() == 1  # only the raised centroid voxel


def test_converter_module_imports():
    import wbfm.utils.nwb.convert_harvard_data as m
    assert hasattr(m, 'convert_harvard_to_nwb')


def test_segment_video_with_a_client_leaves_the_video_unchanged():
    from dask.distributed import Client
    from wbfm.utils.nwb.utils_nwb_export import segment_from_centroids_using_watershed
    video = np.concatenate([_video(), _video()])
    before = video.copy()
    centroids = [np.array([[3., 3., 2.], [8., 8., 3.]])] * 2
    with Client(processes=False, n_workers=1, threads_per_worker=2):
        seg = segment_from_centroids_using_watershed(centroids, video).compute()
    np.testing.assert_array_equal(video, before)
    assert seg.shape == video.shape and seg[1, 3, 3, 2] == 1 and seg[1, 8, 8, 3] == 2
