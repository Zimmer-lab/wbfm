"""The background reading of volumes for napari must give the same data as the zarr array itself."""
import copy

import numpy as np
import pytest
import zarr

from wbfm.utils.external.utils_zarr import ReadAheadVolumes, read_ahead_if_zarr


@pytest.fixture
def video():
    return zarr.array(np.random.default_rng(0).integers(0, 99, (6, 3, 4, 5)), chunks=(1, 3, 4, 5))


class Drive:
    """Remembers which volumes were read, and can be disconnected"""
    def __init__(self, video):
        self.video, self.shape, self.reads, self.available = video, video.shape, [], True

    def __getitem__(self, t):
        self.reads.append(t)
        if not self.available:
            raise OSError('The network drive is not available')
        return self.video[t]


def test_same_values_and_each_volume_is_read_once(video):
    volumes, everything = ReadAheadVolumes(Drive(video)), slice(None)
    for index in [(0, everything, everything, everything), (1, 2, everything, everything), (np.int64(2), ...),
                  (1, ...), (0, ...), (5, ...)]:
        np.testing.assert_array_equal(volumes[index], video[:][index])
    volumes._reader.shutdown(wait=True)
    assert sorted(volumes.data.reads) == [0, 1, 2, 3, 5]


def test_only_remembers_the_last_volumes(video):
    volumes = ReadAheadVolumes(Drive(video), num_volumes=3)
    for t in (0, 1, 2, 3, 0):
        np.testing.assert_array_equal(volumes[t, ...], video[t])
    assert len(volumes._volumes) == 3
    volumes._reader.shutdown(wait=True)
    assert volumes.data.reads.count(0) == 2


def test_errors_are_not_remembered(video):
    drive = Drive(video)
    volumes = ReadAheadVolumes(drive)
    volumes[0, ...]
    volumes._volumes[1].result()
    drive.available = False
    np.testing.assert_array_equal(volumes[1, ...], video[1])  # Now reads volume 2 in the background, which fails
    assert volumes._volumes[2].exception()
    drive.available = True
    np.testing.assert_array_equal(volumes[2, ...], video[2])
    drive.available = False
    with pytest.raises(OSError):
        volumes[5, ...]
    drive.available = True
    np.testing.assert_array_equal(volumes[5, ...], video[5])


def test_can_be_used_like_the_array(video):
    """Needed by napari, e.g. to save, duplicate or convert a layer"""
    volumes = read_ahead_if_zarr(video)
    assert (volumes.shape, volumes.dtype, volumes.ndim, volumes.size) == (video.shape, video.dtype, 4, video.size)
    np.testing.assert_array_equal(volumes[2:4], video[2:4])
    np.testing.assert_array_equal(np.asarray(volumes), video[:])
    np.testing.assert_array_equal(volumes.astype(np.uint16)[1], video[1])
    volumes[0, ...]
    np.testing.assert_array_equal(copy.deepcopy(volumes)[1, ...], video[1])


def test_only_wraps_zarr():
    data = np.zeros((2, 2, 2, 2))
    assert read_ahead_if_zarr(data) is data
