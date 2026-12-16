"""Project copy of the full-resolution behavior video, for use after the raw data is deleted."""
import os
from pathlib import Path

import dask
import dask.array as da
import numpy as np
import zarr
from numcodecs import Blosc

BEHAVIOR_VIDEO_ZARR_NAME = 'raw_stack.zarr.zip'
CHUNK_FRAMES = 10
NLM_H_PER_SIGMA = 1.5
NLM_TEMPLATE_WINDOW = 5
NLM_SEARCH_WINDOW = 11


def estimate_noise_sigma(video, num_pairs=9) -> float:
    """Gaussian noise level from the MAD of differences between adjacent frames, sampled across the video."""
    starts = np.linspace(0, len(video) - 2, min(num_pairs, len(video) - 1), dtype=int)
    mads = []
    for i in starts:
        pair = np.asarray(video[i:i + 2]).astype(np.float32)
        diff = pair[1] - pair[0]
        mads.append(np.median(np.abs(diff - np.median(diff))))
    # MAD = 0.6745 sigma for Gaussian noise; the difference of two frames has twice the variance
    return float(np.median(mads) / (0.6745 * np.sqrt(2)))


def _nlm_filter_frames(frames, h):
    import cv2
    return np.stack([cv2.fastNlMeansDenoising(f, None, h, NLM_TEMPLATE_WINDOW, NLM_SEARCH_WINDOW) for f in frames])


def write_behavior_video_zarr(video, output_fname, filter_mode='nlm', num_workers=10) -> Path:
    """
    Write a (time, y, x) uint8 video as a zipped zarr array, optionally denoised with OpenCV non-local means.

    The video is read, filtered and written in chunks of CHUNK_FRAMES full frames using a pool of num_workers
    threads, so it never needs to fit in memory. The output is written to a temporary file and renamed on success.
    """
    output_fname = Path(output_fname)
    video = da.asarray(video)
    if video.ndim != 3:
        raise ValueError(f"Expected a (time, y, x) video, got shape {video.shape}")
    video = video.rechunk((CHUNK_FRAMES, -1, -1))

    attrs = dict(filter=filter_mode)
    if filter_mode == 'nlm':
        if video.dtype != np.uint8:
            raise ValueError(f"NLM filtering requires uint8 frames, got {video.dtype}; use filter_mode='none'")
        sigma = estimate_noise_sigma(video)
        h = NLM_H_PER_SIGMA * sigma
        attrs.update(sigma=sigma, h=h, h_per_sigma=NLM_H_PER_SIGMA, templateWindowSize=NLM_TEMPLATE_WINDOW,
                     searchWindowSize=NLM_SEARCH_WINDOW)
        video = video.map_blocks(_nlm_filter_frames, h=h, dtype=video.dtype)
    elif filter_mode != 'none':
        raise ValueError(f"Unknown filter_mode {filter_mode!r}; use 'nlm' or 'none'")

    tmp_fname = output_fname.with_name(output_fname.name + '.tmp')
    with zarr.ZipStore(str(tmp_fname), mode='w') as store:
        z = zarr.create(shape=video.shape, chunks=(CHUNK_FRAMES, *video.shape[1:]), dtype=video.dtype, store=store,
                        compressor=Blosc(cname='zstd', clevel=5, shuffle=Blosc.NOSHUFFLE))
        z.attrs.update(attrs)
        with dask.config.set(scheduler='threads', num_workers=num_workers):
            da.store(video, z, lock=False)
    os.replace(tmp_fname, output_fname)
    return output_fname


def open_behavior_video_zarr(fname) -> da.Array:
    """Lazily open a video written by write_behavior_video_zarr."""
    return da.from_zarr(zarr.open_array(zarr.ZipStore(str(fname), mode='r'), mode='r'))
