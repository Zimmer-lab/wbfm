"""Full-resolution behavior video I/O, independent of the background and pose pipeline."""
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from pathlib import Path
from typing import Optional

import dask.array as da
import numpy as np
import tifffile
import zarr
from imutils import MicroscopeDataReader
from numcodecs import Blosc

from wbfm.utils.external.custom_errors import RawDataFormatError
from wbfm.utils.general.compute_resources import usable_cpus

ARCHIVE_NAME = 'raw_stack.zarr.zip'
CHUNK_FRAMES = 10


def find_raw_video(location) -> Optional[Path]:
    """Resolve a configured file or a unique raw acquisition in a behavior folder."""
    if location is None or not Path(location).exists():
        return None
    location = Path(location)
    if location.is_file():
        if location.suffix != '.btf' or 'AVG' in location.name:
            raise RawDataFormatError(f"Expected a raw behavior BigTIFF or NDTiff folder, got {location}")
        return location

    # Processed stacks and masks can live alongside the acquisition in old projects.
    candidates = [p for p in location.iterdir() if p.is_file() and
                  p.name.endswith(('raw_stack.btf', '-BH_bigtiff.btf', '-BHbigtiff.btf'))]
    if (location / 'NDTiff.index').is_file():
        candidates.append(location)
    if len(candidates) > 1:
        raise RawDataFormatError(f"Multiple raw behavior videos in {location}: {candidates}")
    return candidates[0] if candidates else None


def require_raw_video(project_config) -> Path:
    location = project_config.get_behavior_raw_location()
    source = find_raw_video(location)
    if source is None:
        raise FileNotFoundError(f"No raw behavior BigTIFF or NDTiff found for {project_config.project_dir} "
                                f"(raw location: {location}). Restore the acquisition before archiving.")
    return source


def open_raw_video(source):
    """Return the backing reader and a lazy (time, y, x) array. Keep the time axis even for one frame."""
    reader = None
    try:
        if source.is_dir():
            reader = MicroscopeDataReader(source)
            frames = reader.dask_array
        else:
            reader = tifffile.TiffFile(source)
            if len(reader.series) != 1 or not reader.series[0].axes.endswith('YX'):
                raise ValueError("Expected one grayscale TIFF series")
            series = reader.series[0]
            if any(axis in 'CS' and n > 1 for axis, n in zip(series.axes, series.shape)):
                raise ValueError(f"Expected grayscale frames, got {series.axes} {series.shape}")
            # Avoid building a 40,000-task Dask graph for each batch of a long stack.
            chunks = (CHUNK_FRAMES, -1, -1) if series.ndim == 3 else None
            frames = da.from_zarr(reader.aszarr(), chunks=chunks)
        axes = tuple(i for i, size in enumerate(frames.shape[:-2]) if size == 1)
        frames = frames.squeeze(axis=axes)
        if frames.ndim == 2:
            frames = frames[None]
        if frames.ndim != 3 or min(frames.shape) == 0:
            raise ValueError(f"Expected (time, y, x), got {frames.shape}")
        return reader, frames
    except Exception as exc:
        if reader is not None:
            reader.close()
        raise RawDataFormatError(f"Cannot open raw behavior video {source}: {exc}") from exc


def open_archive(path) -> da.Array:
    """Open lazily and reject incomplete archives before Zarr can supply fill values."""
    store = None
    try:
        store = zarr.ZipStore(str(path), mode='r')
        video = zarr.open_array(store, mode='r')
        if video.ndim != 3 or min(video.shape) == 0 or video.nchunks_initialized != video.nchunks:
            raise ValueError(f"Expected a complete (time, y, x) array, got {video.shape} "
                             f"with {video.nchunks_initialized}/{video.nchunks} chunks")
        logging.warning("Raw behavior video unavailable. Using %s (filter=%s)", path, video.attrs.get('filter'))
        return da.from_zarr(video)
    except Exception as exc:
        if store is not None:
            store.close()
        raise ValueError(f"Cannot open project behavior video {path}: {exc}") from exc


def _filter_parameters(video, name):
    if name == 'none':
        return dict(filter=name)
    if name != 'nlm':
        raise ValueError(f"Unknown behavior_video_filter {name!r}. Choose 'nlm' or 'none'.")
    if video.dtype != np.uint8 or len(video) < 2:
        raise ValueError("NLM requires at least two uint8 frames. Set behavior_video_filter to 'none' "
                         "to archive the original pixels.")
    import cv2

    # Motion affects a minority of pixels. Take the spatial MAD of signed differences,
    # then the median across pairs to reject occasional whole-frame disturbances.
    starts = np.linspace(0, len(video) - 2, min(9, len(video) - 1), dtype=int).tolist()
    mads = []
    for i in starts:
        pair = video[i:i + 2].compute(scheduler='synchronous')
        diff = pair[1].astype(np.int16) - pair[0]
        mads.append(np.median(np.abs(diff - np.median(diff))))
    # Gaussian MAD = 0.67449 sigma. Independent frame differences double the variance.
    sigma = float(np.median(mads) / (0.67448975 * np.sqrt(2)))
    return dict(filter=name, sigma=sigma, sigma_estimator='median of frame difference MADs',
                sample_pair_starts=starts, h=1.5 * sigma, templateWindowSize=5, searchWindowSize=11,
                opencv_version=cv2.__version__)


def _write_chunks(video, target, params, workers):
    denoise = None
    if params['filter'] == 'nlm':
        import cv2
        denoise = partial(cv2.fastNlMeansDenoising, h=params['h'], templateWindowSize=params['templateWindowSize'],
                          searchWindowSize=params['searchWindowSize'])
        # Use the pool for frame parallelism, without nesting OpenCV's own worker pool.
        previous_threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(video), CHUNK_FRAMES):
                chunk = slice(start, start + CHUNK_FRAMES)
                frames = video[chunk].compute(scheduler='synchronous')
                if denoise:
                    frames = np.stack(list(pool.map(denoise, frames)))
                target[chunk] = frames
    finally:
        if denoise:
            cv2.setNumThreads(previous_threads)


def archive_behavior_video(project_config, workers=None, overwrite=False) -> Path:
    """Write from the acquisition only. Publish the closed zip atomically beside the behavior config."""
    behavior = project_config.get_behavior_config()
    output = Path(behavior.absolute_subfolder) / ARCHIVE_NAME
    source = require_raw_video(project_config)
    if output.exists() and not overwrite:
        raise FileExistsError(f"Behavior archive already exists: {output}. Use --overwrite to replace it.")
    workers = min(CHUNK_FRAMES, usable_cpus(), workers if workers is not None else CHUNK_FRAMES)
    if workers < 1:
        raise ValueError("workers must be positive")

    reader, video = open_raw_video(source)
    with closing(reader):
        params = _filter_parameters(video, behavior.config.get('behavior_video_filter', 'nlm'))
        temporary = output.with_name(output.name + '.partial')
        store = zarr.ZipStore(str(temporary), mode='x')
        try:
            with store:
                target = zarr.create(shape=video.shape, dtype=video.dtype, store=store,
                                     chunks=(CHUNK_FRAMES, *video.shape[1:]),
                                     compressor=Blosc(cname='zstd', clevel=5, shuffle=Blosc.NOSHUFFLE))
                target.attrs.update(axes='TYX', **params)
                _write_chunks(video, target, params, workers)
            temporary.replace(output)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    return output
