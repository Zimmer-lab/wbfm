"""Full-resolution behavior video I/O, independent of the background and pose pipeline."""
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import dask.array as da
import numpy as np
import tifffile
import zarr
from filelock import FileLock
from numcodecs import Blosc

from wbfm.utils.external.custom_errors import RawDataFormatError
from wbfm.utils.general.compute_resources import usable_cpus

ARCHIVE_NAME = 'raw_stack.zarr.zip'
CHUNK_FRAMES = 10


def _is_raw_bigtiff(path):
    # Older projects may have background-subtracted stacks and SAM2 masks beside the camera data.
    return path.suffix == '.btf' and 'AVG' not in path.name and not path.name.endswith('_mask.btf')


def find_raw_video(location) -> Optional[Path]:
    """Resolve a configured file or a unique raw acquisition in a behavior folder."""
    if location is None or not Path(location).exists():
        return None
    location = Path(location)
    if location.is_file():
        if not _is_raw_bigtiff(location):
            raise RawDataFormatError(f"Expected a raw behavior BigTIFF or NDTiff folder, got {location}")
        return location

    candidates = [p for p in location.iterdir() if _is_raw_bigtiff(p) and p.is_file()]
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


def _ndtiff_coordinates(reader):
    fixed = {axis: next(iter(values)) for axis, values in reader.axes.items() if axis != 'time'}
    return fixed, list(reader.axes.get('time', [None]))


def open_raw_video(source):
    """Return the backing reader and a lazy (time, y, x) array. Keep the time axis even for one frame."""
    reader = None
    try:
        if source.is_dir():
            from ndstorage import Dataset

            reader = Dataset(str(source))
            for axis, values in reader.axes.items():
                if axis == 'time':
                    for offset, t in enumerate(values):
                        if not isinstance(t, (int, np.integer)) or t != values[0] + offset:
                            raise ValueError(f"Expected consecutive NDTiff time coordinates, got {t} "
                                             f"at offset {offset} from {values[0]}")
                elif len(values) != 1:
                    raise ValueError(f"Expected a single {axis} in behavior NDTiff, got {len(values)}")
            # The union of axis values hides images with omitted coordinates.
            fixed, times = _ndtiff_coordinates(reader)
            if len(reader.index) != len(times):
                raise ValueError(f"Expected one NDTiff image per time point at coordinates {fixed}, "
                                 f"got {len(reader.index)} images for {len(times)} times")
            for t in times:
                if not reader.has_image(time=t, **fixed):
                    raise ValueError(f"Missing NDTiff image at time {t} with coordinates {fixed}")
            frames = reader.as_array()
            if frames.ndim != len(reader.axes) + 2:
                raise ValueError(f"Expected grayscale NDTiff images, got {frames.shape}")
        else:
            reader = tifffile.TiffFile(source)
            if len(reader.series) != 1 or not reader.series[0].axes.endswith('YX'):
                raise ValueError("Expected one grayscale TIFF series")
            series = reader.series[0]
            # Q and I are tifffile's generic page axes for unlabeled stacks.
            if any(axis not in 'TQI' and n > 1 for axis, n in zip(series.axes[:-2], series.shape)):
                raise ValueError(f"Expected grayscale frames over time, got {series.axes} {series.shape}")
            # tifffile would expose missing OME planes as all-zero frames via aszarr().
            for i, page in enumerate(series):
                if page is None:
                    raise ValueError(f"Missing TIFF page {i} in behavior series")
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


def _archive_array(store):
    """Reject incomplete archives before Zarr can supply fill values."""
    video = zarr.open_array(store, mode='r')
    if video.ndim != 3 or min(video.shape) == 0 or video.nchunks_initialized != video.nchunks:
        raise ValueError(f"Expected a complete (time, y, x) array, got {video.shape} "
                         f"with {video.nchunks_initialized}/{video.nchunks} chunks")
    if 'axes' in video.attrs and video.attrs['axes'] != 'TYX':
        raise ValueError(f"Expected TYX axes, got {video.attrs['axes']}")
    for index in np.ndindex(video.cdata_shape):
        # A stray chunk can make the count right even when a required chunk is missing.
        if video._chunk_key(index) not in store:
            raise ValueError(f"Missing behavior video chunk {index}")
    return video


def _verify_archive_pixels(video):
    # Decode in TYX order even for spatially tiled archives, excluding padding in the last chunk.
    expected = video.attrs.get('raw_sha256') if video.attrs.get('filter') == 'none' else None
    digest = sha256()
    for _, frames in _raw_chunks(video.__getitem__, len(video)):
        if expected is not None:
            digest.update(np.ascontiguousarray(frames))
    if expected is not None and digest.hexdigest() != expected:
        raise ValueError("Unfiltered archive pixels differ from the original pixel checksum")


def _check_acquisition(archived, source):
    expected = archived.attrs.get('raw_sha256')
    if not expected:
        raise ValueError(f"Missing original pixel checksum for comparison with acquisition {source}")
    reader, video = open_raw_video(source)
    with closing(reader):
        if video.shape != archived.shape or video.dtype != archived.dtype:
            raise ValueError(f"Shape or dtype differs from acquisition {source}")
        digest = sha256()
        for _, frames in _raw_chunks(_batch_reader(reader, video), len(video)):
            digest.update(np.ascontiguousarray(frames))
        if digest.hexdigest() != expected:
            raise ValueError(f"Original pixels differ from acquisition {source}")


def validate_archive(path, project_config=None):
    """Verify a retained recording and compare the original pixels if the acquisition is online."""
    try:
        with zarr.ZipStore(str(path), mode='r') as store:
            archived = _archive_array(store)
            _verify_archive_pixels(archived)
            if project_config is not None:
                source = find_raw_video(project_config.get_behavior_raw_location())
                if source is None:
                    logging.warning("Raw behavior video unavailable. Verified only archive integrity for %s", path)
                else:
                    _check_acquisition(archived, source)
    except RawDataFormatError:
        raise
    except Exception as exc:
        raise ValueError(f"Cannot verify behavior archive {path}: {exc}. Restore a known good copy or rebuild "
                         f"from raw data with python -m wbfm.scripts.archive_behavior_video "
                         f'"{Path(path).parent.parent}" --overwrite') from exc


def open_archive(path) -> da.Array:
    """Open the project copy lazily when the acquisition is missing."""
    return open_archive_with_metadata(path)[0]


def open_archive_with_metadata(path):
    """Read filter settings from the same open ZIP as the lazy pixels."""
    store = None
    try:
        store = zarr.ZipStore(str(path), mode='r')
        video = _archive_array(store)
        logging.warning("Raw behavior video unavailable. Using %s (filter=%s)", path, video.attrs.get('filter'))
        return da.from_zarr(video), dict(video.attrs)
    except Exception as exc:
        if store is not None:
            store.close()
        raise ValueError(f"Cannot open project behavior video {path}: {exc}") from exc


def _batch_reader(reader, video):
    if isinstance(reader, tifffile.TiffFile):
        return lambda chunk: video[chunk].compute(scheduler='synchronous')

    # ndstorage's array has a Dask task per frame. Read the actual acquisition
    # coordinates directly to avoid optimizing that entire graph for every slice.
    fixed, times = _ndtiff_coordinates(reader)

    def read_batch(chunk):
        frames = []
        for t in times[chunk]:
            frame = reader.read_image(time=t, **fixed)
            if frame.dtype != video.dtype:
                raise RawDataFormatError(f"NDTiff frame at time {t} has dtype {frame.dtype}, expected {video.dtype}")
            frames.append(frame)
        return np.stack(frames)

    return read_batch


def _raw_chunks(read_batch, length):
    for start in range(0, length, CHUNK_FRAMES):
        chunk = slice(start, start + CHUNK_FRAMES)
        yield chunk, read_batch(chunk)


def _filter_parameters(video, name, read_batch):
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
        pair = read_batch(slice(i, i + 2))
        diff = pair[1].astype(np.int16) - pair[0]
        mads.append(np.median(np.abs(diff - np.median(diff))))
    # Gaussian MAD = 0.67449 sigma. Independent frame differences double the variance.
    sigma = float(np.median(mads) / (0.67448975 * np.sqrt(2)))
    return dict(filter=name, sigma=sigma, sigma_estimator='median of frame difference MADs',
                sample_pair_starts=starts, h=1.5 * sigma, templateWindowSize=5, searchWindowSize=11,
                opencv_version=cv2.__version__)


def _write_chunks(read_batch, target, params, workers):
    digest = sha256()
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
            for chunk, frames in _raw_chunks(read_batch, len(target)):
                digest.update(np.ascontiguousarray(frames))
                if denoise:
                    frames = np.stack(list(pool.map(denoise, frames)))
                target[chunk] = frames
    finally:
        if denoise:
            cv2.setNumThreads(previous_threads)
    return digest.hexdigest()


def archive_behavior_video(project_config, workers=None, overwrite=False) -> Path:
    """Write from the acquisition only. Publish the closed zip atomically beside the behavior config."""
    behavior = project_config.get_behavior_config()
    output = Path(behavior.absolute_subfolder) / ARCHIVE_NAME
    source = require_raw_video(project_config)
    workers = min(CHUNK_FRAMES, usable_cpus(), workers if workers is not None else CHUNK_FRAMES)
    if workers < 1:
        raise ValueError("workers must be positive")

    # The OS releases the lock on process exit. A killed writer's staging area
    # cannot collide with a retry, even when replacing a finished recording.
    with FileLock(str(output) + '.lock', timeout=0):
        if output.exists() and not overwrite:
            raise FileExistsError(f"Behavior archive already exists: {output}. Use --overwrite to replace it.")
        reader, video = open_raw_video(source)
        with closing(reader), TemporaryDirectory(dir=output.parent, prefix='.behavior-video-') as staged:
            read_batch = _batch_reader(reader, video)
            params = _filter_parameters(video, behavior.config.get('behavior_video_filter', 'nlm'), read_batch)
            temporary = Path(staged) / output.name
            with zarr.ZipStore(str(temporary), mode='x') as store:
                target = zarr.create(shape=video.shape, dtype=video.dtype, store=store,
                                     chunks=(CHUNK_FRAMES, *video.shape[1:]),
                                     compressor=Blosc(cname='zstd', clevel=5, shuffle=Blosc.NOSHUFFLE))
                raw_sha256 = _write_chunks(read_batch, target, params, workers)
                target.attrs.update(axes='TYX', acquisition=source.name, raw_sha256=raw_sha256, **params)
            temporary.replace(output)
    return output
