import logging
import os
import shutil
import zipfile
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Union

import numpy as np
import zarr


def get_unzipped_zarr_path(fname: Union[str, Path]) -> str:
    """Path of the zarr folder corresponding to a (possibly) zipped zarr, e.g. masks.zarr.zip -> masks.zarr"""
    # Normalize e.g. a trailing slash, which would otherwise give 'masks.zarr/.zip' (inside the folder)
    fname = os.path.normpath(str(fname))
    if fname.endswith('.zip'):
        fname = fname[:-len('.zip')]
    return fname


def get_zipped_zarr_path(fname: Union[str, Path]) -> str:
    """Path of the zip store corresponding to a zarr folder, e.g. masks.zarr -> masks.zarr.zip"""
    return get_unzipped_zarr_path(fname) + '.zip'


def resolve_zarr_path(fname: Union[str, Path]) -> Path:
    """Find a finished mask store, preferring the verified ZIP over a partly cleaned-up directory."""
    path = Path(fname)
    if path.name.endswith(('.zarr', '.zarr.zip')):
        archive = Path(get_zipped_zarr_path(path))
        if archive.is_file():
            return archive
        folder = Path(get_unzipped_zarr_path(path))
        if folder.is_dir():
            return folder
    return path


def is_zarr_folder(fname: Union[str, Path]) -> bool:
    """True if fname is a zarr folder (DirectoryStore) containing an array or a group at its root"""
    return os.path.isfile(os.path.join(fname, '.zarray')) or os.path.isfile(os.path.join(fname, '.zgroup'))


def zip_raw_data_zarr(raw_fname, delete_original=True, verbose=1):
    """
    Copies a zarr folder (DirectoryStore) into a single-file zarr ZipStore next to it, i.e. foo.zarr -> foo.zarr.zip

    The zip is first written to a temporary file and then renamed, so a crash never leaves a partial zip at the
    final path (which would look like a finished file to snakemake and the status checks).
    """
    out_fname_zip = Path(get_zipped_zarr_path(raw_fname))
    assert os.path.isdir(raw_fname), f"Did not find original zarr folder at {raw_fname}"
    if verbose >= 1:
        print(f"Zipping zarr file {raw_fname} to {out_fname_zip}")

    tmp_fname_zip = out_fname_zip.with_name(out_fname_zip.name + '.partial')
    try:
        raw_data_store = zarr.DirectoryStore(str(raw_fname))
        with zarr.ZipStore(str(tmp_fname_zip), mode='w') as target_data_store:
            # Copy the data to the zip store
            zarr.copy_store(raw_data_store, target_data_store)
        # Check that everything was copied before the original can be deleted
        with zarr.ZipStore(str(tmp_fname_zip), mode='r') as written_store:
            missing_keys = set(raw_data_store.keys()) - set(written_store.keys())
        if missing_keys:
            raise IOError(f"Zipping {raw_fname} failed: {len(missing_keys)} keys are missing from the zip, "
                          f"e.g. {sorted(missing_keys)[:5]}")
        with zipfile.ZipFile(str(tmp_fname_zip), mode='r') as written_zip:
            first_bad_file = written_zip.testzip()
        if first_bad_file is not None:
            raise IOError(f"Zipping {raw_fname} failed: {first_bad_file} is corrupted in the zip (CRC check)")
        os.replace(tmp_fname_zip, out_fname_zip)
    finally:
        if tmp_fname_zip.exists():
            tmp_fname_zip.unlink()

    if delete_original:
        if verbose >= 1:
            print(f"Deleting original: {raw_fname}")
        shutil.rmtree(raw_fname)

    return out_fname_zip


def unzip_zarr(zip_fname, out_fname=None, verbose=1) -> str:
    """
    Inverse of zip_raw_data_zarr: copies a zarr ZipStore into a zarr folder (DirectoryStore). Does not delete the zip

    The folder is first written to a temporary location and then renamed, so a crash never leaves a partial folder.
    """
    if out_fname is None:
        out_fname = get_unzipped_zarr_path(zip_fname)
    assert os.path.isfile(zip_fname), f"Did not find zipped zarr at {zip_fname}"
    assert not os.path.exists(out_fname), f"Refusing to overwrite existing {out_fname}"
    if verbose >= 1:
        print(f"Unzipping zarr file {zip_fname} to {out_fname}")

    tmp_fname = str(out_fname) + '.partial'
    if os.path.exists(tmp_fname):
        shutil.rmtree(tmp_fname)
    try:
        with zarr.ZipStore(str(zip_fname), mode='r') as source_store:
            zarr.copy_store(source_store, zarr.DirectoryStore(tmp_fname))
        os.replace(tmp_fname, out_fname)
    finally:
        if os.path.exists(tmp_fname):
            shutil.rmtree(tmp_fname)

    return str(out_fname)


@dataclass(frozen=True)
class SummedZarrVideos:
    """The two preprocessed paths, which each worker opens locally when it needs the sum."""
    red: str
    green: str


ZarrVideoSource = Union[str, Path, SummedZarrVideos]


class _SummedZarrArray:
    def __init__(self, source):
        self.red = zarr_reader_folder_or_zipstore(source.red)
        self.green = zarr_reader_folder_or_zipstore(source.green)
        if self.red.shape != self.green.shape:
            raise ValueError(f"Preprocessed red and green channel shapes differ: {self.red.shape} and {self.green.shape}")
        self.shape = self.red.shape
        dtype = np.result_type(self.red.dtype, self.green.dtype)
        # Widen small integers so that bright voxels do not wrap around (uint16 + uint16 can exceed 65535)
        self.dtype = np.promote_types(dtype, np.uint32 if dtype.kind == 'u' else np.int32) \
            if dtype.kind in 'ui' and dtype.itemsize <= 2 else dtype

    def __getitem__(self, index):
        return np.add(self.red[index], self.green[index], dtype=self.dtype)


class ReadAheadVolumes:
    """
    A (time, z, x, y) zarr array for a napari layer: remembers the last volumes, and reads the next one in the background

    Reading a volume from a network drive takes 0.05 - 0.3 s, also if only one plane is needed, and stops the GUI. Only
    for data that do not change, i.e. are not edited in the GUI
    """
    def __init__(self, data: zarr.Array, num_volumes: int = 10):
        self.data, self.num_volumes = data, num_volumes
        self._volumes = OrderedDict()  # Time point: array, or Future if read in the background; last used at the end
        self._last_t = 0
        self._lock = Lock()  # napari may ask from several threads
        self._reader = ThreadPoolExecutor(max_workers=1)

    def __getitem__(self, index):
        if not (isinstance(index, tuple) and isinstance(index[0], (int, np.integer))):
            return self.data[index]
        t = int(index[0])
        with self._lock:
            volume = self._volumes.pop(t, None)
            if isinstance(volume, Future):
                # If reading in the background failed, e.g. because of the network drive, try again
                volume = None if volume.exception() else volume.result()
            if volume is None:
                volume = self.data[t]
            self._volumes[t] = volume

            next_t = t - 1 if t < self._last_t else t + 1
            if 0 <= next_t < self.shape[0] and next_t not in self._volumes:
                self._volumes[next_t] = self._reader.submit(self.data.__getitem__, next_t)
            self._last_t = t
            while len(self._volumes) > self.num_volumes:
                self._volumes.popitem(last=False)
        return volume[index[1:]]

    def __array__(self, dtype=None):
        return np.asarray(self.data, dtype)

    def __getattr__(self, name):
        # Everything else like the original array, e.g. shape and dtype, or astype to convert a layer
        if name.startswith('_') or name == 'data':
            raise AttributeError(name)
        return getattr(self.data, name)

    def __deepcopy__(self, memo):  # To duplicate a layer
        return ReadAheadVolumes(self.data, self.num_volumes)


def read_ahead_if_zarr(data):
    return ReadAheadVolumes(data) if isinstance(data, zarr.Array) else data


def zarr_reader_folder_or_zipstore(fname: ZarrVideoSource, depth: int = 0):
    """Open a read-only video, adding channels on demand for a summed source."""
    if isinstance(fname, SummedZarrVideos):
        return _SummedZarrArray(fname)
    fname = str(fname)
    try:
        if Path(fname).is_dir():
            dat = zarr.open(fname, mode='r')
        elif fname.endswith('.zip'):
            store = zarr.ZipStore(fname, mode='r')
            dat = zarr.open(store, mode='r')
        else:
            raise NotImplementedError(f"Not a zarr directory or zip store: {fname}")
    except OSError as e:
        if depth > 0:
            raise e
        # On Windows, if the path contains a special character, zarr.open() will fail. Retry with raw string
        dat = zarr_reader_folder_or_zipstore(rf"{fname}", depth=depth + 1)
    except zarr.errors.PathNotFoundError as e:
        logging.error(f"Corrupted zarr file found at {fname}; most likely the file or folder needs to be deleted")
        raise e

    return dat
