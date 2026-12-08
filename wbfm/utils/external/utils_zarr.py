import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import zarr


def zip_raw_data_zarr(raw_fname, delete_original=True, verbose=1):
    out_fname_zip = Path(raw_fname).with_suffix('.zarr.zip')
    assert os.path.exists(raw_fname), f"Did not find original zarr at {raw_fname}"
    if verbose >= 1:
        print(f"Zipping zarr file {raw_fname} to {out_fname_zip}")

    with zarr.ZipStore(str(out_fname_zip), mode='w') as target_data_store:
        raw_data_store = zarr.DirectoryStore(str(raw_fname))
        # Copy the data to the zip store
        zarr.copy_store(raw_data_store, target_data_store)

    if delete_original:
        if verbose >= 1:
            print(f"Deleting original: {raw_fname}")
        shutil.rmtree(raw_fname)

    return out_fname_zip


@dataclass(frozen=True)
class SummedZarrVideos:
    """The two preprocessed paths, which each worker opens locally when it needs the sum."""
    red: str
    green: str


class _SummedZarrArray:
    def __init__(self, source):
        self.red = zarr_reader_folder_or_zipstore(source.red)
        self.green = zarr_reader_folder_or_zipstore(source.green)
        if self.red.shape != self.green.shape:
            raise ValueError(f"Red and green video shapes differ: {self.red.shape} and {self.green.shape}")
        self.shape = self.red.shape

    def __getitem__(self, index):
        # Match the lazy elementwise addition used by segment_video_using_config_3d.
        return np.add(self.red[index], self.green[index])


def zarr_reader_folder_or_zipstore(fname: Union[str, SummedZarrVideos], depth: int = 0):
    """Open a read-only video, adding channels on demand for a summed source."""
    if isinstance(fname, SummedZarrVideos):
        return _SummedZarrArray(fname)
    try:
        if Path(fname).is_dir():
            dat = zarr.open(fname, mode='r')
        elif fname.endswith('.zarr.zip'):
            store = zarr.ZipStore(fname, mode='r')
            dat = zarr.open(store)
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
