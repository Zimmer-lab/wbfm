"""Are the two preprocessed channels of a project identical? Compares a few volumes bitwise.
Usage: channels_identical.py RED_ZARR GREEN_ZARR"""
import sys, numpy as np
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm')
from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
a, b = zarr_reader_folder_or_zipstore(sys.argv[1]), zarr_reader_folder_or_zipstore(sys.argv[2])
ts = np.linspace(0, a.shape[0] - 1, 4).astype(int)
same = [bool(np.array_equal(np.asarray(a[t]), np.asarray(b[t]))) for t in ts]
print(sys.argv[1].split('/')[-1][:40], 'shape', a.shape, b.shape, 'identical at volumes', dict(zip(ts.tolist(), same)))
