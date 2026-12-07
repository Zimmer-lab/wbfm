"""StarDist masks of the mean of the first 20 volumes (windows 0-3) -> masks0_<name>.npy.  python masks0.py NAME"""
import sys, numpy as np
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow')
name = sys.argv[1]
wm = np.load(f'wm3d_{name}.npy', mmap_mode='r')
ref = np.asarray(wm[0:4]).astype(np.float32).mean(0)
from wbfm.utils.segmentation.util.utils_pipeline import initialize_stardist_model, perform_post_processing_3d
from wbfm.utils.segmentation.util.utils_model import segment_with_stardist_3d
model = initialize_stardist_model('students_and_lukas_3d_zarr', verbose=0)
m = segment_with_stardist_3d(ref, model).astype(np.uint16)
m = perform_post_processing_3d(m, ref, to_remove_dim_slices=True, max_number_of_objects=220)
np.save(f'masks0_{name}.npy', m.astype(np.uint16)); print(name, len(np.unique(m)) - 1, 'masks')
