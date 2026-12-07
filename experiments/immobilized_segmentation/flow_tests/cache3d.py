"""3D window means (5 volumes) of a project's red video -> wm3d_<name>.npy (float16, (n_w, z, y, x)).
    python cache3d.py PROJECT_DIR SHORTNAME"""
import sys, os, numpy as np, yaml, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow')
from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
proj, name = Path(sys.argv[1]), sys.argv[2]
pc = yaml.safe_load(open(proj / 'dat/preprocessing_config.yaml'))
video = pc['preprocessed_red_fname']; video = video if video.startswith('/') else str(proj / video)
W = 5
def job(k):
    V = zarr_reader_folder_or_zipstore(video)
    a = k * W
    return k, np.asarray(V[a:a + W]).astype(np.float32).mean(0).astype(np.float16)
if __name__ == '__main__':
    V = zarr_reader_folder_or_zipstore(video); n = V.shape[0]; n_w = n // W
    print(video, V.shape, V.dtype, flush=True)
    out = np.lib.format.open_memmap(f'wm3d_{name}.npy', mode='w+', dtype=np.float16, shape=(n_w,) + V.shape[1:])
    t0 = time.time()
    with ProcessPoolExecutor(20) as ex:
        for k, m in ex.map(job, range(n_w)):
            out[k] = m
    out.flush(); print('done', time.time() - t0, flush=True)
