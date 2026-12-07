"""Per volume of a recording's raw (preprocessed) red video: model-free speed (1 - NCC of DoG MIPs of consecutive
volumes, as placement_check.py), whole-volume mean, background (10th percentile), mean per plane, mean of the
brightest 1% voxels. -> jumps/video_stats/<name>.npz
    python -I video_stats.py PROJECT"""
import sys, os, yaml
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2_snap_final1')
from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore

def video_of(P):
    f = yaml.safe_load(open(P / 'dat/preprocessing_config.yaml'))['preprocessed_red_fname']
    if not os.path.exists(f):
        c = yaml.safe_load(open(P / 'project_config.yaml'))['subfolder_configs']['preprocessing'].strip()
        f = str(Path(c).parent / Path(f).name)
    return f

P = Path(sys.argv[1]); OUT = Path(__file__).parent / 'video_stats'; OUT.mkdir(exist_ok=True)
v = zarr_reader_folder_or_zipstore(video_of(P)); T = v.shape[0]
dog = lambda x: ndimage.gaussian_filter(x, 1) - ndimage.gaussian_filter(x, 3)
speed = np.full(T, np.nan, np.float32); mean = np.zeros(T); bg = np.zeros(T); top = np.zeros(T)
plane = np.zeros((T, v.shape[1])); prev = None
for t in range(T):
    x = np.asarray(v[t]).astype(np.float32)
    m = dog(x.max(0)[::2, ::2])
    if prev is not None:
        a = m - m.mean(); b = prev - prev.mean()
        speed[t] = 1 - (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
    prev = m
    s = x[:, ::4, ::4].ravel()
    mean[t] = x.mean(); bg[t] = np.percentile(s, 10); q = np.percentile(s, 99); top[t] = s[s >= q].mean()
    plane[t] = x.mean((1, 2))
np.savez(OUT / f'{P.name}.npz', speed=speed, mean=mean, bg=bg, top=top, plane=plane)
print(P.name, 'done', T, flush=True)
