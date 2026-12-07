"""Freely moving: the pipeline path with the per-plane rigid alignment on (default in new projects). Red first (saves
its per-plane matrices), then green with them, camera alignment first (this branch) vs last (before). Score: per-plane
tile correlation green vs red (DoG), median over the structured tiles, on a few held-out volumes.
    PYTHONPATH=<worktree> python camera_fm_rigid_test.py PROJECT_CONFIG"""
import sys, copy
import numpy as np
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.utils.general.preprocessing.utils_preprocessing import perform_preprocessing
from wbfm.utils.external import utils_rigid_alignment as U
assert 'dlc_for_wbfm_camera' in U.__file__, U.__file__


def score(red_vol, green_vol):
    rs = []
    for r, g in zip(red_vol, green_vol):
        a, b = U._dog(r), U._dog(g)
        for y0 in range(0, a.shape[0] - 127, 64):
            for x0 in range(0, a.shape[1] - 127, 64):
                ta, tb = a[y0:y0 + 128, x0:x0 + 128], b[y0:y0 + 128, x0:x0 + 128]
                if ta.std() > 0 and tb.std() > 0:
                    rs.append((ta.std(), np.corrcoef(ta.ravel(), tb.ravel())[0, 1]))
    rs = np.array(rs)
    return float(np.median(rs[rs[:, 0] >= np.percentile(rs[:, 0], 70), 1]))


cfg = ModularProjectConfig(sys.argv[1])
s = cfg.get_preprocessing_class()
s.camera_alignment_method = 'data'
s.calculate_warp_mat(cfg)
print('qc', {k: v for k, v in s.camera_alignment_qc.items() if k not in ('volumes',)}, flush=True)
mirrored = bool(cfg.config['dataset_params'].get('red_and_green_mirrored', False))
red_dat, green_dat = s.open_raw_data_as_4d_dask(True), s.open_raw_data_as_4d_dask(False)
T = red_dat.shape[0]
res = []
for t in np.arange(35, T, max(T // 6, 1))[:6]:
    sr = copy.copy(s); sr.do_rigid_alignment = True; sr.to_use_previous_warp_matrices = False
    sr.to_save_warp_matrices = True; sr.do_mirroring = False; sr.all_warp_matrices = {}
    red = perform_preprocessing(np.asarray(red_dat[t]), sr, which_frame=int(t), which_channel='red').astype(np.float32)
    plane = sr.all_warp_matrices[int(t)]
    sg = copy.copy(s); sg.do_rigid_alignment = True; sg.to_use_previous_warp_matrices = True
    sg.all_warp_matrices = {int(t): plane}; sg.do_mirroring = mirrored
    green_new = perform_preprocessing(np.asarray(green_dat[t]), sg, which_frame=int(t), which_channel='green').astype(np.float32)
    g = np.asarray(green_dat[t]).astype(np.float32)
    if mirrored:
        g = np.flip(g, -1)
    green_old = U.apply_alignment_matrix_to_stack(U.cumulative_alignment_of_stack(g, plane), s.camera_alignment_matrix)
    green_none = U.cumulative_alignment_of_stack(g, plane)
    rots = [abs(np.degrees(np.arctan2(m[0, 1] - m[1, 0], m[0, 0] + m[1, 1]))) for m in plane.values()]
    res.append((score(red, green_none), score(red, green_old), score(red, green_new)))
    print(f't={t}: max per-plane rotation {max(rots) if rots else 0:.2f} deg | green vs red: no camera {res[-1][0]:.3f}, '
          f'camera last (before) {res[-1][1]:.3f}, camera first (this branch) {res[-1][2]:.3f}', flush=True)
print('median: no camera %.3f, camera last %.3f, camera first %.3f' % tuple(np.median(res, 0)))
