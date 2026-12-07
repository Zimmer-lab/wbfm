"""Camera alignment on a freely moving recording through the real pipeline path (branch fix-camera-alignment):
cfg.get_preprocessing_class() -> calculate_warp_mat(cfg) for 'data' (tiles) and 'data_ecc' (old), scored on held-out
raw volumes (tile correlation of DoG max projections, the 30% most structured tiles), then perform_preprocessing of
green volumes vs red. Reads raw data only; writes nothing into the project.
    PYTHONPATH=<worktree> python camera_fm_test.py PROJECT_CONFIG"""
import sys, time, copy
import numpy as np, cv2
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.utils.general.preprocessing.utils_preprocessing import perform_preprocessing
from wbfm.utils.external import utils_rigid_alignment as U
assert 'dlc_for_wbfm_camera' in U.__file__, U.__file__


def score(r_imgs, g_imgs):
    rs = []
    for r, g in zip(r_imgs, g_imgs):
        a, b = U._dog(r), U._dog(g)
        for y0 in range(0, a.shape[0] - 127, 64):
            for x0 in range(0, a.shape[1] - 127, 64):
                ta, tb = a[y0:y0 + 128, x0:x0 + 128], b[y0:y0 + 128, x0:x0 + 128]
                if ta.std() > 0 and tb.std() > 0:
                    rs.append((ta.std(), np.corrcoef(ta.ravel(), tb.ravel())[0, 1]))
    rs = np.array(rs)
    keep = rs[:, 0] >= np.percentile(rs[:, 0], 70)
    return float(np.median(rs[keep, 1]))


def warp(img, M):
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)


cfg = ModularProjectConfig(sys.argv[1])
mirrored = bool(cfg.config['dataset_params'].get('red_and_green_mirrored', False))
results = {}
for method in ('data', 'data_ecc'):
    s = cfg.get_preprocessing_class()
    s.camera_alignment_method = method
    t0 = time.time()
    s.calculate_warp_mat(cfg)
    s._camera_alignment_matrix = np.array(s.camera_alignment_matrix, np.float32)   # copy: s is cached and reused
    results[method] = (s._camera_alignment_matrix.copy(), time.time() - t0)
    print(method, f'{time.time() - t0:.0f} s', np.round(s.camera_alignment_matrix, 4).tolist(),
          {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.camera_alignment_qc.items() if k != 'volumes'},
          flush=True)

s = cfg.get_preprocessing_class()
s._camera_alignment_matrix = results['data'][0]
red_dat = s.open_raw_data_as_4d_dask(red_not_green=True)
green_dat = s.open_raw_data_as_4d_dask(red_not_green=False)
T = red_dat.shape[0]
print('raw shape', red_dat.shape, 'mirrored', mirrored)
test_ts = np.arange(35, T, max(T // 12, 1))[:12]
R = [np.asarray(red_dat[t]).max(0).astype(np.float32) for t in test_ts]
G = [np.asarray(green_dat[t]).max(0).astype(np.float32) for t in test_ts]
if mirrored:
    G = [np.flip(g, -1) for g in G]
out = dict(identity=score(R, G))
for m, (M, _) in results.items():
    out[m] = score(R, [warp(g, M) for g in G])
print('held-out volume tile correlation (median, structured tiles):', {k: round(v, 3) for k, v in out.items()})

# Through perform_preprocessing (green), as the pipeline does it, on 3 held-out volumes
sg = copy.copy(s)
sg.do_mirroring = mirrored
sg.do_rigid_alignment = False
sr = copy.copy(s)
sr.do_mirroring = False
sr.do_rigid_alignment = False
pr, pg = [], []
for t in test_ts[:3]:
    pr.append(perform_preprocessing(np.asarray(red_dat[t]), sr, which_frame=int(t), which_channel='red').max(0).astype(np.float32))
    pg.append(perform_preprocessing(np.asarray(green_dat[t]), sg, which_frame=int(t), which_channel='green').max(0).astype(np.float32))
print('perform_preprocessing green vs red, tile correlation:', round(score(pr, pg), 3),
      '(same 3 volumes, unaligned:', round(score(R[:3], G[:3]), 3), ')')

fit_ts = np.arange(10, T, 50)[:20]
Rf = [np.asarray(red_dat[t]).max(0).astype(np.float32) for t in fit_ts]
Gf = [np.asarray(green_dat[t]).max(0).astype(np.float32) for t in fit_ts]
t0 = time.time(); U.estimate_camera_alignment_tiles(Rf, Gf); print(f'tile fit alone (20 images in memory): {time.time() - t0:.1f} s')
