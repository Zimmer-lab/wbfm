import sys, time, numpy as np, yaml
from pathlib import Path
sys.argv = sys.argv[:1]
import importlib.util
spec = importlib.util.spec_from_file_location('c', '/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests/camera_new_vs_ecc.py')
c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
U = c.U
for p in sorted(Path('leifer_final1').glob('2026-*')):
    if False:
        continue
    cf = yaml.safe_load(open(p / 'dat/preprocessing_config.yaml'))
    R, G = (c.zarr_reader_folder_or_zipstore(cf[k]) for k in ('preprocessed_red_fname', 'preprocessed_green_fname'))
    T = R.shape[0]; fit_ts = np.arange(10, T, 50)[:20]; test_ts = np.arange(35, T, 100)[:10]
    rm = [np.asarray(R[t]).max(0).astype(np.float32) for t in fit_ts]; gm = [np.asarray(G[t]).max(0).astype(np.float32) for t in fit_ts]
    for it in (5,):
        t0 = time.time(); M, qc = U.estimate_camera_alignment_tiles(rm, gm, max_iterations=it)
        print(p.name[-45:], it, f'{time.time()-t0:.0f}s r={c.score(R, G, M, test_ts):.3f} t=({qc["translation_x"]:+.2f},{qc["translation_y"]:+.2f}) inl={qc["inlier_fraction"]:.2f} conv={qc["converged"]} n={qc["n_iterations"]} p90all={qc["residual_p90_px"]:.2f} med={qc["residual_median_px"]:.2f} problems={U.check_camera_alignment(qc)}', flush=True)
