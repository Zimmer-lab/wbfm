"""The pipeline's camera-alignment fit on the RAW data (as in preprocessing: PreprocessingSettings.
calculate_warp_mat_from_btf_files), reproduced read-only from a config copy, plus per-time-point fits on raw max
projections (every 100th volume) to see whether the raw fit itself is stable.
    python -I camera_raw_fit_test.py PROJECT_COPY ..."""
import sys, pickle, glob
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
sys.path.insert(0, str(Path(__file__).parent))
from camera_ecc_test import summary
from wbfm.utils.general.preprocessing.utils_preprocessing import PreprocessingSettings
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.utils.external.utils_rigid_alignment import calculate_alignment_matrix_two_stacks

for p in sys.argv[1:]:
    P = Path(p)
    s = PreprocessingSettings.load_from_yaml(str(P / 'dat/preprocessing_config.yaml'))
    s.cfg_project = ModularProjectConfig(str(P / 'project_config.yaml'))
    red, green = s.open_raw_data_as_4d_dask(True), s.open_raw_data_as_4d_dask(False)
    ny, nx = red.shape[2:]
    print(P.name[-32:], 'raw', red.shape, green.shape)
    s.calculate_warp_mat_from_btf_files()
    print('   refit (pipeline, raw)       :', summary(s.camera_alignment_matrix, ny, nx))
    src = s.cfg_project.config['project_path']                 # the original project (read only)
    f = glob.glob(str(Path(src).parent / 'dat/*camera_alignment*.pickle'))
    if f:
        print('   saved in the original       :', summary(pickle.load(open(f[0], 'rb')), ny, nx))
    for t in range(10, red.shape[0], 200):
        r, g = np.asarray(red[t]).max(0).astype(np.float32), np.asarray(green[t]).max(0).astype(np.float32)
        try:
            M = calculate_alignment_matrix_two_stacks([r], [g], use_only_first_pair=False, gauss_filt_sigma=None)
            print(f'   raw volume {t:5d}            :', summary(M, ny, nx))
        except Exception as e:
            print(f'   raw volume {t:5d}: ECC failed {type(e).__name__}: {str(e)[:80]}')
