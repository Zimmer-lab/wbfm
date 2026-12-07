"""Finish 0b for cmos_dual worm8 after the power cut interrupted zipping: Ch0 zip is complete (zarr already deleted),
Ch1 zip is partial but the Ch1 zarr is complete. Re-zip Ch1 and set both config entries, as zip_zarr_using_config
would have."""
import sys
from pathlib import Path
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_e2e2')
from wbfm.utils.external.utils_zarr import zip_raw_data_zarr
from wbfm.utils.projects.project_config_classes import ModularProjectConfig

proj = Path('/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/raw_e2e/cmos_dual/'
            '2026-11-27_09-31_oh20916_dual_E20_L11_4_9_worm8-2026-11-27')
dat = proj / 'dat'
red_zip = dat / '2026-11-27_09-31_oh20916_dual_E20_L11_4_9_worm8_Ch0_preprocessed.zarr.zip'
green_zarr = dat / '2026-11-27_09-31_oh20916_dual_E20_L11_4_9_worm8_Ch1_preprocessed.zarr'
assert red_zip.exists() and green_zarr.is_dir()
green_zip = zip_raw_data_zarr(str(green_zarr), delete_original=True, verbose=1)

cfg = ModularProjectConfig(str(proj / 'project_config.yaml')).get_preprocessing_config()
cfg.config['preprocessed_red_fname'] = str(cfg.unresolve_absolute_path(str(red_zip)))
cfg.config['preprocessed_green_fname'] = str(cfg.unresolve_absolute_path(str(green_zip)))
cfg.update_self_on_disk()
print('done:', cfg.config['preprocessed_red_fname'], cfg.config['preprocessed_green_fname'])
