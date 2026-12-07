"""
Convert existing two-channel projects whose Ch1 is a bitwise copy of Ch0 into single-channel projects, using the same
convention as 0a/0b for single-channel recordings (docs/single_channel_design.md):
    project_config: dataset_params.single_channel = True, green_fname = red_fname (raw)
    preprocessing_config: preprocessed_green_fname = preprocessed_red_fname (one file under both names)
Only converts after checking that the two preprocessed channels are identical at 6 volumes; otherwise skips.
Step 4 must be rerun afterwards (traces are then extracted once, default trace mode df_over_f_50).

Usage: python convert_to_single_channel.py [--keep-red-ch0] PROJECT_CONFIG [...]      (REPO env var: code to use)

--keep-red-ch0: for recordings whose two channels differ but where only Ch0 should be used (cmos_dual: two cameras with
the same signal). Converts without the identity check, but only if the red channel is the Ch0 file and segmentation
runs on red; then also writes 4-traces/green_traces.h5 as a copy of red_traces.h5 (what single-channel step 4 writes,
as its masks and red traces are unchanged), so only the paper traces need to be rebuilt afterwards.
"""
import os
import shutil
import sys
import numpy as np
sys.path.insert(0, os.environ.get('REPO', '/home/charles/Current_work/repos/dlc_for_wbfm_runs'))
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore

keep_red_ch0 = '--keep-red-ch0' in sys.argv
for cfg_fname in [a for a in sys.argv[1:] if not a.startswith('--')]:
    cfg = ModularProjectConfig(cfg_fname)
    name = cfg.config.get('project_dir', cfg_fname).rstrip('/').split('/')[-1]
    if cfg.is_single_channel:
        print(f"{name}: already single-channel")
        continue
    pp = cfg.get_preprocessing_class()
    red = pp.get_path_to_preprocessed_data(red_not_green=True)
    if keep_red_ch0:
        on_green = (cfg.config.get('dataset_params') or {}).get('segment_and_track_on_green_channel', False)
        if not str(cfg.config.get('red_fname', '')).rstrip('/').endswith('_Ch0') or '_Ch0' not in str(red) or on_green:
            print(f"{name}: red is not Ch0 (or segmentation uses green) -> left unchanged")
            continue
        ts = []
    else:
        green = pp.get_path_to_preprocessed_data(red_not_green=False)
        a, b = zarr_reader_folder_or_zipstore(red), zarr_reader_folder_or_zipstore(green)
        ts = np.linspace(0, a.shape[0] - 1, 6).astype(int)
        if a.shape != b.shape or not all(np.array_equal(np.asarray(a[t]), np.asarray(b[t])) for t in ts):
            print(f"{name}: channels differ -> left two-channel")
            continue
    ppc = cfg.get_preprocessing_config()
    ppc.config['preprocessed_green_fname'] = ppc.config['preprocessed_red_fname']
    ppc.update_self_on_disk()
    dataset_params = dict(cfg.config.get('dataset_params', None) or {})
    dataset_params['single_channel'] = True
    cfg.config['dataset_params'] = dataset_params
    if cfg.config.get('red_fname'):
        cfg.config['green_fname'] = cfg.config['red_fname']
    cfg.update_self_on_disk()
    assert ModularProjectConfig(cfg_fname).is_single_channel
    if keep_red_ch0:
        traces_dir = os.path.join(os.path.dirname(cfg_fname), '4-traces')
        old_green = os.path.join(traces_dir, 'green_traces.h5')
        if os.path.exists(old_green):
            shutil.copy(old_green, os.path.join(traces_dir, 'green_traces_Ch1_before_single_channel.h5'))
        shutil.copy(os.path.join(traces_dir, 'red_traces.h5'), old_green)
        print(f"{name}: converted to single-channel on Ch0 (green_traces.h5 = red_traces.h5; old Ch1 traces kept as "
              f"green_traces_Ch1_before_single_channel.h5)")
    else:
        print(f"{name}: converted to single-channel (channels identical at volumes {ts.tolist()})")
