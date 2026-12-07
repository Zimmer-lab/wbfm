"""Mask placement (mask / surrounding-shell intensity, reference_segmentation_diagnostics.mask_placement_contrast) of
a project's current propagated masks at 40 volumes; appends per-quarter medians to a csv.
    python placement_check.py PROJECT_DIR TAG OUT_CSV"""
import os, sys
sys.path.insert(0, os.environ['REPO'])
from pathlib import Path
import numpy as np, pandas as pd
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import mask_placement_contrast

proj, tag, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
cfg = ModularProjectConfig(str(proj / 'project_config.yaml'))
video = str(proj / cfg.get_preprocessing_class().get_path_to_preprocessed_data(red_not_green=True))
seg = cfg.get_segmentation_config()
masks = seg.resolve_relative_path(seg.config['output_masks'], prepend_subfolder=False)
n = zarr_reader_folder_or_zipstore(masks).shape[0]
times = np.linspace(0, n - 1, 40).round().astype(int)
df = mask_placement_contrast(video, masks, times)
df['quarter'] = pd.cut(df.time, [-1, n / 4, n / 2, 3 * n / 4, n], labels=False)
g = df.groupby('quarter')[['median_ratio', 'q25_ratio', 'fraction_below_1_2', 'n_masks']].median().reset_index()
g.insert(0, 'version', tag)
g.insert(0, 'project', proj.name)
g.to_csv(out, mode='a', header=not os.path.exists(out), index=False)
print(proj.name, tag, g[['median_ratio', 'q25_ratio', 'n_masks']].round(2).values.tolist())
