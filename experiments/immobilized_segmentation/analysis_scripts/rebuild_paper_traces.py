"""
Rebuild the cached paper traces of finished projects (step 4's last part only: delete the .cache paper traces, then
calc_all_paper_traces + copy to 4-traces/), using wbfm.pipeline.traces.calc_paper_traces_using_config.

Needed for projects whose step 4 was rerun before that function cleared the cache (it reused the previous run's paper
traces; for projects converted to single-channel these were dR/R of two identical channels, i.e. all 0).

    python -I rebuild_paper_traces.py PROJECT_CONFIG [...]      (REPO env var: code to use)
"""
import os
import sys
import logging
import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get('REPO', '/home/charles/Current_work/repos/dlc_for_wbfm'))
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.pipeline.traces import calc_paper_traces_using_config

logging.disable(logging.WARNING)

for cfg in sys.argv[1:]:
    name = os.path.basename(os.path.dirname(cfg))
    try:
        p = ProjectData.load_final_project_data(cfg, verbose=0)
        calc_paper_traces_using_config(p)
        df = pd.read_hdf(os.path.join(os.path.dirname(cfg), '4-traces', 'paper_traces.h5'))
        print(f"{name}: rebuilt, {p.default_channel_mode}, shape {df.shape}, std {np.nanstd(df.values):.3f}", flush=True)
    except Exception as e:
        print(f"{name}: FAILED {type(e).__name__}: {e}", flush=True)
