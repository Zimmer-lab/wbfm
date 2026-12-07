"""
Paper-trace neurons whose slow ramps come from the bleach correction rather than the data: compares the
background-subtracted raw red trace (bleach_correct=False) with the bleach-corrected one (same filtering), late vs early
(last and first 10% of volumes).

    python -I bleach_overcorrection.py LABEL=PROJECT_CONFIG [...]      (REPO env var: code)
Per project: neurons in the paper traces; median raw late/early (overall bleaching); number of neurons that ramp up in
the paper traces (late - early quarter > 0.5) while their raw intensity falls below 30% of its start (overcorrected).
"""
import os, sys, logging
import numpy as np, pandas as pd
sys.path.insert(0, os.environ.get('REPO', '/home/charles/Current_work/repos/dlc_for_wbfm'))
from wbfm.utils.projects.finished_project_data import ProjectData
logging.disable(logging.WARNING)
for arg in sys.argv[1:]:
    lab, cfg = arg.split('=', 1)
    p = ProjectData.load_final_project_data(cfg, verbose=0)
    if not p.is_single_channel:
        print(f"RESULT {lab:18s} two-channel (ratio cancels bleaching); skipped", flush=True); continue
    opt = dict(filter_mode='rolling_mean', min_nonnan=0.75, remove_outliers=True, rename_neurons_using_manual_ids=False,
               interpolate_nan=False, channel_mode='red')
    raw = p.calc_default_traces(bleach_correct=False, **opt)
    bc = p.calc_default_traces(bleach_correct=True, **opt)
    paper = pd.read_hdf(os.path.join(os.path.dirname(cfg), '4-traces', 'paper_traces.h5'))
    n = len(raw)
    r_raw = raw.iloc[-n // 10:].median() / raw.iloc[:n // 10].median()
    r_bc = bc.iloc[-n // 10:].median() / bc.iloc[:n // 10].median()
    ramp = (paper.iloc[-n // 4:].median() - paper.iloc[:n // 4].median()).reindex(r_raw.index)
    over = (ramp > 0.5) & (r_raw < 0.3)
    print(f"RESULT {lab:18s} paper neurons {paper.shape[1]:3d} | raw late/early median {r_raw.median():.2f} "
          f"(10th pct {r_raw.quantile(0.1):.2f}) | corrected median {r_bc.median():.2f} | "
          f"ramping up but raw < 30%: {int(over.sum())}", flush=True)
