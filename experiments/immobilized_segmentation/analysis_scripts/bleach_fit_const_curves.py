"""
For the exp + const fit (detrend_exponential_lmfit(use_const=True)): are degenerate parameters (negative constant, huge
amplitude / decay, no error bars) a problem for the fitted CURVE, which is what is divided out? Per recording:
negative constant; parameter stderr > 10x value (unidentifiable); fitted curve within the data range below 20% / 5% of
its start or <= 0; and the same curve checks for the pure exponential. See bleach_fit_tests.py for the input traces.

    python -I bleach_fit_const_curves.py LABEL=PROJECT_CONFIG [...]
"""
import os, sys, logging, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bleach_fit_tests import input_traces, ProjectData, detrend_exponential_lmfit
logging.disable(logging.WARNING); warnings.filterwarnings('ignore')

def check(lab, ys):
    for use_const in [False, True]:
        neg = unident = low20 = low5 = nonpos = failed = 0
        for c in ys.columns:
            _, (y_fit, out, flag) = detrend_exponential_lmfit(ys[c], use_const=use_const)
            if not flag:
                failed += 1; continue
            f = np.asarray(y_fit, float); start = f[0]
            low20 += f.min() < 0.2 * start; low5 += f.min() < 0.05 * start; nonpos += f.min() <= 0
            pv = out.params
            if use_const and pv['const_c'].value < 0: neg += 1
            if any(p.stderr is not None and abs(p.stderr) > 10 * abs(p.value) for p in pv.values()): unident += 1
        name = 'exp+const' if use_const else 'pure exp '
        print(f"{lab:22s} {name} n={ys.shape[1]:3d} failed={failed:2d} | const<0 {neg:3d} | unidentifiable params {unident:3d} "
              f"| curve min <20% of start {low20:3d}, <5% {low5:3d}, <=0 {nonpos:3d}", flush=True)

for arg in sys.argv[1:]:
    lab, cfg = arg.split('=', 1)
    p = ProjectData.load_final_project_data(cfg, verbose=0)
    check(lab + ('' if p.is_single_channel else ' red'), input_traces(p, True))
    if not p.is_single_channel:
        check(lab + ' green', input_traces(p, False))
