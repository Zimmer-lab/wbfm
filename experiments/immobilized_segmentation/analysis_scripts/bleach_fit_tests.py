"""
Tests of the per-neuron exponential bleach correction (wbfm detrend_exponential_lmfit, applied in
filtering_traces.trace_from_dataframe_factory to the background-subtracted integrated intensity, then divided out).

Input per neuron: y = intensity_image - background_per_pixel * area (the pipeline's input to the fit), from the
project's red (and, for two-channel projects, green) traces; neurons valid in >= 75% of volumes.

Variants:
  A  pure exponential                      detrend_exponential_lmfit(use_const=False)   (current pipeline)
  B  exponential + constant, unbounded     detrend_exponential_lmfit(use_const=True)
  C  exponential + constant, bounded       0 <= c <= low baseline of y (5th percentile of the 21-volume rolling
                                           median), amplitude >= 0, 1 <= decay <= 20 * T
  D  shared curve per recording            C fitted to the median over neurons of y / median(y), applied to all

Per variant (over neurons):
  failed     fit raised, or no error bars (the pipeline then returns the trace uncorrected / flat)
  extreme    fitted curve at its minimum < 5% of its start, or decay at a bound (C), or negative constant (B)
  late/early corrected median of the last 10% / first 10% of volumes (1 = bleaching removed): median, and the
             fraction of neurons > 1.5 (over-corrected) or < 0.67 (bleaching left)
  max        largest late/early

    python -I bleach_fit_tests.py LABEL=PROJECT_CONFIG [...]      (REPO env var: code)
"""
import os
import sys
import logging
import warnings
import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get('REPO', '/home/charles/Current_work/repos/dlc_for_wbfm'))
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.external.bleach_correction import detrend_exponential_lmfit

logging.disable(logging.WARNING)
warnings.filterwarnings('ignore')


def input_traces(p, red=True):
    df = p.red_traces if red else p.green_traces
    F = df.xs('intensity_image', axis=1, level=1).astype(float)
    A = df.xs('area', axis=1, level=1).astype(float)
    bg = p.background_per_pixel or 0
    y = F - bg * A
    y = y.loc[:, y.notna().mean() >= 0.75]
    return y.reset_index(drop=True)


def fit_bounded(y: pd.Series, T: int):
    """exp + const with bounds; returns the fitted curve on y's index (NaN rows kept), or None"""
    from lmfit.models import ExponentialModel, ConstantModel
    yv = y.dropna()
    x = yv.index.values.astype(float)
    base = float(np.nanpercentile(yv.rolling(21, center=True, min_periods=5).median(), 5))
    exp_mod, const_mod = ExponentialModel(prefix='exp_'), ConstantModel(prefix='const_')
    try:
        pars = exp_mod.guess(yv.values, x=x)
        pars += const_mod.make_params(c=max(base * 0.5, 0.0))
        pars['const_c'].set(min=0.0, max=max(base, 1e-9))
        pars['exp_amplitude'].set(min=0.0)
        d0 = float(np.clip(pars['exp_decay'].value, 2.0, 19 * T)) if np.isfinite(pars['exp_decay'].value) else T
        pars['exp_decay'].set(value=d0, min=1.0, max=20.0 * T)
        out = (exp_mod + const_mod).fit(yv.values, pars, x=x)
    except (TypeError, ValueError):
        return None, None
    xa = np.arange(len(y), dtype=float)
    return pd.Series(out.eval(x=xa), index=y.index), out


def summarize(lab, variant, curves, ys, failed, extreme):
    n = len(ys.columns)
    ratios = []
    for c in ys.columns:
        if c in failed:
            continue
        z = ys[c] / curves[c]
        k = max(len(z) // 10, 5)
        ratios.append(np.nanmedian(z.values[-k:]) / np.nanmedian(z.values[:k]))
    r = np.array(ratios)
    print(f"{lab:26s} {variant:28s} n={n:3d} failed={len(failed):3d} extreme={len(extreme):3d} | late/early median "
          f"{np.nanmedian(r):5.2f}  >1.5: {np.mean(r > 1.5):5.1%}  <0.67: {np.mean(r < 0.67):5.1%}  "
          f"max {np.nanmax(r):7.2f}", flush=True)


def run(lab, ys):
    T = len(ys)
    # A / B: the pipeline function
    for variant, use_const in [('A pure exp (current)', False), ('B exp+const unbounded', True)]:
        curves, failed, extreme = {}, [], []
        for c in ys.columns:
            _, (y_fit, out, flag) = detrend_exponential_lmfit(ys[c], use_const=use_const)
            if not flag:
                failed.append(c)
                continue
            fit = pd.Series(np.nan, index=ys.index)
            fit[ys[c].dropna().index] = np.asarray(y_fit)
            fit = fit.interpolate(limit_direction='both')
            curves[c] = fit
            v = out.params
            if fit.min() < 0.05 * fit.iloc[0] or (use_const and v['const_c'].value < 0):
                extreme.append(c)
        summarize(lab, variant, curves, ys, failed, extreme)
    # C: bounded exp + const per neuron
    curves, failed, extreme = {}, [], []
    for c in ys.columns:
        fit, out = fit_bounded(ys[c], T)
        if fit is None or out is None or not out.success:
            failed.append(c)
            continue
        curves[c] = fit
        d = out.params['exp_decay']
        if fit.min() < 0.05 * fit.iloc[0] or np.isclose(d.value, d.min) or np.isclose(d.value, d.max):
            extreme.append(c)
    summarize(lab, variant='C exp+const bounded', curves=curves, ys=ys, failed=failed, extreme=extreme)
    # D: one curve per recording
    pop = (ys / ys.median()).median(axis=1)
    fit, out = fit_bounded(pop, T)
    curves = {c: fit * ys[c].median() for c in ys.columns}
    summarize(lab, 'D shared curve (C on median)', curves, ys, [], [])


for arg in sys.argv[1:]:
    lab, cfg = arg.split('=', 1)
    p = ProjectData.load_final_project_data(cfg, verbose=0)
    run(lab + (' red' if not p.is_single_channel else ''), input_traces(p, red=True))
    if not p.is_single_channel:
        run(lab + ' green', input_traces(p, red=False))
