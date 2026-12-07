"""
Ground-truth-free checks directly on a step-4 red_traces.h5 (raw red intensity per neuron), so that saved before/after
versions can be compared without loading the project.

    python -I trace_checks.py LABEL=path/to/red_traces.h5 [LABEL=...]

Per file:
    n_neurons, n_valid50, n_valid90  number of neurons valid in >= 50% / 90% of volumes
    rel_noise                         median over neurons of median |dF| / median F
    step_events                       volumes where > 5% of the valid neurons change by > 15% of their median between
                                      the 5 volumes before and the 5 after (mixed-sign simultaneous steps are the
                                      signature of masks shifting relative to the neurons, e.g. z motion)
    top_steps                         the 5 strongest such volumes (volume: fraction of neurons)
"""
import sys
import numpy as np
import pandas as pd


def load_raw(fname):
    d = pd.read_hdf(fname)
    F = d.xs('intensity_image', axis=1, level=1).astype(float)
    # Masks left out of a volume (reference segmentation: twitch / poorly matched; mask_shifts.npz ok == False) are
    # written with area 0 and intensity 0; they are missing, not dark (downstream traces are NaN there as well)
    A = d.xs('area', axis=1, level=1)
    return F.where(A > 0)


def step_fraction(F, k=5, thresh=0.15):
    X = F / F.median()
    pre = X.rolling(k, min_periods=k).median()
    post = X[::-1].rolling(k, min_periods=k).median()[::-1].shift(-1)
    step = (post - pre).abs()
    valid = step.notna().sum(1)
    return (step > thresh).sum(1) / valid.where(valid > 0)


def checks(F):
    valid = F.notna().mean()
    rel_noise = float((F.diff().abs().median() / F.median()).median())
    frac = step_fraction(F)
    events = frac[frac > 0.05]
    top = []
    for t, v in frac.sort_values(ascending=False).items():
        if all(abs(t - u) > 10 for u, _ in top):
            top.append((int(t), round(float(v), 2)))
        if len(top) == 5:
            break
    # count separate events (> 10 volumes apart)
    n_events, last = 0, -100
    for t in events.index:
        if t - last > 10:
            n_events += 1
        last = t
    return dict(n_neurons=F.shape[1], n_valid50=int((valid >= .5).sum()), n_valid90=int((valid >= .9).sum()),
                rel_noise=round(rel_noise, 4), step_events=n_events, top_steps=top)


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        label, fname = arg.split('=', 1)
        print(label, checks(load_raw(fname)), flush=True)
