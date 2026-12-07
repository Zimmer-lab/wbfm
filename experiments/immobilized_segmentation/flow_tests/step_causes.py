"""Which mask events coincide with the large trace steps? Per neuron-volume (neurons present >= 50%):
events z change, xy centroid jump > 0.5 px, area change; large step = |log| of 3-volume medians after / before > 5%.
    python -I step_causes.py LABEL=PROJECT ..."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

def run(p):
    d = pd.read_hdf(Path(p) / '4-traces' / 'red_traces.h5')
    A = d.xs('area', axis=1, level=1).astype(float)
    ok = A > 0
    F = d.xs('intensity_image', axis=1, level=1).astype(float).where(ok)
    keep = F.columns[F.notna().mean() > .5]
    F = F[keep]; A = A[keep].where(ok[keep])
    X = d.xs('x', axis=1, level=1)[keep].where(ok[keep]); Y = d.xs('y', axis=1, level=1)[keep].where(ok[keep])
    Z = d.xs('z', axis=1, level=1)[keep].where(ok[keep])
    k = 3
    def stp(G):
        pre = G.rolling(k, min_periods=k).median(); post = G[::-1].rolling(k, min_periods=k).median()[::-1].shift(-1)
        return np.abs(np.log(post / pre))
    s = stp(F); sm = stp(F / A)
    big = s > 0.05
    near = lambda e: e | e.shift(1, fill_value=False) | e.shift(-1, fill_value=False)
    ev = {'z': Z.diff().abs() > 0.5, 'xy': np.hypot(X.diff(), Y.diff()) > 0.5, 'area': A.diff().abs() > 0}
    n_big = int(big.sum().sum())
    out = dict(n_big=n_big, big_per_neuron_100vol=round(100 * n_big / F.notna().sum().sum(), 3))
    any_ev = None
    for name, e in ev.items():
        e = near(e.fillna(False))
        any_ev = e if any_ev is None else (any_ev | e)
        out[f'{name}_event_frac'] = round(float(e.sum().sum() / F.notna().sum().sum()), 3)
        out[f'big_at_{name}'] = round(float((big & e).sum().sum() / max(n_big, 1)), 3)
    out['big_at_any'] = round(float((big & any_ev).sum().sum() / max(n_big, 1)), 3)
    out['big_mean_int'] = int((sm > 0.05).sum().sum())
    return out

for a in sys.argv[1:]:
    lab, p = a.split('=', 1)
    print(lab, run(p), flush=True)
