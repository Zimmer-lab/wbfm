"""Do the traces step where a mask's plane changes (rounded z shift)?
    python -I z_steps.py LABEL=PROJECT ...
Per run: fraction of neuron-volumes with a z change; median |log ratio| of the 3-volume medians after / before at
z changes vs at random volumes; fraction of all large steps (> 5%) that coincide with a z change (+-1 volume);
z changes per neuron and 100 volumes; fraction of z changes that are reversed within 20 volumes (toggling)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

def run(p):
    d = pd.read_hdf(Path(p) / '4-traces' / 'red_traces.h5')
    A = d.xs('area', axis=1, level=1)
    F = d.xs('intensity_image', axis=1, level=1).astype(float).where(A > 0)
    Z = d.xs('z', axis=1, level=1).where(A > 0)
    keep = F.columns[F.notna().mean() > .5]
    F, Z = F[keep], Z[keep]
    k = 3
    pre = F.rolling(k, min_periods=k).median()
    post = F[::-1].rolling(k, min_periods=k).median()[::-1].shift(-1)
    step = np.abs(np.log(post / pre))
    dz = Z.diff().abs()
    zc = (dz > 0.5) & step.notna()
    # same neuron's z one volume before = after? (a z change of the mask, not a gap)
    rng = np.random.default_rng(0)
    s_z = step[zc].stack().values
    s_all = step.stack().values
    big = step > 0.05
    near = zc | zc.shift(1, fill_value=False) | zc.shift(-1, fill_value=False)
    frac_big_at_z = float((big & near).sum().sum() / max(big.sum().sum(), 1))
    # toggling: a z change reversed within 20 volumes
    n_tog, n_ch = 0, 0
    for c in keep:
        z = Z[c].dropna()
        ch = np.flatnonzero(np.abs(np.diff(z.values)) > 0.5)
        n_ch += len(ch)
        for i in ch:
            fut = z.values[i + 1:i + 21]
            if np.any(np.abs(fut - z.values[i]) < 0.5):
                n_tog += 1
    n_vol = F.notna().sum().sum()
    return dict(z_change_frac=round(float(zc.sum().sum() / n_vol), 4),
                step_at_z_med=round(float(np.median(s_z)), 4) if len(s_z) else np.nan,
                step_all_med=round(float(np.nanmedian(s_all)), 4),
                frac_big_steps_at_z=round(frac_big_at_z, 3),
                z_changes_per_neuron_100vol=round(100 * n_ch / n_vol * 1, 3) if n_vol else np.nan,
                toggle_frac=round(n_tog / max(n_ch, 1), 3))

for a in sys.argv[1:]:
    lab, p = a.split('=', 1)
    print(lab, run(p), flush=True)
