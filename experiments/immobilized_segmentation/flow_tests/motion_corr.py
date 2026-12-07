"""Motion artifacts: per neuron, Spearman correlation between |diff log F| (red sum, volume to volume) and the worm's
speed (median over neurons of the centroid displacement per volume, from the flow tracks: the same motion for both
methods); tiles (the project each copy was made from) vs flow. Neurons present >= 75%; median over neurons, fraction
> 0.2, and the same on the volumes with the 5% fastest motion: their median |diff log F| relative to the rest.
    python -I motion_corr.py OUT_CSV PROJECT ..."""
import sys, yaml, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
def load(P):
    d = pd.read_hdf(Path(P) / '4-traces' / 'red_traces.h5'); A = d.xs('area', axis=1, level=1)
    F = d.xs('intensity_image', axis=1, level=1).astype(float).where(A > 0)
    return d, F[F.columns[F.notna().mean() >= .75]]
rows = []
for P in sys.argv[2:]:
    P = Path(P); src = Path(yaml.safe_load(open(P / 'dat/preprocessing_config.yaml'))['preprocessed_red_fname']).parent.parent
    df, Ff = load(P); dt, Ft = load(src)
    import os
    if os.environ.get('SPEED') == 'tiles':
        X = dt.xs('x', axis=1, level=1)[Ft.columns]; Y = dt.xs('y', axis=1, level=1)[Ft.columns]
    else:
        X = df.xs('x', axis=1, level=1)[Ff.columns]; Y = df.xs('y', axis=1, level=1)[Ff.columns]
    speed = np.hypot(X.diff(), Y.diff()).median(axis=1)
    fast = speed > speed.quantile(.95)
    row = dict(rec=P.name[11:42], speed_med=round(float(speed.median()), 3), speed_p95=round(float(speed.quantile(.95)), 2))
    for nm, F in (('tiles', Ft), ('flow', Ff)):
        D = np.abs(np.log(F).diff())
        r = D.corrwith(speed, method='spearman')
        rel = (D[fast].median() / D[~fast].median())
        row.update({f'{nm}_rho_med': round(float(r.median()), 3), f'{nm}_rho_gt02': round(float((r > .2).mean()), 3),
                    f'{nm}_fast_ratio': round(float(rel.median()), 2), f'{nm}_n': F.shape[1]})
    rows.append(row); print(row, flush=True)
pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
