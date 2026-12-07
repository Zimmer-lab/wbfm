"""Common-mode (global brightness) steps: per volume the median over neurons of the 5-volume-median log step of the
frac sums (frac_test npz), the same for the raw volume's brightest 1% voxels and its 10th percentile (video_stats);
share of frac events at volumes where the common mode moves > 0.02, and their clustering (events per volume).
    python -I common_mode.py PROJECT RUN"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
J = Path(__file__).parent; P = Path(sys.argv[1]); k = int(sys.argv[2])
fz = np.load(J / 'frac' / f'{P.name}_run{k:02d}.npz'); t0 = int(fz['t0'])
vs = np.load(J / 'video_stats' / f'{P.name}.npz')
def D(X):
    X = pd.DataFrame(X); pre = X.rolling(5, min_periods=4).median(); post = X[::-1].rolling(5, min_periods=4).median()[::-1].shift(-1)
    return np.log(post / pre).values
for v in ('round', 'frac'):
    d = D(fz[v]); a = np.nan_to_num(np.abs(d)); lm = a == pd.DataFrame(a).rolling(11, center=True, min_periods=1).max().values
    E = (a > .05) & lm
    cm = np.nanmedian(d, 1); n = len(cm)
    top = D(vs['top'][t0:t0 + n, None])[:, 0]; bg = D(vs['bg'][t0:t0 + n, None])[:, 0]
    per_vol = E.sum(1)
    print(f'{P.name[11:40]} run {k} {v}: events {E.sum()}, |common| p50 {np.nanpercentile(np.abs(cm), 50):.4f} p99 {np.nanpercentile(np.abs(cm), 99):.4f}, '
          f'events at |common|>.02: {E[np.abs(np.nan_to_num(cm)) > .02].sum()}, volumes with >=5 events {np.sum(per_vol >= 5)} holding {per_vol[per_vol >= 5].sum()} events; '
          f'corr(common, raw top1%) {np.corrcoef(np.nan_to_num(cm), np.nan_to_num(top))[0, 1]:.2f}, |top step| p99 {np.nanpercentile(np.abs(top), 99):.4f}')
    # remove common mode, recount
    d2 = d - cm[:, None]; a2 = np.nan_to_num(np.abs(d2)); lm2 = a2 == pd.DataFrame(a2).rolling(11, center=True, min_periods=1).max().values
    print(f'    events after removing the per-volume common mode: {((a2 > .05) & lm2).sum()}')
