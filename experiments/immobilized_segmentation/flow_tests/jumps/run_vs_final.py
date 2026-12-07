"""big_steps of the step-4 traces in a run's volumes for the run's neurons (frac_test npz) vs the recomputed sums
(round = pipeline placement without per-volume overlap resolution / gating, frac), and of F/A of the step-4 traces.
    python -I run_vs_final.py PROJECT RUN"""
import sys, numpy as np, pandas as pd, warnings
from pathlib import Path
warnings.simplefilter('ignore')
J = Path(__file__).parent; P = Path(sys.argv[1]); k = int(sys.argv[2])
fz = np.load(J / 'frac' / f'{P.name}_run{k:02d}.npz'); t0 = int(fz['t0']); s = np.load(P / '1-segmentation/reference_segmentation/segments.npz')
lut = s[f'global_of_{k:02d}']; d = pd.read_hdf(P / '4-traces/red_traces.h5')
names = {int(c.split('_')[-1]): c for c in d.columns.get_level_values(0).unique()}
n = len(fz['round']); tt = np.arange(t0, t0 + n)
cols = [(j, names[int(lut[l])]) for j, l in enumerate(fz['labels']) if int(lut[l]) in names]
A = pd.DataFrame({c: d[c]['area'].values[tt] for _, c in cols}); A = A.where(A > 0)
F = pd.DataFrame({c: d[c]['intensity_image'].values[tt] for _, c in cols}).where(A > 0)
def big(X):
    X = pd.DataFrame(X); X = X[X.columns[X.notna().mean() >= .5]]
    pre = X.rolling(3, min_periods=3).median(); post = X[::-1].rolling(3, min_periods=3).median()[::-1].shift(-1)
    S = np.abs(np.log(post / pre)); return round(100 * float((S > .05).sum().sum() / S.notna().sum().sum()), 3)
print(P.name[11:40], 'run', k, 'final F', big(F), 'final F/A', big(F / A), 'recomputed round', big(fz['round'][:, [j for j, _ in cols]]),
      'frac', big(fz['frac'][:, [j for j, _ in cols]]), '| area changes >2% per neuron-volume (final)', round(float((A.pct_change().abs() > .02).sum().sum() / A.notna().sum().sum()), 3),
      'gated neuron-volumes', round(float(A.isna().mean().mean()), 3))
