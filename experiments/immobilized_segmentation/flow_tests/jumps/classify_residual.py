"""Residual events (after fractional placement): real brightness change vs motion artifact. Per frac event (as
residual.py): the step of the same neuron's 9-plane column total (z_test: footprint at the continuous xy shift,
offset-subtracted, planes z0-4..z0+4: insensitive to z motion) and the z-centroid change; the mask's continuous shift
change. Classes: motion (|dshift| > 1 px or local speed > 1 px/volume), z (|dz centroid| > 0.1 plane, not motion),
column (the column total steps the same way by > half: a brightness change of the column, i.e. real or a neighbour
in the same column), other. Also the share of events in the 10% most-stepping neurons.
    python -I classify_residual.py PROJECT RUN"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
J = Path(__file__).parent; P = Path(sys.argv[1]); k = int(sys.argv[2])
fz = np.load(J / 'frac' / f'{P.name}_run{k:02d}.npz'); t0 = int(fz['t0']); labs = list(fz['labels'])
Z = np.load(J / 'frac' / f'{P.name}_run{k:02d}_z.npz'); assert list(Z['labels']) == labs
vs = np.load(J / 'video_stats' / f'{P.name}.npz')
ms = np.load(P / f'1-segmentation/reference_segmentation/segment_{k:02d}/mask_shifts.npz')
col = [list(ms['labels']).index(l) for l in labs]; sh = ms['shifts'][:, col].astype(float); n_t = len(sh)
def win(X):
    X = pd.DataFrame(X); return X.rolling(5, min_periods=4).median().values, X[::-1].rolling(5, min_periods=4).median()[::-1].shift(-1).values
pre, post = win(fz['frac']); D = np.log(post / pre); a = np.nan_to_num(np.abs(D))
E = (a > .05) & (a == pd.DataFrame(a).rolling(11, center=True, min_periods=1).max().values)
bg = vs['bg'][t0:t0 + n_t]
p = np.clip(Z['prof'] - bg[:, None, None] * Z['n_feet'][None, :, None], 0, None)
tot = p.sum(2); zc = (p * np.arange(-4, 5)).sum(2) / tot
# frac trace offset-subtracted too, for a like-for-like comparison of relative steps
n_vox = np.array([np.nan])
p1, q1 = win(tot); Dt = np.log(q1 / p1)
pz, qz = win(zc); dzc = qz - pz
py, qy = win(sh[..., 0]); px, qx = win(sh[..., 1]); dsh = np.hypot(qy - py, qx - px)
step = np.r_[np.zeros((1, len(col))), np.hypot(*np.moveaxis(np.diff(sh, axis=0), 2, 0))]
ls = pd.DataFrame(step).rolling(4, min_periods=1).max().shift(-2).values
ti, ni = np.nonzero(E)
motion = (dsh[ti, ni] > 1) | (ls[ti, ni] > 1)
zz = ~motion & (np.abs(dzc[ti, ni]) > .1)
column = ~motion & ~zz & (np.sign(Dt[ti, ni]) == np.sign(D[ti, ni])) & (np.abs(Dt[ti, ni]) > .5 * np.abs(D[ti, ni]))
other = ~motion & ~zz & ~column
cnt = pd.Series(ni).value_counts(); top = set(cnt.index[:max(1, len(labs) // 10)])
intop = np.array([n in top for n in ni])
print(f'{P.name[11:40]} run {k}: frac events {len(ti)}; motion {motion.mean():.2f}, z {zz.mean():.2f}, column (brightness) {column.mean():.2f}, other {other.mean():.2f}; '
      f'in top-10% neurons {intop.mean():.2f} (column events in top-10%: {intop[column].mean() if column.any() else np.nan:.2f})')
