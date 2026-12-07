"""Where are the big steps of a variant? Neurons present >= 50%, split by matched to the baseline (same position) or
new; per group the step rate, and per neuron the step rate vs its x position (head -> tail) and its median
brightness. Also: steps at the volumes where the neuron's run changes (blend) vs elsewhere.
    python -I new_neuron_steps.py BASELINE VARIANT"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
sys.path.insert(0, str(Path(__file__).parent))
def files(p):
    p = Path(p)
    if (p / 'red_traces.h5').exists():
        return p / 'red_traces.h5', p / 'segments.npz'
    return p / '4-traces/red_traces.h5', p / '1-segmentation/reference_segmentation/segments.npz'


def load(f):
    d = pd.read_hdf(f)
    A = d.xs('area', axis=1, level=1)
    F = d.xs('intensity_image', axis=1, level=1).astype(float).where(A > 0)
    pos = pd.DataFrame({c: d.xs(c, axis=1, level=1).where(A > 0).median() for c in ('z', 'x', 'y')})
    return F, pos


def steps(F, k=3):
    pre = F.rolling(k, min_periods=k).median()
    post = F[::-1].rolling(k, min_periods=k).median()[::-1].shift(-1)
    return np.abs(np.log(post / pre))


from scipy.spatial.distance import cdist
Fb, pb = load(files(sys.argv[1])[0]); F, pos = load(files(sys.argv[2])[0])
kb = list(Fb.columns[Fb.notna().mean() >= .5]); keep = list(F.columns[F.notna().mean() >= .5])
d = cdist(pos.loc[keep, ['x', 'y']].values, pb.loc[kb, ['x', 'y']].values)
d[np.abs(pos.loc[keep, 'z'].values[:, None] - pb.loc[kb, 'z'].values[None]) > 1] = np.inf
matched = d.min(1) < 2
S = steps(F[keep]) > .05
rate = S.sum() / steps(F[keep]).notna().sum() * 100
df = pd.DataFrame(dict(rate=rate.values, matched=matched, x=pos.loc[keep, 'x'].values, y=pos.loc[keep, 'y'].values,
                       bright=F[keep].median().values), index=keep)
print('matched: n %d rate %.2f%% | new: n %d rate %.2f%%' % (matched.sum(), df.rate[df.matched].mean(), (~matched).sum(), df.rate[~df.matched].mean()))
df['xbin'] = pd.qcut(df.x, 5, labels=False)
print(df.groupby(['xbin', 'matched']).rate.agg(['count', 'mean']).round(2).unstack().to_string())
print('brightness quintile:'); df['bbin'] = pd.qcut(df.bright, 4, labels=False)
print(df.groupby(['bbin', 'matched']).rate.agg(['count', 'mean']).round(2).unstack().to_string())
# synchrony: steps shared by many neurons at the same volume (motion) vs isolated
per_t = S.sum(1)
print('volumes where > 10%% of neurons step: %d of %d; share of all steps there: %.2f' % ((per_t > .1 * len(keep)).sum(), len(per_t), per_t[per_t > .1 * len(keep)].sum() / max(per_t.sum(), 1)))

# per group: fraction of a neuron's steps that fall in volumes where > 10% of the other neurons also step
sync = per_t > .1 * len(keep)
for nm, g in (('matched', df.index[df.matched]), ('new', df.index[~df.matched])):
    s = S[g]
    print('%s: share of steps in synchronous volumes %.2f' % (nm, s[sync].sum().sum() / max(s.sum().sum(), 1)))
