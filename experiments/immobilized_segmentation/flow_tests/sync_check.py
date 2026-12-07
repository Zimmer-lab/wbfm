"""Synchronous step volumes of a variant (> 10% of neurons step): were they gated (NaN) in the baseline, are they at
run switches, how fast is the worm there (speed from the variant's centroids), and are the steps up or down together?
    python -I sync_check.py BASELINE VARIANT"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
exec(open(Path(__file__).parent / 'new_neuron_steps.py').read().split('Fb, pb = load')[0].split('from scipy.spatial')[0])
from scipy.spatial.distance import cdist
fb, sb = files(sys.argv[1]); fv, sv = files(sys.argv[2])
Fb, pb = load(fb); F, pos = load(fv)
keep = list(F.columns[F.notna().mean() >= .5])
St = steps(F[keep]); S = St > .05
sync = np.flatnonzero(S.sum(1).values > .1 * len(keep))
d = pd.read_hdf(fv); A = d.xs('area', axis=1, level=1)[keep]
X = d.xs('x', axis=1, level=1)[keep].where(A > 0); Y = d.xs('y', axis=1, level=1)[keep].where(A > 0)
speed = np.hypot(X.diff(), Y.diff()).median(1).values
kb = list(Fb.columns[Fb.notna().mean() >= .5])
gated_b = Fb[kb].isna().mean(1).values
s = np.load(sv); cuts = np.array([int(r[0]) for r in s['ranges'][1:]])
near_cut = np.array([np.min(np.abs(cuts - t)) <= 2 if len(cuts) else False for t in sync])
sign = np.sign(np.log(F[keep].rolling(3, min_periods=3).median()[::-1].rolling(1).median()[::-1].shift(-1) / F[keep].rolling(3, min_periods=3).median()))
print('synchronous volumes:', len(sync), '| near a run switch:', int(near_cut.sum()))
print('baseline: fraction of neurons NaN there %.2f (elsewhere %.2f)' % (gated_b[sync].mean(), np.delete(gated_b, sync).mean()))
print('speed there: median %.2f px/vol (elsewhere %.2f; 95th pct overall %.2f)' % (np.nanmedian(speed[sync]), np.nanmedian(np.delete(speed, sync)), np.nanpercentile(speed, 95)))
frac_up = [(sign.iloc[t][S.iloc[t]] > 0).mean() for t in sync]
print('fraction of stepping neurons going up, per synchronous volume (median): %.2f; volumes with > 80%% one way: %d' % (np.median(frac_up), int(np.sum((np.array(frac_up) > .8) | (np.array(frac_up) < .2)))))
print('volumes:', sync.tolist()[:60])
# matched neurons, volumes where both have values: step rate in the synchronous volumes and elsewhere
d2 = cdist(pos.loc[keep, ['x', 'y']].values, pb.loc[kb, ['x', 'y']].values)
d2[np.abs(pos.loc[keep, 'z'].values[:, None] - pb.loc[kb, 'z'].values[None]) > 1] = np.inf
j = d2.argmin(1); ok = d2[np.arange(len(keep)), j] < 2
a = [kb[jj] for jj, o in zip(j, ok) if o]; b = [k for k, o in zip(keep, ok) if o]
Sb = steps(Fb[a]).values; Sv = steps(F[b]).values
both = np.isfinite(Sb) & np.isfinite(Sv)
m = np.zeros(len(F), bool); m[sync] = True
for nm, sel in (('synchronous volumes', m), ('other volumes', ~m)):
    w = both & sel[:, None]
    print('%s, matched neurons, both measured (%d neuron-volumes): steps baseline %.2f%%, variant %.2f%%' % (
        nm, w.sum(), 100 * (Sb[w] > .05).mean(), 100 * (Sv[w] > .05).mean()))
w = ~np.isfinite(Sb) & np.isfinite(Sv) & m[:, None]
print('synchronous volumes, matched neurons measured only in the variant (%d): steps %.2f%%' % (w.sum(), 100 * (Sv[w] > .05).mean()))
