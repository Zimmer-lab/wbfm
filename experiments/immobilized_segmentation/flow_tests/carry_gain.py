"""Are the neurons gained by the carry clean? carry5 vs blend2 (versions/*/red_traces.h5). Neurons of carry5 present
>= 75%; partner in blend2 = nearest within 2 px (xy) / 1 plane. Groups: kept (partner present >= 75%), gained
(partner < 75% or none). Per group: big steps (%), and for gained neurons the steps inside volumes that only the carry
covers vs those blend2 also covers; near crosstalk (8-12 px, <= 1 plane) of each group with all other neurons.
    python -I carry_gain.py PROJECT ..."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
sys.path.insert(0, str(Path(__file__).parent))
from compare_methods import highpass
from scipy.spatial.distance import cdist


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


rows = []
for p in sys.argv[1:]:
    P = Path(p)
    Fa, pa = load(P / 'versions/blend2/red_traces.h5'); Fb, pb = load(P / 'versions/carry5/red_traces.h5')
    pres_a, pres_b = Fa.notna().mean(), Fb.notna().mean()
    nb = pres_b.index[pres_b >= .75]
    d = cdist(pb.loc[nb, ['x', 'y']].values, pa[['x', 'y']].values)
    d[np.abs(pb.loc[nb, 'z'].values[:, None] - pa.z.values[None]) > 1] = np.inf
    j = d.argmin(1); ok = d[np.arange(len(nb)), j] < 2
    partner = {n: (pa.index[jj] if o else None) for n, jj, o in zip(nb, j, ok)}
    gained = [n for n in nb if partner[n] is None or pres_a[partner[n]] < .75]
    kept = [n for n in nb if n not in gained]
    S = steps(Fb)
    r = dict(rec=P.name[11:40], n_kept=len(kept), n_gained=len(gained),
             steps_kept=round(100 * float((S[kept] > .05).sum().sum() / S[kept].notna().sum().sum()), 3),
             steps_gained=round(100 * float((S[gained] > .05).sum().sum() / S[gained].notna().sum().sum()), 3))
    # gained neurons: volumes covered only by the carry vs also by blend2
    only, both = [], []
    for n in gained:
        cov = Fa[partner[n]].notna().values if partner[n] is not None else np.zeros(len(Fb), bool)
        s = S[n].values
        only.append(s[~cov & np.isfinite(s)]); both.append(s[cov & np.isfinite(s)])
    only, both = np.concatenate(only), np.concatenate(both)
    r.update(steps_gained_carried_vols=round(100 * float((only > .05).mean()), 3) if len(only) else np.nan,
             steps_gained_native_vols=round(100 * float((both > .05).mean()), 3) if len(both) else np.nan,
             frac_carried_vols=round(len(only) / max(len(only) + len(both), 1), 3))
    H = highpass(Fb[list(nb)]); C = H.corr(min_periods=100)
    pos = pb.loc[nb]
    dxy = pd.DataFrame(cdist(pos[['x', 'y']].values, pos[['x', 'y']].values), nb, nb)
    dz = pd.DataFrame(np.abs(pos.z.values[:, None] - pos.z.values[None]), nb, nb)
    for nm, g in (('kept', kept), ('gained', gained)):
        v = [C.loc[a, b] for a in g for b in nb if a != b and 8 <= dxy.loc[a, b] < 12 and dz.loc[a, b] <= 1]
        v = np.array(v); v = v[np.isfinite(v)]
        r[f'xnear_{nm}'] = round(float(np.median(v)), 3) if len(v) else np.nan
        v = [C.loc[a, b] for a in g for b in nb if a != b and 15 <= dxy.loc[a, b] < 30 and dz.loc[a, b] <= 1]
        v = np.array(v); v = v[np.isfinite(v)]
        r[f'xfar_{nm}'] = round(float(np.median(v)), 3) if len(v) else np.nan
    rows.append(r); print(r, flush=True)
pd.DataFrame(rows).to_csv('carry_gain.csv', index=False)
