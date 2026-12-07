"""What is left after fractional placement? Events (5-volume medians, |log| > 0.05, local max +-5) in a run's frac,
round and dil sums (frac_test npz), and per neuron-volume: the change of the continuous mask shift between the
windows (px), the mask's max per-volume shift change in t-1..t+2 (local speed), the model-free speed rank, the
residual z (centroid of the offset-subtracted z profile over the mask footprint, z_test npz) change, the flip of the
rounded shift. Event vs base rates; the share of round events also present in frac (same neuron, +-2 volumes).
    python -I residual.py PROJECT RUN"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
J = Path(__file__).parent
P = Path(sys.argv[1]); k = int(sys.argv[2])
fz = np.load(J / 'frac' / f'{P.name}_run{k:02d}.npz'); t0 = int(fz['t0']); labs = list(fz['labels'])
sd = P / f'1-segmentation/reference_segmentation/segment_{k:02d}'
ms = np.load(sd / 'mask_shifts.npz'); col = [list(ms['labels']).index(l) for l in labs]
sh = ms['shifts'][:, col].astype(float); n_t = sh.shape[0]
def dwin(X):
    X = pd.DataFrame(X)
    pre = X.rolling(5, min_periods=4).median(); post = X[::-1].rolling(5, min_periods=4).median()[::-1].shift(-1)
    return pre.values, post.values
def events(F):
    pre, post = dwin(F); D = np.log(post / pre); a = np.nan_to_num(np.abs(D))
    lm = a == pd.DataFrame(a).rolling(11, center=True, min_periods=1).max().values
    return (a > .05) & lm, D
ev = {v: events(fz[v]) for v in ('round', 'frac', 'dil', 'fixed')}
py, qy = dwin(sh[..., 0]); px, qx = dwin(sh[..., 1]); dshift = np.hypot(qy - py, qx - px)
step = np.r_[np.zeros((1, len(col))), np.hypot(*np.moveaxis(np.diff(sh, axis=0), 2, 0))]
lspeed = pd.DataFrame(step).rolling(4, min_periods=1).max().shift(-2).values
r = np.round(sh); fl = np.r_[np.abs(np.diff(r, axis=0)).max(2) > 0, np.zeros((1, len(col)), bool)]
flip = pd.DataFrame(fl.astype(float)).rolling(4, min_periods=1).max().shift(-2).fillna(0).values > 0  # t-1..t+2
vs = np.load(J / 'video_stats' / f'{P.name}.npz')
sp = pd.Series(vs['speed']).rank(pct=True).values[t0:t0 + n_t]; sp = np.maximum(sp, np.r_[sp[1:], 0])
zf = J / 'frac' / f'{P.name}_run{k:02d}_z.npz'
feats = dict(dshift=dshift, lspeed=lspeed, speed_rank=np.repeat(sp[:, None], len(col), 1), flip=flip.astype(float))
if zf.exists():
    Z = np.load(zf); prof = Z['prof']; bg = vs['bg'][t0:t0 + n_t]
    p = prof - bg[:, None, None] * Z['n_feet'][None, :, None]
    p = np.clip(p, 0, None)
    zc = (p * np.arange(-4, 5)).sum(2) / p.sum(2)
    zc[~np.isfinite(prof).all(2)] = np.nan
    pz, qz = dwin(zc); feats['dz'] = np.abs(qz - pz)
    # fraction of the profile in the mask's own central 3 planes (a proxy for z defocus)
    cen = p[..., 3:6].sum(2) / p.sum(2); pc, qc = dwin(cen); feats['dcen'] = np.abs(np.log(qc / pc))
rows = []
for v in ('round', 'frac', 'dil', 'fixed'):
    E, D = ev[v]; ok = np.isfinite(D)
    r = dict(rec=P.name[11:40], run=k, variant=v, ev_per_1000=round(1000 * E.sum() / ok.sum(), 2),
             up=round(float((D[E] > 0).mean()), 2))
    for f, X in feats.items():
        r[f'{f}_ev'] = round(float(np.nanmedian(X[E])), 3) if f != 'flip' else round(float(np.nanmean(X[E])), 3)
        r[f'{f}_base'] = round(float(np.nanmedian(X[ok])), 3) if f != 'flip' else round(float(np.nanmean(X[ok])), 3)
    if v != 'round':
        Er = ev['round'][0]; Ev = pd.DataFrame(E.astype(float)).rolling(5, center=True, min_periods=1).max().values > 0
        r['share_of_round_events_also_here'] = round(float(Ev[Er].mean()), 3)
    rows.append(r)
# residual frac events: how many have big dshift / lspeed / dz
E, D = ev['frac']; ok = np.isfinite(D)
th = dict(dshift=1.0, lspeed=1.0, speed_rank=.9)
if 'dz' in feats: th['dz'] = .1
ex = {f: (round(float(np.mean(feats[f][E] > v)), 3), round(float(np.mean(feats[f][ok] > v)), 3)) for f, v in th.items()}
print(pd.DataFrame(rows).to_string())
print('frac events: share above threshold (events, base):', ex)
any_ = np.zeros_like(E)
for f, v in th.items():
    if f != 'speed_rank':
        any_ |= np.nan_to_num(feats[f]) > v
print('frac events with dshift>1 or lspeed>1 or dz>.1: %.2f (base %.2f)' % (any_[E].mean(), any_[ok].mean()))
pd.DataFrame(rows).to_csv(J / 'residual.csv', mode='a', header=not (J / 'residual.csv').exists(), index=False)
