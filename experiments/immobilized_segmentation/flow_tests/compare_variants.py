"""Variants of one recording vs a baseline (traces files; neurons matched by median position < 2 px, <= 1 plane):
    python -I compare_variants.py OUT_CSV LABEL:PROJECT_OR_VERSION_DIR ...   (first = baseline)
A PROJECT has 4-traces/red_traces.h5 and 1-segmentation/reference_segmentation/segments.npz; a version dir has
red_traces.h5 and segments.npz. Per variant: identities, neurons present >= 50 / 75 / 90%, big steps (neurons >= 50%),
near (8-12 px) / far (15-30 px) crosstalk (<= 1 plane), switch steps at the stitched-range starts vs controls
(+37 volumes; p90 of |log| 3-volume medians), and on the neurons matched to the baseline (both >= 50%): big steps of
both."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
sys.path.insert(0, str(Path(__file__).parent))
from compare_methods import highpass
from scipy.spatial.distance import cdist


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


def pct(S):
    return round(100 * float((S > .05).sum().sum() / max(S.notna().sum().sum(), 1)), 3)


def xtalk(F, pos, keep, lo, hi):
    H = highpass(F[keep]); C = H.corr(min_periods=100).values
    p = pos.loc[keep]
    dxy = cdist(p[['x', 'y']].values, p[['x', 'y']].values); dz = np.abs(p.z.values[:, None] - p.z.values[None])
    iu = np.triu_indices(len(p), 1); sel = (dxy[iu] >= lo) & (dxy[iu] < hi) & (dz[iu] <= 1)
    c = C[iu[0][sel], iu[1][sel]]; c = c[np.isfinite(c)]
    return round(float(np.median(c)), 3) if len(c) else np.nan


out = sys.argv[1]
rows, base = [], None
for arg in sys.argv[2:]:
    label, p = arg.split(':', 1)
    ft, fs = files(p)
    F, pos = load(ft)
    pres = F.notna().mean()
    keep = list(pres.index[pres >= .5])
    S = steps(F[keep])
    s = np.load(fs) if fs.exists() else None            # a baseline without reference segments: no run metrics
    cuts = [int(r[0]) for r in s['ranges'][1:]] if s is not None else []
    T = len(F)
    sw = np.concatenate([S.iloc[c - 1].dropna().values for c in cuts]) if cuts else np.array([np.nan])
    ct = np.concatenate([S.iloc[c + 36].dropna().values for c in cuts if c + 40 < T]) if cuts else np.array([np.nan])
    r = dict(label=label, rec=Path(p).name[11:40] if 'versions' not in str(p) else Path(p).parent.parent.name[11:40],
             runs=len(s['bounds']) if s is not None else np.nan, n_ids=F.shape[1], n50=int((pres >= .5).sum()), n75=int((pres >= .75).sum()),
             n90=int((pres >= .9).sum()), big_steps=pct(S), xnear=xtalk(F, pos, keep, 8, 12),
             xfar=xtalk(F, pos, keep, 15, 30), switch_p90=round(float(np.nanquantile(sw, .9)), 4),
             ctrl_p90=round(float(np.nanquantile(ct, .9)), 4))
    if base is None:
        base = (F, pos, keep)
    else:
        Fb, pb, kb = base
        d = cdist(pos.loc[keep, ['x', 'y']].values, pb.loc[kb, ['x', 'y']].values)
        d[np.abs(pos.loc[keep, 'z'].values[:, None] - pb.loc[kb, 'z'].values[None]) > 1] = np.inf
        j = d.argmin(1); ok = d[np.arange(len(keep)), j] < 2
        a = [kb[jj] for jj, o in zip(j, ok) if o]; b = [k for k, o in zip(keep, ok) if o]
        r.update(n_matched=len(b), steps_matched_base=pct(steps(Fb[a])), steps_matched=pct(steps(F[b])))
        # crosstalk of the same pairs (matched neurons, positions of the baseline)
        Ca = highpass(Fb[a]).corr(min_periods=100).values; Cb = highpass(F[b]).corr(min_periods=100).values
        p = pb.loc[a]
        dxy = cdist(p[['x', 'y']].values, p[['x', 'y']].values); dz = np.abs(p.z.values[:, None] - p.z.values[None])
        iu = np.triu_indices(len(p), 1)
        for lo, hi, nm in ((8, 12, 'near'), (15, 30, 'far')):
            sel = (dxy[iu] >= lo) & (dxy[iu] < hi) & (dz[iu] <= 1)
            x, y = Ca[iu[0][sel], iu[1][sel]], Cb[iu[0][sel], iu[1][sel]]; o = np.isfinite(x) & np.isfinite(y)
            r[f'x{nm}_matched_base'] = round(float(np.median(x[o])), 3) if o.any() else np.nan
            r[f'x{nm}_matched'] = round(float(np.median(y[o])), 3) if o.any() else np.nan
    rows.append(r); print(r, flush=True)
d = pd.DataFrame(rows)
import os
d.to_csv(out, mode='a', header=not os.path.exists(out), index=False)
