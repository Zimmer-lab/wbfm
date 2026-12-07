"""
Compare two step-4 outputs of the same recording (e.g. tiles single reference vs flow overlapping segments), without
ground truth. Session immob_segmentation, 2026-12-04.

    python -I compare_methods.py OUT_CSV NAME LABEL_A=PROJECT_A LABEL_B=PROJECT_B [...]

Per project (on 4-traces/red_traces.h5, raw intensity, masks left out = NaN):
    n_neurons, n_valid50 / n_valid90      neurons present in >= 50% / 90% of volumes
    presence_med / presence_p05            per volume, fraction of the n_valid50 neurons present (median, 5th pct)
    n_dropout_vols                         volumes where < 50% of the n_valid50 neurons are present
    rel_noise, step_events                 as in analysis_scripts/trace_checks.py (simultaneous steps of many neurons =
                                           masks sliding relative to the neurons)
    big_steps                              large steps per neuron and 100 volumes: |log| of the 3-volume medians after /
                                           before > 5% (activity counts too, equally for both methods of a recording;
                                           the difference is mask artifacts: 1-px moves, area changes, segment switches)
    xtalk_near, xtalk_far                  median correlation of high-passed traces (minus a 31-volume rolling median)
                                           for pairs with median positions 8-12 px xy and <= 1 plane apart (closer: too few pairs), and 15-30
                                           px apart; near - far is the excess similarity of neighbours (crosstalk)
    n_near_pairs
Between the first project and each other one (neurons matched 1:1 by median position, < 4 px xy, <= 1 plane):
    match_n, match_corr_med, match_frac_corr80   matched neurons, median / fraction > 0.8 trace correlation
Segment links (if 1-segmentation/reference_segmentation/segments.npz exists): links per boundary, n_global.
"""
import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def load(proj):
    d = pd.read_hdf(Path(proj) / '4-traces' / 'red_traces.h5')
    F = d.xs('intensity_image', axis=1, level=1).astype(float)
    A = d.xs('area', axis=1, level=1)
    F = F.where(A > 0)
    pos = pd.DataFrame({c: d.xs(c, axis=1, level=1).where(A > 0).median() for c in ('z', 'x', 'y')})
    return F, pos


def highpass(F):
    return F - F.rolling(31, center=True, min_periods=5).median()


def step_events(F, k=5, thresh=0.15):
    X = F / F.median()
    pre = X.rolling(k, min_periods=k).median()
    post = X[::-1].rolling(k, min_periods=k).median()[::-1].shift(-1)
    step = (post - pre).abs()
    valid = step.notna().sum(1)
    frac = (step > thresh).sum(1) / valid.where(valid > 0)
    n, last = 0, -100
    for t in frac[frac > 0.05].index:
        if t - last > 10:
            n += 1
        last = t
    return n


def big_steps(F, k=3, thresh=0.05):
    pre = F.rolling(k, min_periods=k).median()
    post = F[::-1].rolling(k, min_periods=k).median()[::-1].shift(-1)
    s = np.abs(np.log(post / pre))
    return 100 * float((s > thresh).sum().sum() / max(s.notna().sum().sum(), 1))


def pair_corr(H, pos, keep, lo, hi, max_dz):
    p = pos.loc[keep]
    dxy = cdist(p[['x', 'y']].values, p[['x', 'y']].values)
    dz = np.abs(p.z.values[:, None] - p.z.values[None, :])
    iu = np.triu_indices(len(p), 1)
    sel = (dxy[iu] >= lo) & (dxy[iu] < hi) & (dz[iu] <= max_dz)
    i, j = iu[0][sel], iu[1][sel]
    C = H[keep].corr(min_periods=100).values
    c = C[i, j]
    c = c[np.isfinite(c)]
    return (float(np.median(c)) if len(c) else np.nan), len(c)


def metrics(proj):
    F, pos = load(proj)
    valid = F.notna().mean()
    keep = valid.index[valid >= 0.5]
    pres = F[keep].notna().mean(1)
    H = highpass(F)
    near, n_near = pair_corr(H, pos, keep, 8, 12, 1)   # < 8 px: too few pairs (1-12) to compare
    far, _ = pair_corr(H, pos, keep, 15, 30, 1)
    out = dict(n_neurons=F.shape[1], n_valid50=len(keep), n_valid90=int((valid >= .9).sum()),
               presence_med=round(float(pres.median()), 3), presence_p05=round(float(pres.quantile(.05)), 3),
               n_dropout_vols=int((pres < 0.5).sum()),
               rel_noise=round(float((F.diff().abs().median() / F.median()).median()), 4),
               step_events=step_events(F), big_steps=round(big_steps(F[keep]), 3), xtalk_near=round(near, 3), xtalk_far=round(far, 3), n_near_pairs=n_near)
    seg = Path(proj) / '1-segmentation' / 'reference_segmentation' / 'segments.npz'
    if seg.exists():
        s = np.load(seg)
        links = [len(s[k]) for k in sorted(f for f in s.files if f.startswith('links_'))]
        out.update(n_global=int(s['n_global']), links=' '.join(map(str, links)))
    return out, F, pos, keep


def match(Fa, pa, ka, Fb, pb, kb):
    A, B = pa.loc[ka], pb.loc[kb]
    D = cdist(A[['x', 'y']].values, B[['x', 'y']].values)
    D[np.abs(A.z.values[:, None] - B.z.values[None, :]) > 1] = 1e6
    D[D >= 4] = 1e6
    r, c = linear_sum_assignment(D)
    ok = D[r, c] < 4
    Ha, Hb = highpass(Fa), highpass(Fb)
    cors = []
    for i, j in zip(r[ok], c[ok]):
        x, y = Ha[ka[i]], Hb[kb[j]]
        m = x.notna() & y.notna()
        if m.sum() > 100:
            cors.append(np.corrcoef(x[m], y[m])[0, 1])
    cors = np.array(cors)
    return dict(match_n=len(cors), match_corr_med=round(float(np.median(cors)), 3) if len(cors) else np.nan,
                match_frac_corr80=round(float((cors > 0.8).mean()), 3) if len(cors) else np.nan)


if __name__ == '__main__':
    out, name = sys.argv[1], sys.argv[2]
    rows, ref = [], None
    for arg in sys.argv[3:]:
        label, proj = arg.split('=', 1)
        m, F, pos, keep = metrics(proj)
        row = dict(recording=name, method=label, **m)
        if ref is None:
            ref = (F, pos, keep)
        else:
            row.update(match(*ref, F, pos, keep))
        rows.append(row)
        print(row, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, mode='a', header=not os.path.exists(out), index=False)
