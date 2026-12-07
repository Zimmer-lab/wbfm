"""Would blending the two overlapping runs remove the switch steps? (session immob_segmentation, 2026-12-05)
Offline, from the per-segment shared-mask videos (segment_XX/masks_shared.zarr, local labels, absolute volume index)
and the red data: per run k and global neuron g, the red sum (and mean) over its mask in every volume of the run.
    hard   : each volume from the run of its stitched range (what step 4 sees, up to its own extraction details)
    blend  : linear crossfade between neighbouring run middles (weight 1 at a run's middle, 0 at the next one's);
             where one run lacks the neuron, the other one alone
Metrics as in compare_methods.py: big_steps (neurons present >= 50%), and the step at the switch volumes vs controls
(c + 37): |log| of 3-volume medians after / before, p90 and fraction > 5%.
    python -I blend_test.py PROJECT [OUT_CSV]
"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd, zarr, yaml


def red_of(p):   # as in switch_cause.py
    f = yaml.safe_load(open(Path(p) / 'dat' / 'preprocessing_config.yaml'))['preprocessed_red_fname']
    if not os.path.exists(f):
        c = yaml.safe_load(open(Path(p) / 'project_config.yaml'))['subfolder_configs']['preprocessing'].strip()
        f = str(Path(c).parent / Path(f).name)
    return zarr.open(zarr.ZipStore(f, mode='r') if f.endswith('.zip') else f, mode='r')


def run_sums(P, s, red):
    R = Path(P) / '1-segmentation' / 'reference_segmentation'
    T = int(s['ranges'][-1][1])
    n_g = int(s['n_global'])
    mdir = os.environ.get('BLEND_MASKS')
    cache = Path(mdir) / 'run_sums.npz' if mdir else None
    if cache is not None and cache.exists():
        c = np.load(cache)
        return [(c[f'S{k}'], c[f'A{k}'], c[f'C{k}']) for k in range(len(s['bounds']))]
    shape = np.asarray(red[0]).shape
    zz, yy, xx = [g.ravel().astype(np.float64) for g in np.meshgrid(*[np.arange(n) for n in shape], indexing='ij')]
    out = []
    for k, bb in enumerate(s['bounds']):   # (core start, core end, run start, run end)
        a, b = int(bb[2]), int(bb[3])
        mdir = os.environ.get('BLEND_MASKS')   # full-run shared masks from blend_masks.py
        m = zarr.open(str(Path(mdir) / f'segment_{k:02d}.zarr') if mdir else str(R / f'segment_{k:02d}' / 'masks_shared.zarr'), mode='r')
        lut = s[f'global_of_{k:02d}']
        S = np.full((T, n_g + 1), np.nan)
        A = np.zeros((T, n_g + 1))
        C = np.full((T, n_g + 1, 3), np.nan)
        for t in range(int(a), int(b)):
            lab = np.asarray(m[t]).ravel()
            img = np.asarray(red[t]).ravel().astype(np.float64)
            n = len(lut)
            sm = np.bincount(lab, weights=img, minlength=n)[:n]
            ct = np.bincount(lab, minlength=n)[:n]
            g = lut[1:]
            ok = (g > 0) & (ct[1:] > 0)
            S[t, g[ok]] = sm[1:][ok]
            A[t, g[ok]] = ct[1:][ok]
            for j, cc in enumerate((zz, yy, xx)):
                C[t, g[ok], j] = (np.bincount(lab, weights=cc, minlength=n)[:n][1:][ok]) / ct[1:][ok]
        out.append((S, A, C))
        print('run', k, a, b, flush=True)
    if cache is not None:
        np.savez(cache, **{f'{x}{k}': v for k, r in enumerate(out) for x, v in zip('SAC', r)})
    return out


def combine(runs, s, how, kind, max_dist=3.0):
    """how: hard / blend / gated (blend only where the two runs' centroids are within max_dist px in xy; else the
    run of the stitched range)."""
    T = runs[0][0].shape[0]
    mids = [(bb[2] + bb[3]) / 2 for bb in s['bounds']]
    X = np.full(runs[0][0].shape, np.nan)
    if how == 'hard':
        for k, (ca, cb) in enumerate(s['ranges']):
            S, A = runs[k][:2]
            X[ca:cb] = S[ca:cb] if kind == 'sum' else S[ca:cb] / np.where(A[ca:cb] > 0, A[ca:cb], np.nan)
        return X
    num = np.zeros_like(X); den = np.zeros_like(X)
    t = np.arange(T)
    hard = combine(runs, s, 'hard', kind) if how == 'gated' else None
    for k, (S, A, C) in enumerate(runs):
        w = np.zeros(T)
        lo = mids[k - 1] if k > 0 else -np.inf
        hi = mids[k + 1] if k + 1 < len(mids) else np.inf
        w[(t >= lo) & (t <= mids[k])] = 1 if k == 0 else 0
        if k > 0:
            sel = (t >= lo) & (t <= mids[k]); w[sel] = (t[sel] - lo) / (mids[k] - lo)
        if k + 1 < len(mids):
            sel = (t > mids[k]) & (t < hi); w[sel] = (hi - t[sel]) / (hi - mids[k])
        else:
            w[t > mids[k]] = 1
        a, b = s['bounds'][k][2:4]
        w[(t < a) | (t >= b)] = 0
        V = S if kind == 'sum' else S / np.where(A > 0, A, np.nan)
        ok = np.isfinite(V) & (w[:, None] > 0)
        num += np.where(ok, V * w[:, None], 0); den += np.where(ok, w[:, None], 0)
    X = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    if how in ('gated', 'pairgate'):
        # where two runs both have the neuron and disagree in position, keep the hard choice
        # (gated: per volume; pairgate: per neuron and boundary, on the median distance over the overlap)
        bad = np.zeros(X.shape, bool)
        for k in range(1, len(runs)):
            d = np.hypot(*(runs[k][2][..., j] - runs[k - 1][2][..., j] for j in (1, 2)))
            if how == 'gated':
                bad |= np.isfinite(d) & (d > max_dist)
            else:
                with np.errstate(all='ignore'):
                    import warnings; warnings.simplefilter('ignore')
                    med = np.nanmedian(d, 0)
                ov = np.zeros(T, bool); ov[int(s['bounds'][k][2]):int(s['bounds'][k - 1][3])] = True
                bad |= ov[:, None] & (np.nan_to_num(med, nan=0) > max_dist)[None, :]
        X = np.where(bad, hard, X)
        print('gated: kept hard in', int(bad.sum()), 'neuron-volumes', flush=True)
    return X


def xtalk(X, pos, keep, lo, hi, max_dz=1):
    """median correlation of high-passed traces of pairs lo-hi px apart in xy, <= max_dz planes (compare_methods)."""
    from scipy.spatial.distance import cdist
    H = X[keep] - X[keep].rolling(31, center=True, min_periods=5).median()
    p = pos.loc[keep]
    dxy = cdist(p[['x', 'y']].values, p[['x', 'y']].values); dz = np.abs(p.z.values[:, None] - p.z.values[None, :])
    iu = np.triu_indices(len(p), 1)
    sel = (dxy[iu] >= lo) & (dxy[iu] < hi) & (dz[iu] <= max_dz)
    C = H.corr(min_periods=100).values[iu[0][sel], iu[1][sel]]
    C = C[np.isfinite(C)]
    return round(float(np.median(C)), 3) if len(C) else np.nan


def big_steps(F, k=3, thresh=0.05):
    pre = F.rolling(k, min_periods=k).median()
    post = F[::-1].rolling(k, min_periods=k).median()[::-1].shift(-1)
    st = np.abs(np.log(post / pre))
    return 100 * float((st > thresh).sum().sum() / max(st.notna().sum().sum(), 1)), st


def main(P, out_csv=None):
    s = np.load(Path(P) / '1-segmentation' / 'reference_segmentation' / 'segments.npz')
    red = red_of(P)
    runs = run_sums(P, s, red)
    cuts = [int(r[0]) for r in s['ranges'][1:]]
    T = runs[0][0].shape[0]
    # median position per global neuron (z, y, x), from the runs' centroids
    allc = np.concatenate([r[2] for r in runs], 0)
    pos = pd.DataFrame(np.nanmedian(allc, 0)[1:], columns=['z', 'y', 'x'], index=np.arange(1, allc.shape[1]))
    rows = []
    for kind in os.environ.get('KINDS', 'sum,mean').split(','):
        for how in os.environ.get('HOWS', 'hard,blend,gated').split(','):
            X = pd.DataFrame(combine(runs, s, how, kind, max_dist=float(os.environ.get('MAXD', 3)))[:, 1:])
            X.columns = np.arange(1, X.shape[1] + 1)
            keep = X.columns[X.notna().mean() >= 0.5]
            bs, st = big_steps(X[keep])
            # st at index t-1 = step between t-1 and t (post window starts at t)
            sw = np.concatenate([st.iloc[c - 1].dropna().values for c in cuts])
            ct = np.concatenate([st.iloc[c + 36].dropna().values for c in cuts if c + 40 < T])
            r = dict(project=Path(P).name[:40], kind=kind, how=how, maxd=os.environ.get('MAXD', 3), n=len(keep), big_steps=round(bs, 3),
                     sw_p90=round(float(np.quantile(sw, .9)), 4), sw_gt5=round(float((sw > .05).mean()), 3),
                     ctrl_p90=round(float(np.quantile(ct, .9)), 4), ctrl_gt5=round(float((ct > .05).mean()), 3),
                     xtalk_near=xtalk(X, pos, keep, 8, 12), xtalk_far=xtalk(X, pos, keep, 15, 30))
            rows.append(r)
            print(r, flush=True)
    d = pd.DataFrame(rows)
    if out_csv:
        d.to_csv(out_csv, mode='a', header=not os.path.exists(out_csv), index=False)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
