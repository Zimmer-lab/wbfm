"""Would sub-pixel mask sums remove the 1-px rounding steps? (session immob_segmentation, 2026-12-05). Offline, per run:
each label's shared shape (masks_ref_shared.npy) moved by its saved shift, red summed (a) at the rounded shift (as the
pipeline, but without the overlap check), (b) bilinear in xy: the four integer shifts around the fractional one,
weighted (= summing the image sampled at the fractional position); z rounded in both. Gate: the run's ok. Then the runs
crossfaded (segment_blend_weights) and the metrics of blend_test.
    python -I subpix_test.py PROJECT [OUT_CSV]"""
import sys, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import segment_blend_weights
sys.path.insert(0, str(Path(__file__).parent))
from blend_test import red_of, big_steps, xtalk
from skimage.measure import regionprops

P = Path(sys.argv[1]); R = P / '1-segmentation/reference_segmentation'; s = np.load(R / 'segments.npz')
red = red_of(P); K = len(s['bounds']); T = int(s['ranges'][-1][1]); n_g = int(s['n_global'])
cache = P / 'subpix_sums.npz'
if cache.exists():
    c = np.load(cache); SR, SB, POS = c['SR'], c['SB'], c['POS']
else:
    SR = np.full((K, T, n_g + 1), np.nan); SB = SR.copy(); POS = np.full((K, n_g + 1, 3), np.nan)
    for k in range(K):
        d = R / f'segment_{k:02d}'
        ms = np.load(d / 'mask_shifts.npz'); t0 = int(np.load(d / 'motion.npz')['start'])
        ref = np.load(d / 'masks_ref_shared.npy'); shape = np.array(ref.shape)
        props = {p.label: p.coords for p in regionprops(ref)}
        labs = [int(l) for l in ms['labels'] if int(l) in props]
        mi = np.searchsorted(ms['labels'], labs); gl = s[f'global_of_{k:02d}'][labs]
        for l, g in zip(labs, gl): POS[k, g] = props[l].mean(0)
        a, b = int(s['bounds'][k][2]), int(s['bounds'][k][3])
        for t in range(a, b):
            img = np.asarray(red[t]).astype(np.float64); i = t - t0
            for l, m, g in zip(labs, mi, gl):
                if not ms['ok'][i, m] or np.isnan(ms['shifts'][i, m, 0]): continue
                c = props[l]; sy, sx = ms['shifts'][i, m]; dz = int(round(float(ms['shifts_z'][i, m]))) if ms['shifts_z'].ndim == 2 else 0
                def at(oy, ox):
                    q = c + np.array([dz, oy, ox]); q = q[np.all((q >= 0) & (q < shape), 1)]
                    return img[tuple(q.T)].sum() if len(q) >= 0.5 * len(c) else np.nan
                SR[k, t, g] = at(int(round(sy)), int(round(sx)))
                y0, x0 = int(np.floor(sy)), int(np.floor(sx)); fy, fx = sy - y0, sx - x0
                SB[k, t, g] = ((1 - fy) * (1 - fx) * at(y0, x0) + (1 - fy) * fx * at(y0, x0 + 1) +
                               fy * (1 - fx) * at(y0 + 1, x0) + fy * fx * at(y0 + 1, x0 + 1))
        print('run', k, flush=True)
    np.savez(cache, SR=SR, SB=SB, POS=POS)
W = segment_blend_weights(s['bounds'], s['ranges'], T)
cuts = [int(r[0]) for r in s['ranges'][1:]]
pos = pd.DataFrame(np.nanmedian(POS, 0)[1:], columns=['z', 'y', 'x'], index=np.arange(1, n_g + 1))
rows = []
for nm, S in (('rounded', SR), ('bilinear', SB)):
    for how in ('hard', 'blend'):
        if how == 'hard':
            X = np.full((T, n_g + 1), np.nan)
            for k, (ca, cb) in enumerate(s['ranges']): X[ca:cb] = S[k, ca:cb]
        else:
            ok = np.isfinite(S); w = W[:, :, None] * ok
            X = np.where(w.sum(0) > 0, np.nansum(np.where(ok, S, 0) * w, 0) / np.where(w.sum(0) > 0, w.sum(0), 1), np.nan)
        X = pd.DataFrame(X[:, 1:], columns=np.arange(1, n_g + 1))
        keep = X.columns[X.notna().mean() >= .5]
        bs, st = big_steps(X[keep])
        sw = np.concatenate([st.iloc[c - 1].dropna().values for c in cuts])
        ct = np.concatenate([st.iloc[c + 36].dropna().values for c in cuts if c + 40 < T])
        r = dict(project=P.name[11:45], sums=nm, how=how, n=len(keep), big_steps=round(bs, 3), sw_gt5=round(float((sw > .05).mean()), 3),
                 ctrl_gt5=round(float((ct > .05).mean()), 3), xtalk_near=xtalk(X, pos, keep, 8, 12), xtalk_far=xtalk(X, pos, keep, 15, 30))
        rows.append(r); print(r, flush=True)
if len(sys.argv) > 2:
    pd.DataFrame(rows).to_csv(sys.argv[2], mode='a', header=not os.path.exists(sys.argv[2]), index=False)
# same-pair crosstalk, crossfaded rounded vs bilinear (neurons present >= 50% in both)
from scipy.spatial.distance import cdist
Xs = {}
for nm, S in (('rounded', SR), ('bilinear', SB)):
    ok = np.isfinite(S); w = W[:, :, None] * ok
    X = np.where(w.sum(0) > 0, np.nansum(np.where(ok, S, 0) * w, 0) / np.where(w.sum(0) > 0, w.sum(0), 1), np.nan)
    Xs[nm] = pd.DataFrame(X[:, 1:], columns=np.arange(1, n_g + 1))
keep = [c for c in Xs['rounded'].columns if Xs['rounded'][c].notna().mean() >= .5 and Xs['bilinear'][c].notna().mean() >= .5]
p = pos.loc[keep]; dxy = cdist(p[['x', 'y']].values, p[['x', 'y']].values); dz = np.abs(p.z.values[:, None] - p.z.values[None, :])
iu = np.triu_indices(len(p), 1)
C = {nm: (X[keep] - X[keep].rolling(31, center=True, min_periods=5).median()).corr(min_periods=100).values for nm, X in Xs.items()}
for lo, hi in ((4, 8), (8, 12), (15, 30)):
    sel = (dxy[iu] >= lo) & (dxy[iu] < hi) & (dz[iu] <= 1)
    a, b = C['rounded'][iu[0][sel], iu[1][sel]], C['bilinear'][iu[0][sel], iu[1][sel]]; ok = np.isfinite(a) & np.isfinite(b)
    print(f'{P.name[11:45]} same pairs {lo}-{hi} px: n {ok.sum()}, rounded {np.median(a[ok]):.3f}, bilinear {np.median(b[ok]):.3f}, median diff {np.median(b[ok] - a[ok]):+.3f}', flush=True)
