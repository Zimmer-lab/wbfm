"""Leave-one-out check of carried traces (session immob_segmentation, 2026-12-05): for neurons both runs k-1 and k
segmented, carry k-1's shared shape into run k as if k had not segmented it (carry_hop + landmark correction without the
neuron itself; same gate), move it with carried_mask_motion, and compare its red sum over run k's stitched range with
the neuron's own shape in run k (moved by k's saved shifts; both without overlap resolution, gate of each).
    python -I carry_validate.py PROJECT [BOUNDARIES e.g. 2,3] [STEP]"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
import wbfm.utils.segmentation.util.utils_reference_segmentation_segments as S
sys.path.insert(0, str(Path(__file__).parent))
from blend_test import red_of
P = Path(sys.argv[1]); R = P / '1-segmentation/reference_segmentation'; s = np.load(R / 'segments.npz')
K = len(s['bounds']); B = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [1, K // 2]
STEP = int(sys.argv[3]) if len(sys.argv) > 3 else 2
seg_dirs = [R / f'segment_{k:02d}' for k in range(K)]
labels_of = [np.load(d / 'mask_shifts.npz')['labels'] for d in seg_dirs]
global_of = [s[f'global_of_{k:02d}'][:int(labels_of[k].max()) + 1] for k in range(K)]
refs = [np.load(d / 'masks_ref.npy') for d in seg_dirs]
bounds, ranges = s['bounds'], s['ranges']
switch = [None]
for k in range(1, K):
    t = int(ranges[k][0]); t = t if t < bounds[k - 1][3] else t - 1
    switch.append((S.rounded_shifts_at(seg_dirs[k - 1], t), S.rounded_shifts_at(seg_dirs[k], t)))
_, placed, _ = S.shared_mask_shapes(refs, labels_of, global_of, switch_shifts=switch, return_shapes=True,
                                    max_dev=(1, 1, 1), cut_overlaps_all_segments=True)
red = red_of(P); shape = refs[0].shape
native = [{int(global_of[k][l]): int(l) for l in labels_of[k]} for k in range(K)]
rows = []
for k in B:
    a, b = k - 1, k
    ra, rb = S.RunFlow(seg_dirs[a]), S.RunFlow(seg_dirs[b])
    lo, hi = int(bounds[k][2]), int(bounds[k - 1][3]); c = min(max(int(ranges[k][0]), lo), hi - 1)
    v = np.arange(max(lo, c - 4), min(hi, c + 5))
    common = sorted(set(native[a]) & set(native[b]))
    la = [native[a][g] for g in common]
    ss, so = S._saved_shifts(seg_dirs[a], la, v)
    d = S.carry_hop(ra, rb, [placed[a][l] for l in la], v, ss, so)
    pos = np.array([placed[a][l].mean(0) for l in la]) + d
    res = np.array([placed[b][native[b][g]].mean(0) for g in common]) - pos
    carried, keep = [], []
    for i, g in enumerate(common):
        if np.isnan(d[i]).any(): continue
        o = np.ones(len(common), bool); o[i] = False; o &= ~np.isnan(res).any(1)
        P_, Rr = pos[o], res[o]
        dxy = np.hypot(P_[:, 1] - pos[i, 1], P_[:, 2] - pos[i, 2]); dxy[np.abs(P_[:, 0] - pos[i, 0]) > 2] = np.inf
        j = np.argsort(dxy)[:6]; j = j[dxy[j] <= 30]
        gate = len(j) >= 3 and np.median(np.hypot(Rr[j, 1], Rr[j, 2])) < 1.0
        corr = np.median(Rr[j], 0) if len(j) >= 3 else np.zeros(3)
        cc = placed[a][la[i]] + np.round(d[i] + corr).astype(int)
        cc = cc[np.all((cc >= 0) & (cc < np.array(shape)), 1)]
        carried.append(cc); keep.append((g, gate, float(np.hypot(*(pos[i] + corr - placed[b][native[b][g]].mean(0))[1:]))))
    mot = S.carried_mask_motion(seg_dirs[b], carried)
    lb = [native[b][g] for g, _, _ in keep]
    ms = np.load(seg_dirs[b] / 'mask_shifts.npz'); t0 = rb.start
    mi = np.searchsorted(ms['labels'], lb)
    ts = np.arange(int(ranges[k][0]), int(ranges[k][1]), STEP)
    Sc = np.full((len(ts), len(keep)), np.nan); Sn = Sc.copy(); IoU = Sc.copy()
    for ti, t in enumerate(ts):
        img = np.asarray(red[t]).astype(np.float64); i = t - t0
        for q in range(len(keep)):
            def moved(cv, sxy, sz):
                m = cv + np.array([int(round(sz)), int(round(sxy[0])), int(round(sxy[1]))])
                return m[np.all((m >= 0) & (m < np.array(shape)), 1)]
            if mot['ok'][i, q]:
                mc = moved(carried[q], mot['shifts'][i, q], mot['shifts_z'][i, q]); Sc[ti, q] = img[tuple(mc.T)].sum()
            if ms['ok'][i, mi[q]]:
                mn = moved(placed[b][lb[q]], ms['shifts'][i, mi[q]], ms['shifts_z'][i, mi[q]]); Sn[ti, q] = img[tuple(mn.T)].sum()
                if mot['ok'][i, q]:
                    A = set(map(tuple, mc)); Bv = set(map(tuple, mn)); IoU[ti, q] = len(A & Bv) / max(len(A | Bv), 1)
    for q, (g, gate, err) in enumerate(keep):
        x, y = pd.Series(Sc[:, q]), pd.Series(Sn[:, q]); ok = x.notna() & y.notna()
        if ok.sum() < 20: continue
        hx = x - x.rolling(15, center=True, min_periods=3).median(); hy = y - y.rolling(15, center=True, min_periods=3).median()
        rows.append(dict(k=k, g=g, gate=gate, err=err, iou=np.nanmedian(IoU[:, q]), corr=x[ok].corr(y[ok]),
                         corr_hp=hx[ok].corr(hy[ok]), ratio=float(np.median(x[ok] / y[ok])),
                         present_c=float(x.notna().mean()), present_n=float(y.notna().mean())))
    print('boundary', k, 'done', flush=True)
D = pd.DataFrame(rows); D.to_csv(P / 'carry_validate.csv', index=False)
q = lambda c: (lambda x: x.quantile(c))
print(P.name[11:45])
print(D.groupby('gate').agg(n=('g', 'size'), err_med=('err', 'median'), iou_med=('iou', 'median'), corr_med=('corr', 'median'),
      corr_p10=('corr', q(.1)), corr_hp_med=('corr_hp', 'median'), corr_hp_p10=('corr_hp', q(.1)),
      ratio_med=('ratio', 'median'), ratio_p10=('ratio', q(.1)), present_c=('present_c', 'median'), present_n=('present_n', 'median')).round(3).to_string())
