"""Multi-hop carry accuracy, leave-one-out: neurons native in runs j and j+h (h = 1..H) are carried from j through the
intermediate runs (as if absent there) with carry_hop (flow only; the first hop with run j's saved shifts), and the
carried place is compared with the segmented place in j+h. Variants: flow only; flow + template re-anchoring at each
hop (the neuron's patch from its NATIVE run j's reference mean, matched in the target run's reference mean, +-3 px,
yx only, used only where it moves the place by <= 3 px). Directions forward and backward.
    python -I multihop_loo.py PROJECT [H] [OUT_CSV]"""
import sys, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
import wbfm.utils.segmentation.util.utils_reference_segmentation_segments as S
P = Path(sys.argv[1]); H = int(sys.argv[2]) if len(sys.argv) > 2 else 4
R = P / '1-segmentation/reference_segmentation'; s = np.load(R / 'segments.npz')
K = len(s['bounds']); seg_dirs = [R / f'segment_{k:02d}' for k in range(K)]
labels_of = [np.load(d / 'mask_shifts.npz')['labels'] for d in seg_dirs]
global_of = [s[f'global_of_{k:02d}'][:int(labels_of[k].max()) + 1] for k in range(K)]
refs = [np.load(d / 'masks_ref.npy') for d in seg_dirs]
means = [np.load(d / 'ref_mean.npy') for d in seg_dirs]
bounds, ranges = s['bounds'], s['ranges']
switch = [None]
for k in range(1, K):
    t = int(ranges[k][0]); t = t if t < bounds[k - 1][3] else t - 1
    switch.append((S.rounded_shifts_at(seg_dirs[k - 1], t), S.rounded_shifts_at(seg_dirs[k], t)))
_, placed, _ = S.shared_mask_shapes(refs, labels_of, global_of, switch_shifts=switch, return_shapes=True,
                                    max_dev=(1, 1, 1), cut_overlaps_all_segments=True)
runs = [S.RunFlow(d) for d in seg_dirs]
native = [{int(global_of[k][l]): int(l) for l in labels_of[k]} for k in range(K)]
nz, ny, nx = means[0].shape; HP, SR = 8, 3
def patch(img, z, y, x):
    if z - 1 < 0 or z + 2 > nz or y - HP < 0 or y + HP + 1 > ny or x - HP < 0 or x + HP + 1 > nx: return None
    p = img[z - 1:z + 2, y - HP:y + HP + 1, x - HP:x + HP + 1].astype(np.float64); p = p - p.mean(); n = np.linalg.norm(p)
    return p / n if n > 0 else None
def refine(tmpl, B, pb):
    zb, yb, xb = np.round(pb).astype(int)
    sc = np.full((2 * SR + 1, 2 * SR + 1), -np.inf)
    for j, dy in enumerate(range(-SR, SR + 1)):
        for l, dx in enumerate(range(-SR, SR + 1)):
            q = patch(B, zb, yb + dy, xb + dx)
            if q is not None: sc[j, l] = float((tmpl * q).sum())
    if not np.isfinite(sc).any(): return pb
    j, l = np.unravel_index(np.argmax(sc), sc.shape)
    sub = []
    for vm, v0, vp in ((sc[j - 1, l] if j > 0 else np.nan, sc[j, l], sc[j + 1, l] if j < 2 * SR else np.nan),
                       (sc[j, l - 1] if l > 0 else np.nan, sc[j, l], sc[j, l + 1] if l < 2 * SR else np.nan)):
        den = vm - 2 * v0 + vp; sub.append(0.5 * (vm - vp) / den if np.isfinite(den) and den < 0 else 0.0)
    frac = pb - np.round(pb)
    return np.array([pb[0], yb + j - SR + sub[0] + frac[1], xb + l - SR + sub[1] + frac[2]])
def vols(k):
    lo, hi = int(bounds[k][2]), int(bounds[k - 1][3]); c = min(max(int(ranges[k][0]), lo), hi - 1)
    return np.arange(max(lo, c - 4), min(hi, c + 5))
rows = []
for j in range(K):
    for dr in (+1, -1):
        targets = [j + dr * h for h in range(1, H + 1) if 0 <= j + dr * h < K]
        if not targets: continue
        gs = [g for g in native[j] if g in native[targets[0]]]
        if not gs: continue
        la = [native[j][g] for g in gs]
        c0 = [placed[j][l].astype(float) for l in la]
        tmpl = [patch(means[j], *np.round(c.mean(0)).astype(int)) for c in c0]
        cf = [c.copy() for c in c0]; ct = [c.copy() for c in c0]
        src = j
        for h, b in enumerate(targets, 1):
            v = vols(max(src, b))
            if h == 1:
                ss, so = S._saved_shifts(seg_dirs[j], la, v)
                df = S.carry_hop(runs[src], runs[b], cf, v, ss, so); dt = df
            else:
                df = S.carry_hop(runs[src], runs[b], cf, v); dt = S.carry_hop(runs[src], runs[b], ct, v)
            for i, g in enumerate(gs):
                if np.isnan(df[i]).any() or np.isnan(dt[i]).any(): cf[i] = cf[i] * np.nan; ct[i] = ct[i] * np.nan; continue
                cf[i] = cf[i] + df[i]; ct[i] = ct[i] + dt[i]
                if tmpl[i] is not None:
                    p = ct[i].mean(0); r = refine(tmpl[i], means[b], p)
                    if np.hypot(*(r - p)[1:]) <= 3: ct[i] = ct[i] + (r - p)
                if g in native[b]:
                    nat = placed[b][native[b][g]].mean(0)
                    ef, et = nat - cf[i].mean(0), nat - ct[i].mean(0)
                    rows.append(dict(j=j, dr=dr, h=h, g=g, e_flow=np.hypot(*ef[1:]), e_tmpl=np.hypot(*et[1:]), ez=ef[0]))
            src = b
D = pd.DataFrame(rows).dropna(); D['project'] = P.name[11:45]
if len(sys.argv) > 3: D.to_csv(sys.argv[3], mode='a', header=not os.path.exists(sys.argv[3]), index=False)
g = D.groupby('h').agg(n=('g', 'size'), flow_med=('e_flow', 'median'), flow_gt2=('e_flow', lambda e: (e > 2).mean()),
                       tmpl_med=('e_tmpl', 'median'), tmpl_gt2=('e_tmpl', lambda e: (e > 2).mean()),
                       z_gt1=('ez', lambda e: (e.abs() > 1).mean())).round(3)
print(P.name[11:45]); print(g.to_string(), flush=True)
