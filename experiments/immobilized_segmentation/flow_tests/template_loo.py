"""Leave-one-out of a template refinement of the carried place (1 hop): each linked neuron carried with carry_hop (flow
only), then refined by matching its patch in run a's reference mean (yx +-H px, planes z-1..z+1, mean-subtracted) to run
b's reference mean over integer shifts +-S px in yx and +-1 plane (normalised cross-correlation; parabola sub-pixel
in y and x). Error vs its segmented place in b. Also the landmark gate quantity (mag) as in gate_loo.py.
    python -I template_loo.py PROJECT [OUT_CSV]   (env H=8 S=3)"""
import sys, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
import wbfm.utils.segmentation.util.utils_reference_segmentation_segments as S
H = int(os.environ.get('H', 8)); SR = int(os.environ.get('S', 3))
P = Path(sys.argv[1]); R = P / '1-segmentation/reference_segmentation'; s = np.load(R / 'segments.npz')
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
nz, ny, nx = means[0].shape


def patch(img, z, y, x):
    if z - 1 < 0 or z + 2 > nz or y - H < 0 or y + H + 1 > ny or x - H < 0 or x + H + 1 > nx:
        return None
    p = img[z - 1:z + 2, y - H:y + H + 1, x - H:x + H + 1].astype(np.float64)
    p = p - p.mean(); n = np.linalg.norm(p)
    return p / n if n > 0 else None


def refine(A, B, ca, pb):
    za, ya, xa = np.round(ca).astype(int); zb, yb, xb = np.round(pb).astype(int)
    t = patch(A, za, ya, xa)
    if t is None:
        return None, np.nan
    sc = np.full((3, 2 * SR + 1, 2 * SR + 1), -np.inf)
    for i, dz in enumerate((-1, 0, 1)):
        for j, dy in enumerate(range(-SR, SR + 1)):
            for l, dx in enumerate(range(-SR, SR + 1)):
                q = patch(B, zb + dz, yb + dy, xb + dx)
                if q is not None:
                    sc[i, j, l] = float((t * q).sum())
    if not np.isfinite(sc).any():
        return None, np.nan
    i, j, l = np.unravel_index(np.argmax(sc), sc.shape)
    sub = []
    for v0, vm, vp in ((sc[i, j, l], sc[i, j - 1, l] if j > 0 else np.nan, sc[i, j + 1, l] if j < 2 * SR else np.nan),
                       (sc[i, j, l], sc[i, j, l - 1] if l > 0 else np.nan, sc[i, j, l + 1] if l < 2 * SR else np.nan)):
        den = vm - 2 * v0 + vp
        sub.append(0.5 * (vm - vp) / den if np.isfinite(den) and den < 0 else 0.0)
    # the template is centred on the rounded centroid of a: keep a's fractional part
    frac = ca - np.round(ca)
    return np.array([zb + i - 1, yb + j - SR + sub[0], xb + l - SR + sub[1]]) + frac, sc[i, j, l]


rows = []
for k in range(1, K):
    lo, hi = int(bounds[k][2]), int(bounds[k - 1][3]); c = min(max(int(ranges[k][0]), lo), hi - 1)
    v = np.arange(max(lo, c - 4), min(hi, c + 5))
    common = sorted(set(native[k - 1]) & set(native[k]))
    for a, b in ((k - 1, k), (k, k - 1)):
        la = [native[a][g] for g in common]
        ss, so = S._saved_shifts(seg_dirs[a], la, v)
        d = S.carry_hop(runs[a], runs[b], [placed[a][l] for l in la], v, ss, so)
        ca = np.array([placed[a][l].mean(0) for l in la]); pos = ca + d
        nat = np.array([placed[b][native[b][g]].mean(0) for g in common]); res = nat - pos
        for i in range(len(pos)):
            if np.isnan(pos[i]).any():
                continue
            dxy = np.hypot(pos[:, 1] - pos[i, 1], pos[:, 2] - pos[i, 2]); dxy[np.abs(pos[:, 0] - pos[i, 0]) > 2] = np.inf
            dxy[i] = np.inf; dxy[np.isnan(dxy)] = np.inf
            j = np.argsort(dxy)[:6]; j = j[dxy[j] <= 30]
            mag = np.median(np.hypot(res[j, 1], res[j, 2])) if len(j) >= 3 else np.nan
            r, score = refine(means[a], means[b], ca[i], pos[i])
            e_t = nat[i] - r if r is not None else np.full(3, np.nan)
            rows.append(dict(k=k, a=a, b=b, mag=mag, score=score, e_flow=np.hypot(*res[i, 1:]), ez_flow=res[i, 0],
                             e_tmpl=np.hypot(*e_t[1:]), ez_tmpl=e_t[0], fy=res[i, 1], fx=res[i, 2], ty=e_t[1], tx=e_t[2]))
D = pd.DataFrame(rows); D['project'] = P.name[11:45]
if len(sys.argv) > 2:
    D.to_csv(sys.argv[2], mode='a', header=not os.path.exists(sys.argv[2]), index=False)
x = D.dropna(subset=['e_tmpl'])
f = lambda e: f'median {e.median():.2f} >1px {(e > 1).mean():.3f} >2px {(e > 2).mean():.3f}'
print(P.name[11:45], f'n {len(D)}, refined {len(x)}')
print('  flow     ', f(x.e_flow), ' |z|>0.5', (x.ez_flow.abs() > .5).mean().round(3))
print('  template ', f(x.e_tmpl), ' |z|>0.5', (x.ez_tmpl.abs() > .5).mean().round(3))
for q in (0.5, 0.7, 0.8):
    y = x[x.score >= q]; print(f'  score >= {q}: kept {len(y) / len(x):.2f}; flow {f(y.e_flow)}; template {f(y.e_tmpl)}')
y = x[x.mag.isna()]; print(f'  few landmarks ({len(y)}): flow {f(y.e_flow)}; template {f(y.e_tmpl)}')
