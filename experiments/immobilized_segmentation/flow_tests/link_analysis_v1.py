"""Why do masks fail to link between segments? Per boundary of a segment-wise run, every mask of both segments:
IoU partner, chained (propagated) vs direct (reference-to-reference patch match) position, placement ratios, local
rigidity, flow divergence / curl, twitch / z jumps; classification of every unlinked mask; non-rigidity of the true
motion between the segment references.
    python link_analysis.py PROJECT_DIR TAG          -> link_<TAG>_masks.csv, link_<TAG>_rigidity.csv, figures
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
import sys, yaml
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import ndimage
from skimage.measure import regionprops
import cv2
cv2.setNumThreads(2)
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow')
import wbfm.utils.segmentation.util.utils_reference_segmentation as R
from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import overlap_iou, ungated_masks, link_masks
from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore

HERE = Path(__file__).parent
proj, tag = Path(sys.argv[1]), sys.argv[2]
rs = proj / '1-segmentation/reference_segmentation'
pc = yaml.safe_load(open(proj / 'dat/preprocessing_config.yaml'))
vf = pc['preprocessed_red_fname']
V = zarr_reader_folder_or_zipstore(vf if vf.startswith('/') else str(proj / vf))
S = np.load(rs / 'segments.npz')
bounds = S['bounds']
P = 32          # patch for direct matching
ST = np.ones((1, 5, 5), bool)


def load_seg(k):
    d = rs / f'segment_{k:02d}'
    ms = np.load(d / 'mask_shifts.npz')
    mo = np.load(d / 'motion.npz')
    masks = np.load(d / 'masks_ref.npy')
    props = {p.label: p for p in regionprops(masks)}
    flow = np.load(d / 'flow.npz') if (d / 'flow.npz').exists() else None
    return dict(dir=d, ms=ms, start=int(mo['start']), masks=masks, props=props, ref=np.load(d / 'ref_mean.npy'),
                labels=ms['labels'], flow=flow, mo=mo)


def mean_volume(t0, t1):
    return np.mean([np.asarray(V[t]).astype(np.float32) for t in range(t0, t1)], axis=0)


def ratio(vol, coords, off):
    """Placement ratio (mask / 2 px xy ring, background-subtracted) of mask voxels moved by off (dz, dy, dx)."""
    bg = np.percentile(vol, 5)
    M = 24
    cc = coords + np.round(off).astype(int) + np.array([6, M, M])
    volp = np.pad(vol, ((6, 6), (M, M), (M, M)), constant_values=bg)
    ok = np.all((cc >= 0) & (cc < volp.shape), axis=1)
    if ok.mean() < 0.7:
        return np.nan
    cc = cc[ok]
    lo = np.maximum(cc.min(0) - 4, 0)
    hi = np.minimum(cc.max(0) + 5, volp.shape)
    box = volp[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    mk = np.zeros(box.shape, bool)
    mk[tuple((cc - lo).T)] = True
    ring = ndimage.binary_dilation(mk, ST) & ~mk
    return (box[mk].mean() - bg) / (box[ring].mean() - bg)


def slab_dog(ref, z0, z1):
    nz = ref.shape[0]
    return R.dog2d(ref[max(z0, 0):max(min(z1, nz), max(z0, 0) + 1)].max(0))


def direct_match(refA, refB, coords, cyx, guess_yx, guess_z, R1=12, R2=24):
    """Where is the neuron of mask (coords in A's reference) in B's reference? Patch (P px, local slab of planes) of
    A's reference DoG matched in B's reference: around the chained guess (+-R1) and around no motion (+-R2); the
    better NCC. Then dz by 3D patch NCC over -3..3 planes. Returns (dy, dx, dz, ncc)."""
    zmin, zmax = coords[:, 0].min(), coords[:, 0].max()
    a = slab_dog(refA, zmin - 2, zmax + 3)
    gz = int(round(guess_z))
    b = slab_dog(refB, zmin - 2 + gz, zmax + 3 + gz)
    (box,), _ = R._mask_boxes(cyx[None], refA.shape[1:], P)
    y0, y1, x0, x1 = box
    tmpl = a[y0:y1, x0:x1]
    best = (None, -np.inf)
    for g, r in ((np.round(guess_yx), R1), (np.zeros(2), R2)):
        off, q = R._match(b, tmpl, box, g, r)
        if off is not None and q > best[1]:
            best = (off + g, q)
    if best[0] is None:
        return np.nan, np.nan, np.nan, np.nan
    dy, dx = best[0]
    # z: 3D patch NCC
    h = 12
    cy, cx = int(round(cyx[0])), int(round(cyx[1]))
    nz = refA.shape[0]
    za, zb = max(zmin - 2, 0), min(zmax + 3, nz)
    A3 = R.dog_filter(refA[:, max(cy - 2 * h, 0):cy + 2 * h, max(cx - 2 * h, 0):cx + 2 * h])
    by, bx = int(round(cy + dy)), int(round(cx + dx))
    B3 = R.dog_filter(refB[:, max(by - 2 * h, 0):by + 2 * h, max(bx - 2 * h, 0):bx + 2 * h])
    ya, xa = cy - max(cy - 2 * h, 0), cx - max(cx - 2 * h, 0)
    yb, xb = by - max(by - 2 * h, 0), bx - max(bx - 2 * h, 0)
    pa = A3[za:zb, max(ya - h, 0):ya + h, max(xa - h, 0):xa + h]
    bestz = (0, -np.inf)
    for dz in range(-3, 4):
        if za + dz < 0 or zb + dz > nz:
            continue
        pb = B3[za + dz:zb + dz, max(yb - h, 0):yb + h, max(xb - h, 0):xb + h]
        if pb.shape != pa.shape or pa.std() == 0 or pb.std() == 0:
            continue
        c = np.corrcoef(pa.ravel(), pb.ravel())[0, 1]
        if c > bestz[1]:
            bestz = (dz, c)
    return dy, dx, bestz[0], best[1]


def local_dev(pos, disp, i, radius=30.0):
    d = np.linalg.norm(pos - pos[i], axis=1)
    nb = (d > 0) & (d <= radius) & np.isfinite(disp[:, 0])
    if nb.sum() < 3:
        return np.nan, int(nb.sum())
    return float(np.linalg.norm(disp[i] - np.median(disp[nb], axis=0))), int(nb.sum())


def local_affine_pred(pos, disp, i, radius=50.0, min_n=5):
    d = np.linalg.norm(pos - pos[i], axis=1)
    nb = (d > 0) & (d <= radius) & np.isfinite(disp[:, 0])
    if nb.sum() < min_n:
        return np.full(2, np.nan)
    X = np.column_stack([pos[nb] - pos[i], np.ones(nb.sum())])
    coef, *_ = np.linalg.lstsq(X, disp[nb], rcond=None)
    return coef[2]


def div_curl(flow_npz, k_win, yx):
    """Divergence and curl (per px) of the segment's MIP window flow at the last window, at points (every 4th px)."""
    f = flow_npz['window_flows'][k_win].astype(np.float32) / 1.0
    step = int(flow_npz['step'])
    fy, fx = ndimage.gaussian_filter(f[0], 2), ndimage.gaussian_filter(f[1], 2)
    dyy, dyx = np.gradient(fy, step)
    dxy, dxx = np.gradient(fx, step)
    div, curl = dyy + dxx, dxy - dyx
    iy = np.clip(np.round(yx[:, 0] / step).astype(int), 0, f.shape[1] - 1)
    ix = np.clip(np.round(yx[:, 1] / step).astype(int), 0, f.shape[2] - 1)
    return div[iy, ix], curl[iy, ix]


rows, rig_rows, fig_data = [], [], []
for k in range(1, len(bounds)):
    A, B = load_seg(k - 1), load_seg(k)
    ov = list(range(bounds[k][0], bounds[k - 1][3]))
    tm = ov[len(ov) // 2]
    shape = A['masks'].shape
    la, lb, iou = overlap_iou(ungated_masks(A['dir'], ov, shape), ungated_masks(B['dir'], ov, shape), ov)
    links = {int(a): int(b) for a, b, _ in S[f'links_{k:02d}']}
    links_b = {b: a for a, b in links.items()}
    ia = {v: i for i, v in enumerate(la)}
    ib = {v: i for i, v in enumerate(lb)}
    vol_ov = mean_volume(ov[0], ov[-1] + 1)
    vol_a0 = mean_volume(A['start'], A['start'] + 10)

    def pos_at(S_, t):
        ms = S_['ms']
        i = t - S_['start']
        out = {}
        for m, lab in enumerate(S_['labels']):
            c = S_['props'][int(lab)].centroid
            out[int(lab)] = np.array([c[0] + np.nan_to_num(ms['shifts_z'][i, m]), c[1] + ms['shifts'][i, m, 0],
                                      c[2] + ms['shifts'][i, m, 1]])
        return out
    posA, posB = pos_at(A, tm), pos_at(B, tm)
    # displacement of every A mask over its segment (chained), for local rigidity
    labsA = [int(l) for l in A['labels']]
    cA = np.array([A['props'][l].centroid for l in labsA])
    iA_ov = tm - A['start']
    dispA_chain = A['ms']['shifts'][iA_ov] - A['ms']['shifts'][0]
    # direct matches of every A mask into B's reference (B's frame ~ the overlap volumes)
    sB0 = B['ms']['shifts'][tm - B['start']]                     # B's own (small) motion at tm, per B mask
    shB = np.nanmedian(sB0, axis=0)
    zB = float(np.nan_to_num(np.nanmedian(B['ms']['shifts_z'][tm - B['start']])))
    direct = np.full((len(labsA), 4), np.nan)
    for m, l in enumerate(labsA):
        p = A['props'][l]
        guess = posA[l][1:] - p.centroid[1:] - shB
        direct[m] = direct_match(A['ref'], B['ref'], p.coords, np.array(p.centroid[1:]), guess,
                                 np.nan_to_num(A['ms']['shifts_z'][iA_ov, m]) - zB)
    # direct positions in the overlap frame (B's reference + B's small motion)
    pdir = {l: np.array([A['props'][l].centroid[0] + direct[m, 2] + zB, A['props'][l].centroid[1] + direct[m, 0] + shB[0],
                         A['props'][l].centroid[2] + direct[m, 1] + shB[1]]) for m, l in enumerate(labsA)}
    labsB = [int(l) for l in B['labels']]
    PB = np.array([posB[l] for l in labsB])
    dc = div_curl(A['flow'], len(A['flow']['window_starts']) - 1, cA[:, 1:]) if A['flow'] is not None \
        else (np.full(len(labsA), np.nan), np.full(len(labsA), np.nan))
    # twitch / z jumps of A near its end, B at its start
    twA = A['ms']['twitch'][iA_ov - 5:iA_ov + 5].any(0)
    zA = A['ms']['shifts_z']
    zjumpA = np.nanmax(np.abs(np.diff(zA[max(iA_ov - 30, 0):iA_ov + 5], axis=0)), axis=0)
    good_direct = direct[:, 3] >= 0.6
    disp_direct = np.where(good_direct[:, None], direct[:, :2], np.nan)
    # rigidity of the true (direct) motion and of the chained motion
    for m, l in enumerate(labsA):
        if not good_direct[m]:
            continue
        pos = cA[:, 1:]
        dev_loc, n_nb = local_dev(pos, disp_direct, m)
        aff = local_affine_pred(pos, disp_direct, m)
        g = np.nanmedian(np.delete(disp_direct, m, 0), axis=0)
        chain_disp = posA[l][1:] - A['props'][l].centroid[1:] - shB
        rig_rows.append(dict(boundary=k, label=l, disp=np.linalg.norm(disp_direct[m]),
                             res_global=np.linalg.norm(disp_direct[m] - g), res_local_transl=dev_loc,
                             res_local_affine=np.linalg.norm(disp_direct[m] - aff), n_nb=n_nb,
                             res_chained=np.linalg.norm(disp_direct[m] - chain_disp), dz_direct=direct[m, 2],
                             dz_chained=posA[l][0] - A['props'][l].centroid[0]))
    # per-mask records
    for side, S_, labs in (('A', A, labsA), ('B', B, labsB)):
        for m, l in enumerate(labs):
            linked = (l in links) if side == 'A' else (l in links_b)
            row = dict(boundary=k, side=side, label=l, linked=linked, size=len(S_['props'][l].coords))
            p = posA[l] if side == 'A' else posB[l]
            row.update(z=p[0], y=p[1], x=p[2])
            # best IoU partner and split / merge
            if side == 'A':
                v = iou[ia[l]] if l in ia else np.zeros(len(lb))
                others = lb
            else:
                v = iou[:, ib[l]] if l in ib else np.zeros(len(la))
                others = la
            j = int(np.argmax(v)) if len(v) else 0
            row.update(best_iou=float(v[j]) if len(v) else 0, n_partners_iou01=int((v >= 0.1).sum()))
            partner = int(others[j]) if len(v) and v[j] > 0 else None
            if partner is not None:
                ps = (B if side == 'A' else A)['props'][partner]
                row['size_ratio'] = len(ps.coords) / row['size']
                # is the partner itself overlapping >= 2 masks of this side (merge)?
                col = iou[:, ib[partner]] if side == 'A' else iou[ia[partner]]
                row['partner_n_iou01'] = int((col >= 0.1).sum())
            # nearest mask of the other segment at the chained positions (3D, z in planes)
            if side == 'A':
                dist = np.linalg.norm(PB[:, 1:] - p[1:], axis=1)
                jn = int(np.argmin(dist))
                row.update(nn_xy=dist[jn], nn_dz=PB[jn, 0] - p[0])
                row['ratio_overlap'] = ratio(vol_ov, A['props'][l].coords, p - np.array(A['props'][l].centroid))
                row['ratio_start'] = ratio(vol_a0, A['props'][l].coords,
                                           np.r_[np.nan_to_num(A['ms']['shifts_z'][0:10, m].mean()),
                                                 A['ms']['shifts'][0:10, m].mean(0)])
                row.update(direct_ncc=direct[m, 3], chain_err=np.linalg.norm(p[1:] - pdir[l][1:]),
                           chain_err_z=p[0] - pdir[l][0])
                dd = np.linalg.norm(PB[:, 1:] - pdir[l][1:], axis=1)
                jd = int(np.argmin(dd))
                row.update(nn_direct_xy=dd[jd], nn_direct_dz=PB[jd, 0] - pdir[l][0], nn_direct_label=labsB[jd],
                           nn_direct_linked=labsB[jd] in links_b)
                row['ratio_direct'] = ratio(vol_ov, A['props'][l].coords, pdir[l] - np.array(A['props'][l].centroid))
                row['local_dev_chain'] = local_dev(cA[:, 1:], dispA_chain, m)[0]
                row.update(div=dc[0][m], curl=dc[1][m], twitch=bool(twA[m]), zjump=float(zjumpA[m]))
            else:
                PA = np.array([posA[x] for x in labsA])
                PD = np.array([pdir[x] for x in labsA])
                dist = np.linalg.norm(PA[:, 1:] - p[1:], axis=1)
                jn = int(np.argmin(dist))
                row.update(nn_xy=dist[jn], nn_dz=PA[jn, 0] - p[0])
                dd = np.where(good_direct, np.linalg.norm(PD[:, 1:] - p[1:], axis=1), np.inf)
                jd = int(np.argmin(dd))
                row.update(nn_direct_xy=dd[jd], nn_direct_dz=PD[jd, 0] - p[0], nn_direct_label=labsA[jd],
                           nn_direct_linked=labsA[jd] in links, nn_direct_chain_err=np.linalg.norm(PA[jd, 1:] - PD[jd, 1:]))
                row['ratio_overlap'] = ratio(vol_ov, B['props'][l].coords, p - np.array(B['props'][l].centroid))
                # is the neuron visible in A's reference at the direct position? (A's ref at its frame: invert roughly)
            rows.append(row)
    fig_data.append(dict(k=k, refB=B['ref'], posA=posA, posB=posB, pdir=pdir, links=links, links_b=links_b,
                         vol_ov=vol_ov))
    print(f'boundary {k}: {len(links)} links of {len(labsA)} / {len(labsB)} masks', flush=True)

D = pd.DataFrame(rows)
D.to_csv(HERE / f'link_{tag}_masks.csv', index=False)
RG = pd.DataFrame(rig_rows)
RG.to_csv(HERE / f'link_{tag}_rigidity.csv', index=False)


# ---------------- classification ----------------
def classify(r):
    if r.side == 'A':
        if not np.isfinite(r.direct_ncc) or r.direct_ncc < 0.6:
            return 'A: neuron not found in next reference (gone / dim / changed)'
        drift = r.chain_err > 3 or abs(r.chain_err_z) >= 2
        partner_there = r.nn_direct_xy <= 3 and abs(r.nn_direct_dz) <= 2.5
        if drift and partner_there:
            return 'A: mask drifted, partner exists (motion error)'
        if drift:
            return 'A: mask drifted, no partner (motion error + not segmented)'
        if partner_there:
            if r.nn_direct_linked:
                return 'A: partner exists but linked to another A mask (split / merge / duplicate)'
            if r.get('size_ratio', 1) < 0.5 or r.get('size_ratio', 1) > 2:
                return 'A: partner exists, size differs > 2x'
            if abs(r.nn_direct_dz) >= 1.5:
                return 'A: partner exists, z offset >= 1.5 planes'
            return 'A: partner exists, shape / IoU < 0.3'
        return 'A: placed well, no mask there in next segment (segmentation difference)'
    else:
        if r.nn_direct_xy <= 3 and abs(r.nn_direct_dz) <= 2.5:
            if r.nn_direct_linked:
                return 'B: A neuron there, linked to another B mask (split / merge / duplicate)'
            if r.nn_direct_chain_err > 3:
                return 'B: A mask there but drifted away (motion error)'
            return 'B: A mask there, shape / z / IoU < 0.3'
        return 'B: no mask there in previous segment (segmentation difference)'


U = D[~D.linked].copy()
U['cause'] = U.apply(classify, axis=1)
U.to_csv(HERE / f'link_{tag}_unlinked.csv', index=False)
print('\nunlinked masks per cause and boundary')
tab = U.groupby(['cause', 'boundary']).size().unstack(fill_value=0)
tab['total'] = tab.sum(1)
print(tab.to_string())
print('\nlinked / total per boundary:', D.groupby(['boundary', 'side']).linked.agg(['sum', 'size']).to_string())
L = D[D.linked & (D.side == 'A')]
print('\nlinked A masks: chain_err median %.2f, ratio_overlap median %.2f' % (L.chain_err.median(), L.ratio_overlap.median()))
for c in ['A: mask drifted, partner exists (motion error)', 'A: placed well, no mask there in next segment (segmentation difference)']:
    s = U[U.cause == c]
    if len(s):
        print(f'  {c}: n {len(s)}, chain_err median {s.chain_err.median():.1f}, ratio start {s.ratio_start.median():.2f} -> overlap {s.ratio_overlap.median():.2f} (direct {s.ratio_direct.median():.2f}), local_dev_chain {s.local_dev_chain.median():.1f}, |div| {s["div"].abs().median():.3f}, twitch {s.twitch.mean():.2f}, zjump>=1 {np.mean(s.zjump >= 1):.2f}')
s = L
print(f'  linked A: local_dev_chain {s.local_dev_chain.median():.1f}, |div| {s["div"].abs().median():.3f}, twitch {s.twitch.mean():.2f}, zjump>=1 {np.mean(s.zjump >= 1):.2f}')
print('\nnon-rigidity of the direct (reference-to-reference) displacement, per boundary: median px (fraction <= 2 px)')
for k, g in RG.groupby('boundary'):
    f = lambda c: f'{g[c].median():.2f} ({np.mean(g[c] <= 2):.2f})'
    print(f'  {k}: n {len(g)}, |disp| {g.disp.median():.1f}; global transl {f("res_global")}, local transl 30px {f("res_local_transl")}, local affine 50px {f("res_local_affine")}, chained {f("res_chained")}; dz direct != 0: {np.mean(g.dz_direct != 0):.2f}')

# ---------------- linking by direct matching (would a reference-to-reference registration link them?) ----------
from scipy.optimize import linear_sum_assignment
print('\nlinks: IoU (as run) vs Hungarian on 3D distance (xy px, z planes x 2) after direct matching, <= 3')
for fd in fig_data:
    k = fd['k']
    la_ = [l for l in fd['pdir'] if np.isfinite(fd['pdir'][l][0])]
    PDa = np.array([fd['pdir'][l] for l in la_])
    lb_ = list(fd['posB'])
    PBb = np.array([fd['posB'][l] for l in lb_])
    w = np.array([1, 1, 1.0])
    d = np.sqrt((((PDa[:, None] - PBb[None]) * np.array([2, 1, 1])) ** 2).sum(-1))
    r_, c_ = linear_sum_assignment(d)
    ok = d[r_, c_] <= 3
    pairs = {la_[i]: lb_[j] for i, j in zip(r_[ok], c_[ok])}
    agree = sum(1 for a, b in pairs.items() if fd['links'].get(a) == b)
    print(f'  boundary {k}: IoU links {len(fd["links"])}, direct-distance links {len(pairs)} (same as IoU: {agree}, '
          f'IoU links not found {len(fd["links"]) - agree})')

# ---------------- figure ----------------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, len(fig_data), figsize=(7 * len(fig_data), 8))
axes = np.atleast_1d(axes)
for ax, fd in zip(axes, fig_data):
    img = fd['vol_ov'].max(0)
    lo, hi = np.percentile(img, [50, 99.7])
    ax.imshow(np.clip((img - lo) / (hi - lo), 0, 1), cmap='gray')
    Uk = U[U.boundary == fd['k']].set_index(['side', 'label'])
    for l, p in fd['posA'].items():
        if l in fd['links']:
            ax.plot(p[2], p[1], 'o', ms=4, mfc='none', mec='lime', mew=0.8)
        else:
            ax.plot(p[2], p[1], 'o', ms=6, mfc='none', mec='red', mew=1.2)
            q = fd['pdir'][l]
            if np.isfinite(q[0]) and np.linalg.norm(q[1:] - p[1:]) > 1:
                ax.annotate('', xy=(q[2], q[1]), xytext=(p[2], p[1]),
                            arrowprops=dict(arrowstyle='->', color='yellow', lw=1))
    for l, p in fd['posB'].items():
        if l not in fd['links_b']:
            ax.plot(p[2], p[1], 'x', ms=6, color='cyan', mew=1.2)
    ax.set_title(f"boundary {fd['k']}: green o linked, red o unlinked (prev. segment, propagated),\n"
                 f"cyan x unlinked (next segment), yellow arrow: propagated -> direct match", fontsize=9)
    ys = [p[1] for p in fd['posA'].values()]
    xs = [p[2] for p in fd['posA'].values()]
    ax.set_xlim(min(xs) - 30, max(xs) + 30)
    ax.set_ylim(max(ys) + 30, min(ys) - 30)
    ax.axis('off')
plt.tight_layout()
plt.savefig(HERE / f'link_{tag}_overlay.png', dpi=80)
# displacement field figure (direct, A ref -> B ref) with local-affine residual
fig, axes = plt.subplots(1, len(fig_data), figsize=(6 * len(fig_data), 7))
axes = np.atleast_1d(axes)
for ax, (k, g) in zip(axes, RG.groupby('boundary')):
    A = load_seg(k - 1)
    c = np.array([A['props'][l].centroid[1:] for l in g.label])
    D_ = D[(D.boundary == k) & (D.side == 'A')].set_index('label')
    p = np.array([[D_.loc[l, 'y'], D_.loc[l, 'x']] for l in g.label])
    # direct displacement vectors from A-ref position
    ref = A['ref'].max(0)
    lo, hi = np.percentile(ref, [50, 99.7])
    ax.imshow(np.clip((ref - lo) / (hi - lo), 0, 1), cmap='gray')
    dirp = np.array([D_.loc[l, 'y'] for l in g.label])
    sc = ax.scatter(c[:, 1], c[:, 0], c=np.clip(g.res_local_affine, 0, 6), cmap='magma_r', s=18, vmin=0, vmax=6)
    # arrows: true (direct) displacement x3
    rows_ = [r for r in rig_rows if r['boundary'] == k]
    ax.set_title(f'boundary {k}: masks of the previous segment, colour = residual of a local affine\n'
                 f'model (50 px) of the direct displacement (px, 0-6)', fontsize=9)
    ax.set_xlim(c[:, 1].min() - 30, c[:, 1].max() + 30)
    ax.set_ylim(c[:, 0].max() + 30, c[:, 0].min() - 30)
    ax.axis('off')
    plt.colorbar(sc, ax=ax, fraction=0.03)
plt.tight_layout()
plt.savefig(HERE / f'link_{tag}_rigidity.png', dpi=80)
