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


def brightness(vol, coords, off=(0, 0, 0)):
    cc = np.round(coords + np.asarray(off)).astype(int)
    ok = np.all((cc >= 0) & (cc < vol.shape), axis=1)
    if ok.mean() < 0.7:
        return np.nan
    return float(vol[tuple(cc[ok].T)].mean() - np.percentile(vol, 5))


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


rows, rig_rows, fig_data, chain_rows = [], [], [], []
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
    # (f) chained error vs chain length: direct match of A's reference into the mean of 10 volumes at start + L
    for L in (50, 150, 300):
        t0 = A['start'] + L
        volL = mean_volume(t0 - 5, t0 + 5)
        iL = t0 - A['start']
        for m, l in enumerate(labsA):
            p = A['props'][l]
            ch = A['ms']['shifts'][iL, m]
            dm = direct_match(A['ref'], volL, p.coords, np.array(p.centroid[1:]), ch, np.nan_to_num(A['ms']['shifts_z'][iL, m]))
            chain_rows.append(dict(boundary=k, label=l, L=L, ncc=dm[3], err=np.linalg.norm(ch - dm[:2]),
                                   err_z=np.nan_to_num(A['ms']['shifts_z'][iL, m]) - dm[2]))
    labsB = [int(l) for l in B['labels']]
    brA = np.array([brightness(A['ref'], A['props'][l].coords) for l in labsA])
    brB = np.array([brightness(B['ref'], B['props'][l].coords) for l in labsB])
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
                off_b = (direct[m, 2], direct[m, 0], direct[m, 1])
                row.update(bright_own=brA[m], bright_own_pct=float(np.mean(brA <= brA[m])),
                           bright_other=brightness(B['ref'], A['props'][l].coords, off_b) if good_direct[m] else np.nan,
                           blob_other=ratio(B['ref'], A['props'][l].coords, off_b) if good_direct[m] else np.nan)
                row['bright_other_pct'] = float(np.mean(brB <= row['bright_other'])) if np.isfinite(row['bright_other']) else np.nan
                row['chain_err_L300'] = row['chain_err']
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
                cb = np.array(B['props'][l].centroid)
                nb = good_direct & (np.linalg.norm(cA[:, 1:] - cb[1:], axis=1) <= 40)
                if nb.sum() >= 3:
                    dmed = np.median(direct[nb][:, [2, 0, 1]], axis=0)
                    offA = -dmed
                    row.update(bright_own=brB[m], bright_own_pct=float(np.mean(brB <= brB[m])),
                               bright_other=brightness(A['ref'], B['props'][l].coords, offA),
                               blob_other=ratio(A['ref'], B['props'][l].coords, offA))
                    row['bright_other_pct'] = float(np.mean(brA <= row['bright_other'])) if np.isfinite(row['bright_other']) else np.nan
                # is the neuron visible in A's reference at the direct position? (A's ref at its frame: invert roughly)
            rows.append(row)
    fig_data.append(dict(k=k, refB=B['ref'], posA=posA, posB=posB, pdir=pdir, links=links, links_b=links_b,
                         vol_ov=vol_ov))
    print(f'boundary {k}: {len(links)} links of {len(labsA)} / {len(labsB)} masks', flush=True)

D = pd.DataFrame(rows)
D.to_csv(HERE / f'link_{tag}_masks.csv', index=False)
RG = pd.DataFrame(rig_rows)
RG.to_csv(HERE / f'link_{tag}_rigidity.csv', index=False)
CH = pd.DataFrame(chain_rows)
CH.to_csv(HERE / f'link_{tag}_chainlen.csv', index=False)
print('chained error vs chain length (A ref -> mean of 10 volumes at start + L; matched NCC >= 0.6): median px, frac > 3 px')
for L, g in CH[CH.ncc >= 0.6].groupby('L'):
    print(f'  L {L}: {g.err.median():.2f}, {np.mean(g.err > 3):.3f}; |z err| >= 2: {np.mean(np.abs(g.err_z) >= 2):.3f}')
g = D[(D.side == 'A') & (D.direct_ncc >= 0.6)]
print(f'  L ~300 (overlap): {g.chain_err.median():.2f}, {np.mean(g.chain_err > 3):.3f}; |z err| >= 2: {np.mean(np.abs(g.chain_err_z) >= 2):.3f}')


# ---------------- classification ----------------
def flags(r):
    """All causes that apply to an unlinked mask (several can)."""
    f = {}
    close = r.nn_direct_xy <= 3 and abs(r.nn_direct_dz) <= 2.5
    if r.side == 'A':
        f['not_found'] = not np.isfinite(r.direct_ncc) or r.direct_ncc < 0.6
        f['drift'] = (not f['not_found']) and (r.chain_err > 3 or abs(r.chain_err_z) >= 2)
    else:
        f['not_found'] = False
        f['drift'] = close and r.nn_direct_chain_err > 3
    f['partner_close'] = close
    f['competition'] = r.best_iou >= 0.3                     # (j) its best partner went to another mask
    f['split_merge'] = r.n_partners_iou01 >= 2 or r.get('partner_n_iou01', 0) >= 2 or (close and r.nn_direct_linked)
    f["small"] = r["size"] < small_cut
    f['no_mask_other'] = not close
    f['blob_other'] = np.isfinite(r.get('blob_other', np.nan)) and r.blob_other >= 1.2
    f['dim_other'] = np.isfinite(r.get('bright_other_pct', np.nan)) and r.bright_other_pct <= 0.1
    f['dim_own'] = r.bright_own_pct <= 0.1 if np.isfinite(r.get('bright_own_pct', np.nan)) else False
    f['twitch_z'] = bool(r.get('twitch', False)) or r.get('zjump', 0) >= 1
    return f


def primary(f):
    if f['not_found']:
        return 'neuron not found in the other reference (NCC < 0.6)'
    if f['drift']:
        return 'motion error: propagated mask > 3 px (or 2 planes) from the neuron'
    if f['partner_close'] and f['split_merge']:
        return 'split / merge (partner overlaps 2 masks)'
    if f['competition']:
        return 'Hungarian competition (IoU >= 0.3, partner taken)'
    if f['partner_close']:
        return 'partner within 3 px but IoU < 0.3 (shape / size / z)'
    if f['blob_other'] and not f['dim_other']:
        return 'not segmented in the other segment, neuron visible there'
    if f['dim_other'] or not f['blob_other']:
        return 'not segmented in the other segment, neuron dim / absent there (activity)'
    return 'other'


small_cut = D["size"].quantile(0.25)
U = D[~D.linked].copy()
FL = pd.DataFrame([flags(r) for _, r in U.iterrows()], index=U.index)
U = pd.concat([U, FL], axis=1)
U['cause'] = [primary(FL.loc[i]) for i in U.index]
U.to_csv(HERE / f'link_{tag}_unlinked.csv', index=False)
print('\nunlinked masks per primary cause (A = previous segment, B = next), per boundary')
tab = U.groupby(['cause', 'side']).size().unstack(fill_value=0)
tab['total'] = tab.sum(1)
print(tab.to_string())
print('per boundary:', U.groupby('boundary').size().to_dict(), ' masks per boundary:', D.groupby('boundary').size().to_dict())
print('\nflag frequency among unlinked (co-occurring causes):')
print(FL.mean().round(2).to_string())
print('  flag pairs (count): ', {f'{a}+{b}': int((FL[a] & FL[b]).sum()) for i, a in enumerate(FL.columns) for b in FL.columns[i + 1:]
                                if (FL[a] & FL[b]).sum() >= 3})
# rates vs size, end-of-segment placement (A), brightness
Dl = D.copy()
Dl['size_q'] = pd.qcut(Dl['size'], 4, labels=False)
print('\nunlinked rate by size quartile:', Dl.groupby('size_q').linked.apply(lambda x: round(1 - x.mean(), 3)).to_dict(),
      ' size cuts', Dl['size'].quantile([.25, .5, .75]).round(0).tolist())
A_ = D[D.side == 'A'].copy()
A_['plc'] = pd.cut(A_.ratio_overlap, [-np.inf, 1.0, 1.2, 1.5, 2, np.inf])
print('A unlinked rate by placement ratio in the overlap (end of segment):',
      A_.groupby('plc', observed=True).linked.agg(lambda x: f'{1 - x.mean():.2f} (n {len(x)})').to_dict())
A_['chq'] = pd.cut(A_.chain_err, [-np.inf, 1.5, 3, 6, np.inf])
print('A unlinked rate by chained error:', A_.groupby('chq', observed=True).linked.agg(lambda x: f'{1 - x.mean():.2f} (n {len(x)})').to_dict())
A_['brq'] = pd.cut(A_.bright_own_pct, [0, .1, .25, .5, 1.0])
print('A unlinked rate by brightness pct in own ref:', A_.groupby('brq', observed=True).linked.agg(lambda x: f'{1 - x.mean():.2f} (n {len(x)})').to_dict())
for side in 'AB':
    g = D[D.side == side]
    print(f'{side}: bright_other_pct median linked {g[g.linked].bright_other_pct.median():.2f}, unlinked {g[~g.linked].bright_other_pct.median():.2f}; '
          f'blob_other >= 1.2 linked {np.mean(g[g.linked].blob_other >= 1.2):.2f}, unlinked {np.mean(g[~g.linked].blob_other >= 1.2):.2f}')
print('split/merge in overlap (IoU >= 0.1): A masks with >= 2 B partners', int(((D.side == 'A') & (D.n_partners_iou01 >= 2)).sum()),
      ', B masks with >= 2 A partners', int(((D.side == 'B') & (D.n_partners_iou01 >= 2)).sum()))
print('\nnon-rigidity of the direct (reference-to-reference) displacement, per boundary: median px (fraction <= 2 px)')
for k, g in RG.groupby('boundary'):
    f = lambda c: f'{g[c].median():.2f} ({np.mean(g[c] <= 2):.2f})'
    print(f'  {k}: n {len(g)}, |disp| {g.disp.median():.1f}; global transl {f("res_global")}, local transl 30px {f("res_local_transl")}, local affine 50px {f("res_local_affine")}, chained {f("res_chained")}; dz direct != 0: {np.mean(g.dz_direct != 0):.2f}')

# ---------------- alternative links ----------------
from scipy.optimize import linear_sum_assignment


def hungarian(PA, PB, maxd):
    d = np.sqrt((((PA[:, None] - PB[None]) * np.array([2, 1, 1])) ** 2).sum(-1))
    d = np.where(np.isfinite(d), d, 1e6)
    r_, c_ = linear_sum_assignment(d)
    ok = d[r_, c_] <= maxd
    return list(zip(r_[ok], c_[ok]))


print('\nlinks: IoU (as run) vs Hungarian on centroid distance (xy px, z planes x 2). "valid" = the B mask is within 3 px '
      '(and 2.5 planes) of where the A neuron is found by direct matching of the references')
for fd in fig_data:
    k = fd['k']
    la_ = list(fd['posA'])
    lb_ = list(fd['posB'])
    PA = np.array([fd['posA'][l] for l in la_])
    PD = np.array([fd['pdir'][l] for l in la_])
    PBb = np.array([fd['posB'][l] for l in lb_])
    ib_ = {l: j for j, l in enumerate(lb_)}
    ia_ = {l: j for j, l in enumerate(la_)}

    def valid(i, j):
        q = PD[i]
        return np.isfinite(q[0]) and np.linalg.norm(PBb[j, 1:] - q[1:]) <= 3 and abs(PBb[j, 0] - q[0]) <= 2.5
    iou_pairs = [(ia_[a], ib_[b]) for a, b in fd['links'].items()]
    out = [f'IoU {len(iou_pairs)} (valid {sum(valid(i, j) for i, j in iou_pairs)})']
    for name, P, maxd in (('chained centroids <= 4', PA, 4), ('chained centroids <= 6', PA, 6),
                          ('direct match <= 3', PD, 3), ('direct match <= 4', PD, 4)):
        pr = hungarian(P, PBb, maxd)
        new = [(i, j) for i, j in pr if fd['links'].get(la_[i]) != lb_[j]]
        out.append(f'{name}: {len(pr)} (valid {sum(valid(i, j) for i, j in pr)}; not in IoU links {len(new)}, of them valid {sum(valid(i, j) for i, j in new)})')
    # local affine from neighbours' direct displacement applied to the chained position (locally rigid link model)
    print(f'  boundary {k}: ' + '; '.join(out))
    fd['n_masks'] = (len(la_), len(lb_))

# ---------------- data for figures (link_figures.py) ----------------
import pickle
for fd in fig_data:
    fd['mip_ov'] = fd.pop('vol_ov').max(0)
    fd['refB'] = fd['refB'].max(0)
pickle.dump(dict(fig_data=fig_data, U=U, D=D, RG=RG), open(HERE / f'link_{tag}_figdata.pkl', 'wb'))
