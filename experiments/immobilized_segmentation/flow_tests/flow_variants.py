"""Offline prototype of flow variants for one run (z max projections, xy only; slabs and z ignored):
  V0  w5 chain      current: 5-volume window means, Farneback between consecutive windows, chained from the middle
  V1  w5 chain+ref  V0, then per window a residual flow directly against the reference window (non-adjacent
                    match; 2 pyramid levels: small corrections only), composed with the chain
  V2  w1 chain(+ref), V3 w2 chain(+ref): shorter windows (higher temporal resolution)
Per volume: its field (linear between window centres), the jump-corrected MIP warped into the reference; DoG NCC
against the reference window per 64 px tile with signal. Reports per variant: median NCC over volume-tiles, mean of
the worst 10% of tiles (per tile median over time), fraction of volume-tiles < 0.5; and the sharpness of the
corrected mean (DoG std / signal, relative to V0) per tile.
    python -I flow_variants.py PROJECT RUN [VARIANTS]"""
import sys, os, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
sys.path.insert(1, str(Path(__file__).parent))
import wbfm.utils.segmentation.util.utils_reference_segmentation_flow as F
from wbfm.utils.segmentation.util.utils_reference_segmentation import global_offsets_per_volume, apply_global_offsets
from blend_test import red_of
from scipy import ndimage
import cv2
cv2.setNumThreads(4)
P = Path(sys.argv[1]); k = int(sys.argv[2])
VARIANTS = (sys.argv[3] if len(sys.argv) > 3 else 'w5,w5r,w2,w2r,w1,w1r').split(',')
s = np.load(P / '1-segmentation/reference_segmentation/segments.npz')
a, b = int(s['bounds'][k][2]), int(s['bounds'][k][3])
OUT = Path(__file__).parent / 'flow_variants'
cache = OUT / 'cache' / f'{P.name[:40]}_{a}_{b}.npy'
if cache.exists():
    mips = np.load(cache)
else:
    red = red_of(P); t0 = time.time()
    mips = np.stack([np.asarray(red[t]).max(0) for t in range(a, b)]).astype(np.float32)
    np.save(cache, mips); print('read MIPs %.0f s' % (time.time() - t0), flush=True)
offsets = global_offsets_per_volume(mips)
mc = apply_global_offsets(mips, offsets) if np.any(offsets != 0) else mips
n_t = len(mc); grid = F._grid(mc.shape[1:])
REF_PARAMS = dict(levels=2)


def tree_chain(inputs, anc, fl):
    """(c) non-adjacent matching: chain along a minimum spanning tree of the windows (edge weight 1 - NCC of the
    4x downsampled flow inputs), from the anchor, instead of along time; a twitch window then hangs off the tree
    instead of carrying its error into every later window."""
    from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order
    small = np.stack([cv2.resize(x, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA).astype(np.float32).ravel() for x in inputs])
    small -= small.mean(1, keepdims=True); small /= np.linalg.norm(small, axis=1, keepdims=True) + 1e-9
    W = 1.0001 - small @ small.T
    np.fill_diagonal(W, 0)
    T = minimum_spanning_tree(W)
    T = T + T.T
    order, parent = breadth_first_order(T, anc, directed=False)
    for k in order[1:]:
        p = parent[k]
        fl[k] = F.compose_flows(fl[p], F.farneback(inputs[p], inputs[k]), grid)
    span = np.abs(np.array([k - parent[k] for k in order[1:]]))
    print('  tree: edges spanning >1 window', int((span > 1).sum()), 'of', len(span), 'max span', int(span.max()), flush=True)


def flows_for(window, refine, tree=False):
    wm, starts = F.window_means(mc, window)
    anc = F.anchor_window(len(starts), 'middle')
    inputs = [F.flow_input(w) for w in wm]
    fl = np.zeros((len(starts), 2) + wm.shape[1:], np.float32)
    if tree:
        tree_chain(inputs, anc, fl)
    else:
        F._chain(inputs, None, grid, anc, out=fl)
    if refine:
        # reference: the 5-volume mean at the run middle (as V0's anchor window), so all variants share it
        ref_in = REF_IN
        for i in range(len(starts)):
            warped = F.warp2d(wm[i], fl[i], grid=grid)
            r = F.farneback(ref_in, F.flow_input(warped), REF_PARAMS)
            fl[i] = F.compose_flows(r, fl[i], grid)
    return fl, starts


def per_volume_refine(fl, starts, w, params):
    """every single volume, warped with its (interpolated) field, matched directly to the reference (levels 2)"""
    out = np.zeros((n_t, 2) + mc.shape[1:], np.float32)
    for t in range(n_t):
        f = F.volume_flow(fl, starts, w, t)
        warped = F.warp2d(F.flow_input(mc[t]), f, grid=grid).astype(np.uint8)
        out[t] = F.compose_flows(F.farneback(REF_IN, warped, dict(params, levels=2)), f, grid)
    return out, np.arange(n_t)


def adaptive_flows(thr, refine_params=None):
    """(a) adaptive time resolution: w5 tree chain first; windows whose field differs from a neighbouring window's
    by more than thr px (95th percentile over the signal) are split into single volumes; then tree + refine on the
    mixed nodes, expanded to per-volume fields by linear interpolation between node centres."""
    wm, starts = F.window_means(mc, 5)
    anc = F.anchor_window(len(starts), 'middle')
    inputs = [F.flow_input(w) for w in wm]
    fl = np.zeros((len(starts), 2) + wm.shape[1:], np.float32)
    F._tree_chain(inputs, None, grid, anc, out=fl)
    sigmask = REF > np.percentile(REF, 70)
    step = np.array([np.percentile(np.linalg.norm(fl[k + 1] - fl[k], axis=0)[sigmask], 95) for k in range(len(fl) - 1)])
    moving = np.zeros(len(starts), bool)
    moving[:-1] |= step > thr; moving[1:] |= step > thr
    nodes = []
    for k, a in enumerate(starts):
        b = min(a + 5, n_t)
        nodes += [(t, t + 1) for t in range(a, b)] if moving[k] else [(a, b)]
    nin = [F.flow_input(mc[a:b].mean(0)) for a, b in nodes]
    # anchor: the node containing the middle of the anchor window
    mid = starts[anc] + 2
    na = [i for i, (a, b) in enumerate(nodes) if a <= mid < b][0]
    nf = np.zeros((len(nodes), 2) + wm.shape[1:], np.float32)
    F._tree_chain(nin, None, grid, na, out=nf)
    # refine against the w5 anchor window (REF_IN), as the other variants
    for i in range(len(nodes)):
        warped = F.warp2d(nin[i], nf[i], grid=grid).astype(np.uint8)
        nf[i] = F.compose_flows(F.farneback(REF_IN, warped, dict(refine_params or {}, levels=2)), nf[i], grid)
    cen = np.array([(a + b - 1) / 2 for a, b in nodes])
    out = np.zeros((n_t, 2) + wm.shape[1:], np.float32)
    for t in range(n_t):
        j = int(np.searchsorted(cen, t))
        if j == 0: out[t] = nf[0]
        elif j >= len(cen): out[t] = nf[-1]
        else:
            w = (t - cen[j - 1]) / (cen[j] - cen[j - 1]); out[t] = (1 - w) * nf[j - 1] + w * nf[j]
    print(f'  adaptive thr {thr}: {int(moving.sum())} of {len(starts)} windows split, {len(nodes)} nodes', flush=True)
    return out, np.arange(n_t)


def dog(x):
    return ndimage.gaussian_filter(x, 1) - ndimage.gaussian_filter(x, 3)


wm5, st5 = F.window_means(mc, 5); anc5 = F.anchor_window(len(st5), 'middle')
REF = wm5[anc5]; REF_IN = F.flow_input(REF); REF_D = dog(REF)
T = 64
bg = np.percentile(REF, 20)
sig = ndimage.uniform_filter(REF, T)[T // 2::T, T // 2::T] > bg + 0.06 * (np.percentile(REF, 99.5) - bg)
tiles = [(i, j) for i in range(sig.shape[0]) for j in range(sig.shape[1]) if sig[i, j]]
sig32 = ndimage.uniform_filter(REF, 32)[16::32, 16::32] > bg + 0.15 * (np.percentile(REF, 99.5) - bg)
RES_BLOCKS = [(i, j) for i in range(sig32.shape[0]) for j in range(sig32.shape[1]) if sig32[i, j]]


def ncc_tiles(img_d):
    out = []
    for i, j in tiles:
        sl = (slice(i * T, (i + 1) * T), slice(j * T, (j + 1) * T))
        x, y = img_d[sl].ravel(), REF_D[sl].ravel()
        x = x - x.mean(); y = y - y.mean()
        out.append(float((x * y).sum() / max(np.sqrt((x * x).sum() * (y * y).sum()), 1e-9)))
    return out


rows, means = [], {}
for v in VARIANTS:
    t0 = time.time()
    if v.startswith('ad'):
        # ad<thr>[w<winsize>][pv]: adaptive; refine window size; per-volume refine after
        import re
        mm = re.match(r'ad([0-9.]+?)(?:w(\d+))?(pv(?:w(\d+))?)?$', v)
        rp = dict(winsize=int(mm.group(2)), poly_n=5, poly_sigma=1.1) if mm.group(2) else None
        w = 1; fl, starts = adaptive_flows(float(mm.group(1)), rp)
        if mm.group(3):
            pp = dict(winsize=int(mm.group(4)), poly_n=5, poly_sigma=1.1) if mm.group(4) else {}
            fl, starts = per_volume_refine(fl, starts, 1, pp)
    else:
        w = int(v[1:].rstrip('rm')); refine = v.endswith('r'); tree = 'm' in v
        fl, starts = flows_for(w, refine, tree)
    tf = time.time() - t0
    N = np.zeros((n_t, len(tiles))); acc = np.zeros_like(REF)
    for t in range(n_t):
        f = F.volume_flow(fl, starts, w, t)
        wv = F.warp2d(mc[t], f, grid=grid); acc += wv
        N[t] = ncc_tiles(dog(wv))
    means[v] = acc / n_t
    # residual shift per 32 px block (with signal) and volume: warped single volume vs reference, phase correlation
    from skimage.registration import phase_cross_correlation
    res = []
    for t in range(0, n_t, 3):
        wv = F.warp2d(mc[t], F.volume_flow(fl, starts, w, t), grid=grid)
        for i, j in RES_BLOCKS:
            sl = (slice(i * 32, (i + 1) * 32), slice(j * 32, (j + 1) * 32))
            sh, _, _ = phase_cross_correlation(REF[sl], wv[sl], upsample_factor=10, normalization=None)
            res.append(np.hypot(*sh))
    res = np.array(res)
    per_tile = np.median(N, 0)
    worst = np.sort(per_tile)[:max(1, len(tiles) // 10)].mean()
    rows.append(dict(project=P.name[11:42], run=k, variant=v, time_s=round(tf, 1), ncc_med=round(float(np.median(N)), 3),
                     worst10_tiles=round(float(worst), 3), frac_lt05=round(float((N < .5).mean()), 3),
                     ncc_p10_vol=round(float(np.percentile(N, 10)), 3),
                     resid_med=round(float(np.median(res)), 3), resid_p90=round(float(np.percentile(res, 90)), 3)))
    print(rows[-1], flush=True)
    np.save(OUT / f'ncc_{P.name[:30]}_{k}_{v}.npy', N)
# sharpness of the corrected means relative to w5
def sharp(m):
    d = dog(m); return np.array([d[i * T:(i + 1) * T, j * T:(j + 1) * T].std() / max(m[i * T:(i + 1) * T, j * T:(j + 1) * T].mean() - bg, 1e-6) for i, j in tiles])
s0 = sharp(means[VARIANTS[0]])
for r in rows:
    q = sharp(means[r['variant']]) / s0
    r['sharp_vs_first_med'] = round(float(np.median(q)), 3); r['sharp_vs_first_worst10'] = round(float(np.sort(q)[:max(1, len(q) // 10)].mean()), 3)
D = pd.DataFrame(rows); print(D.to_string(index=False))
f = OUT / 'summary.csv'; D.to_csv(f, mode='a', header=not f.exists(), index=False)
np.savez_compressed(OUT / f'means_{P.name[:30]}_{k}.npz', **means, ref=REF, tiles=np.array(tiles))
