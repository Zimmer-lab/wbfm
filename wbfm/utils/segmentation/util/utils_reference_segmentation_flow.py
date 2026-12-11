"""
Dense optical-flow motion model for the reference segmentation (run_reference_segmentation, motion_model='flow').

The tile model (track_tiles) moves 128 px tiles rigidly; where the head ganglion bends and compresses (~100-150 px
across), a rigid tile cannot follow and the tracker drifts. Here the xy motion is a dense field instead:

    1. Window means (`window` volumes) of the z max projections, after the per-volume removal of whole-field jumps
       (global_offsets_per_volume), are blurred and scaled to uint8 with the intensity percentiles of each window
       (bleaching), and the Farneback optical flow between consecutive windows is chained into the motion of every
       window relative to the first one (chained_window_flows):
           F_0->k(r) = F_0->k-1(r) + F_k-1->k(r + F_0->k-1(r)).
       Chaining keeps every step small (the direct flow from the first window to a late one fails once the shape
       has changed a lot).
    2. Per volume, the field is interpolated linearly in time between window centres (volume_flow), plus the volume's
       whole-field jump offset.
    3. Per-volume quality per tile (flow_volume_quality): the single volume and its window mean, both warped into the
       reference frame, are compared per tile (NCC of the DoG images, and the residual shift by phase correlation),
       which gives the same twitch flags and reference-building weights as refine_per_volume of the tile model.
    4. The z motion stays the per-tile z model (track_tiles_z), fed with the flow sampled at the tile centres.
    5. The reference is built by warping every volume with its field (xy) and the tile z field (dense, interpolated),
       weighted per pixel by the tiles that pass the quality threshold (build_registered_reference_flow).
    6. Mask shifts per window: the flow averaged over the mask's xy footprint; quality = NCC of a patch around the
       mask between the warped window mean and the reference MIP (mask_shifts_from_flow), optionally refined by a
       small search in the warped frame.

Shift convention as in utils_reference_segmentation: a field F (2, y, x) with volume(r + F(r)) ~ reference(r).

The "Why" notes cite experiment scripts as flow_tests/...: these are in the git history under
experiments/immobilized_segmentation/ (commit ea3edca3, removed again in the next commit).
"""
import logging
from functools import lru_cache
from typing import Optional, Tuple

import numpy as np
from scipy import ndimage

from wbfm.utils.external.utils_zarr import ZarrVideoSource, zarr_reader_folder_or_zipstore
from wbfm.utils.segmentation.util.utils_reference_segmentation import frame_neighbourhood, window_centers

# Farneback parameters (cv2.calcOpticalFlowFarneback: pyr_scale, levels, winsize, iterations, poly_n, poly_sigma),
# chosen on emccd worm1 / worm12 (2026-12-04): larger windows were worse in the deforming head
FARNEBACK_PARAMS = dict(pyr_scale=0.5, levels=5, winsize=9, iterations=5, poly_n=7, poly_sigma=1.5)


class cv2_threads:
    """Limit OpenCV's own thread pool (it otherwise uses every core, also inside each worker process)."""
    def __init__(self, n: int):
        self.n = n

    def __enter__(self):
        import cv2
        self.prev = cv2.getNumThreads()
        cv2.setNumThreads(int(self.n))

    def __exit__(self, *exc):
        import cv2
        cv2.setNumThreads(self.prev)


def _grid(shape_yx):
    ny, nx = shape_yx
    gy, gx = np.meshgrid(np.arange(ny, dtype=np.float32), np.arange(nx, dtype=np.float32), indexing='ij')
    return gy, gx


def warp2d(img: np.ndarray, flow: np.ndarray, cval: Optional[float] = None, grid=None) -> np.ndarray:
    """img(r + flow(r)) for a field flow (2, y, x) (bilinear); outside the image: cval (default: the image median)."""
    import cv2
    gy, gx = _grid(img.shape) if grid is None else grid
    cval = float(np.median(img)) if cval is None else float(cval)
    return cv2.remap(np.ascontiguousarray(img, dtype=np.float32), gx + flow[1], gy + flow[0], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=cval)


def compose_flows(prev: np.ndarray, step: np.ndarray, grid=None) -> np.ndarray:
    """F(r) = prev(r) + step(r + prev(r)): first prev (reference -> a), then step (a -> b)."""
    import cv2
    gy, gx = _grid(prev.shape[1:]) if grid is None else grid
    map_x, map_y = gx + prev[1], gy + prev[0]
    return prev + np.stack([cv2.remap(np.ascontiguousarray(step[c]), map_x, map_y, cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REPLICATE) for c in range(2)])


def flow_input(img: np.ndarray, sigma: float = 1.0, percentiles=(50, 99.8)) -> np.ndarray:
    """Blurred image scaled by its own percentiles to uint8 (the Farneback input)."""
    import cv2
    a = cv2.GaussianBlur(np.ascontiguousarray(img, dtype=np.float32), (0, 0), sigma)
    lo, hi = np.percentile(a, percentiles)
    return (np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def farneback(a_u8: np.ndarray, b_u8: np.ndarray, params: Optional[dict] = None) -> np.ndarray:
    """Field F (2, y, x) (y, x components) with b(r + F(r)) ~ a(r)."""
    import cv2
    p = dict(FARNEBACK_PARAMS, **(params or {}))
    f = cv2.calcOpticalFlowFarneback(a_u8, b_u8, None, p['pyr_scale'], p['levels'], p['winsize'], p['iterations'],
                                     p['poly_n'], p['poly_sigma'], 0)
    return np.stack([f[..., 1], f[..., 0]]).astype(np.float32)


def window_means(mips: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    starts = np.arange(0, mips.shape[0], window)
    return np.stack([mips[a:a + window].astype(np.float32).mean(0) for a in starts]), starts


def anchor_window(n_w: int, anchor=0) -> int:
    """Index of the anchor window (the reference frame of the chained flows): an index, 'start' (0) or 'middle' (the
    middle window, so that no window is more than about half the run away from the reference)."""
    if anchor == 'start' or anchor is None:
        return 0
    if anchor == 'middle':
        return max(n_w - 1, 0) // 2
    a = int(anchor)
    if not 0 <= a < max(n_w, 1):
        raise ValueError(f"anchor window {a} outside 0..{n_w - 1}")
    return a


def _chain(inputs, params, grid, anchor: int, out=None):
    """Chained flows of a sequence of flow inputs relative to inputs[anchor]: forward after the anchor (step k-1 -> k),
    backward before it (step k+1 -> k), F_a->k(r) = F_a->k-+1(r) + step(r + F_a->k-+1(r))."""
    n = len(inputs)
    if out is None:
        out = np.zeros((n, 2) + inputs[0].shape, dtype=np.float32)
    chain = np.zeros((2,) + inputs[0].shape, np.float32)
    for k in range(anchor + 1, n):
        chain = compose_flows(chain, farneback(inputs[k - 1], inputs[k], params), grid)
        out[k] = chain
    chain = np.zeros((2,) + inputs[0].shape, np.float32)
    for k in range(anchor - 1, -1, -1):
        chain = compose_flows(chain, farneback(inputs[k + 1], inputs[k], params), grid)
        out[k] = chain
    return out


def window_tree(inputs, anchor: int, scale: float = 0.25):
    """
    Order in which to chain the windows when not along time: a minimum spanning tree of the windows, edge weight
    1 - NCC of the (downsampled) flow inputs, all pairs, rooted at the anchor. Returns (order, parent): the windows in
    breadth-first order from the anchor and each window's parent (-9999 for the anchor). Like tracklets cut where the
    match to the neighbour in time is poor and re-attached by a time-independent match: a twitch window hangs off the
    tree instead of passing its error on to every later window, and a window after it links to the most similar
    window, wherever that is in the run.
    """
    import cv2
    from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order
    small = np.stack([cv2.resize(x, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
                      for x in inputs])
    small -= small.mean(1, keepdims=True)
    small /= np.linalg.norm(small, axis=1, keepdims=True) + 1e-9
    w = 1.0001 - small @ small.T     # > 0, so that every pair is an edge
    np.fill_diagonal(w, 0)
    tree = minimum_spanning_tree(w)
    order, parent = breadth_first_order(tree + tree.T, int(anchor), directed=False)
    return order, parent


def _tree_chain(inputs, params, grid, anchor: int, out=None, tree=None):
    """Chained flows relative to inputs[anchor] along window_tree (instead of along time):
    F_a->k(r) = F_a->p(r) + step_p->k(r + F_a->p(r)) for the parent p of k."""
    n = len(inputs)
    if out is None:
        out = np.zeros((n, 2) + inputs[0].shape, dtype=np.float32)
    order, parent = window_tree(inputs, anchor) if tree is None else tree
    out[anchor] = 0
    for k in order[1:]:
        p = parent[k]
        out[k] = compose_flows(np.asarray(out[p], dtype=np.float32), farneback(inputs[p], inputs[k], params), grid)
    return out


# pyramid levels of the direct match to the reference (refine_to_anchor): only the small residual of the chain
REFINE_LEVELS = 2


def refine_to_anchor(inputs, flows, anchor: int, grid, params: Optional[dict] = None):
    """
    Direct (time-independent) match of every window to the anchor window, after the chain: the window warped with its
    chained field is matched to the anchor with a coarse-limited Farneback (REFINE_LEVELS pyramid levels), and the
    residual is composed with the chained field. Removes what the chain accumulated (2026-12-05, flow_variants.py).
    """
    p = dict(params or {}, levels=REFINE_LEVELS)
    ref = inputs[anchor]
    for k in range(len(inputs)):
        if k == anchor:
            continue
        f = np.asarray(flows[k], dtype=np.float32)
        warped = warp2d(inputs[k], f, grid=grid).astype(np.uint8)
        flows[k] = compose_flows(farneback(ref, warped, p), f, grid)
    return flows


def adaptive_nodes(mips: np.ndarray, max_step: float = 2.0, block: int = 5, sigma: float = 1.0,
                   params: Optional[dict] = None, anchor='middle', signal_percentile: float = 70) -> list:
    """
    Time resolution adapted to the motion: the flow nodes (volume ranges [a, b) whose mean is one flow input). A first
    pass chains block-volume window means along window_tree; a block whose field differs from a neighbouring block's
    by more than max_step px (95th percentile over the pixels with signal) is split into single volumes, the others
    stay one node. The block holding the anchor volume (the middle volume with anchor 'middle', else volume 0) is
    always split, so that the anchor is a single volume (the reference frame of the per-volume fields).
    Why (2026-12-05, flow_tests/flow_variants.py): with max_step 2 px, L24 worm6 tail runs and L21 worm10 run 1 were
    as well registered as with single volumes everywhere (10th percentile of volume-tile NCC 0.97) with 50-60% of
    the nodes, and a calm worm13 run was not split at all.
    """
    wm, starts = window_means(mips, block)
    n_t = mips.shape[0]
    a = anchor_window(len(starts), anchor)
    inputs = [flow_input(w, sigma) for w in wm]
    fl = _tree_chain(inputs, params, _grid(wm.shape[1:]), a)
    ref = wm[a]
    sig = ref > np.percentile(ref, signal_percentile)
    step = np.array([np.percentile(np.linalg.norm(fl[k + 1] - fl[k], axis=0)[sig], 95)
                     if sig.any() else 0. for k in range(len(fl) - 1)])
    split = np.zeros(len(starts), bool)
    split[:-1] |= step > max_step
    split[1:] |= step > max_step
    t_anchor = (n_t - 1) // 2 if anchor == 'middle' else 0
    split[int(np.searchsorted(starts, t_anchor, side='right')) - 1] = True
    nodes = []
    for k, s in enumerate(starts):
        e = min(s + block, n_t)
        nodes += [(t, t + 1) for t in range(s, e)] if split[k] else [(int(s), int(e))]
    logging.info(f"Adaptive flow nodes: {int(split.sum())} of {len(starts)} blocks of {block} volumes split "
                 f"(field step > {max_step} px), {len(nodes)} nodes for {n_t} volumes")
    return nodes


def anchor_node(nodes, n_t: int, anchor='middle') -> int:
    t = (n_t - 1) // 2 if anchor == 'middle' else 0
    return [i for i, (a, b) in enumerate(nodes) if a <= t < b][0]


def expand_node_flows(node_flows: np.ndarray, nodes, n_t: int, dtype=np.float32) -> np.ndarray:
    """Per-volume fields (n_t, ...) from fields at the node centres: linear interpolation in time between the
    centres (constant before the first / after the last)."""
    cen = np.array([(a + b - 1) / 2 for a, b in nodes])
    out = np.empty((n_t,) + node_flows.shape[1:], dtype=dtype)
    for t in range(n_t):
        j = int(np.searchsorted(cen, t))
        if j == 0:
            out[t] = node_flows[0]
        elif j >= len(cen):
            out[t] = node_flows[-1]
        else:
            w = (t - cen[j - 1]) / (cen[j] - cen[j - 1])
            out[t] = (1 - w) * node_flows[j - 1].astype(np.float32) + w * node_flows[j].astype(np.float32)
    return out


def node_means(x: np.ndarray, nodes) -> np.ndarray:
    """Means of x (n_t, ...) over every node's volumes."""
    return np.stack([x[a:b].astype(np.float32).mean(0) for a, b in nodes])


def chained_window_flows(mips: np.ndarray, window: int = 5, sigma: float = 1.0, params: Optional[dict] = None,
                         anchor=0, chain: str = 'time', refine: bool = False):
    """
    Motion of every window relative to the anchor window (default the first one; see anchor_window), by chaining the
    flow between window means. mips: (n_t, y, x), already without whole-field jumps. Returns window_flows
    (n_w, 2, y, x) (y, x components), window_starts. Used with fixed windows (flow_adaptive_step null).
    chain: 'time' (consecutive windows; about half the flow time of 'tree' + refine) or 'tree' (window_tree);
    refine: then match every window directly to the anchor (refine_to_anchor).
    """
    wm, starts = window_means(mips, window)
    grid = _grid(wm.shape[1:])
    a = anchor_window(len(starts), anchor)
    flows = np.zeros((len(starts), 2) + wm.shape[1:], dtype=np.float32)
    inputs = [flow_input(w, sigma) for w in wm]
    if chain == 'tree':
        _tree_chain(inputs, params, grid, a, out=flows)
    elif chain == 'time':
        _chain(inputs, params, grid, a, out=flows)
    else:
        raise ValueError(f"Unknown chain {chain!r}; expected 'time' or 'tree'")
    if refine:
        refine_to_anchor(inputs, flows, a, grid, params)
    return flows, starts


def volume_flow(window_flows: np.ndarray, window_starts: np.ndarray, window: int, t: int,
                n_t: Optional[int] = None) -> np.ndarray:
    """Field of volume t (relative to the window-flow frame, i.e. without its whole-field jump offset): linear
    interpolation in time between the window centres (constant before the first / after the last centre).
    Pass the run length n_t if the final window is shorter than window."""
    wc = window_centers(window_starts, window, n_t)
    if t <= wc[0]:
        return window_flows[0]
    if t >= wc[-1]:
        return window_flows[-1]
    k = int(np.searchsorted(wc, t, side='right')) - 1
    a = (t - wc[k]) / (wc[k + 1] - wc[k])
    return (1 - a) * window_flows[k] + a * window_flows[k + 1]


def sample_flow(flow: np.ndarray, points_yx: np.ndarray) -> np.ndarray:
    """Field values (n_points, 2) at points (bilinear, clamped to the image)."""
    pts = np.asarray(points_yx, dtype=np.float64).reshape(-1, 2)
    return np.stack([ndimage.map_coordinates(flow[c], pts.T, order=1, mode='nearest') for c in range(2)], -1)


def tile_shifts_from_flow(window_flows: np.ndarray, window_starts: np.ndarray, window: int, n_t: int,
                          centers: np.ndarray, offsets: Optional[np.ndarray] = None):
    """
    Per-window and per-volume shifts of the tile centres (n_w, n_tiles, 2) and (n_t, n_tiles, 2), from the flow
    (per volume with the whole-field jump offsets, if given): what the tile model would have given, for the per-tile z
    model and the diagnostics.
    """
    ws = np.stack([sample_flow(f, centers) for f in window_flows]).astype(np.float32)
    wc = window_centers(window_starts, window, n_t)
    tt = np.arange(n_t)
    vs = np.stack([np.stack([np.interp(tt, wc, ws[:, j, c]) for c in range(2)], -1) for j in range(len(centers))], 1)
    if offsets is not None:
        vs = vs + offsets[:, None, :]
    return ws, vs.astype(np.float32)


def flow_volume_quality(mips: np.ndarray, window_flows: np.ndarray, window_starts: np.ndarray, window: int, grid,
                        active: np.ndarray, max_residual: float = 12.0, upsample: int = 2, neighbourhood: int = 5):
    """
    Per volume and tile: NCC between the volume's DoG MIP and its window mean's, both warped into the reference frame
    (the volume with its interpolated field, the window mean with the window field), and the residual shift between
    the two (phase correlation): a twitch (fast motion in a single volume) shows up as low quality or a large
    residual. mips: jump-corrected (as for chained_window_flows).
    With a single volume in the window (including a short last window), the window mean would be the volume itself.
    Compare it with the mean of the `neighbourhood` volumes around it, each warped with its own field
    (the volume included, as in a window of that size).
    Returns quality (n_t, n_tiles), residual (n_t, n_tiles, 2), NaN for inactive tiles.
    """
    from wbfm.utils.segmentation.util.utils_reference_segmentation import dog2d, _ncc, _residual_shift
    n_t = mips.shape[0]
    tiles = grid.tiles
    quality = np.full((n_t, len(tiles)), np.nan, dtype=np.float32)
    resid = np.full((n_t, len(tiles), 2), np.nan, dtype=np.float32)
    g = _grid(mips.shape[1:])
    act = np.flatnonzero(active)

    def compare(t, wm, d):
        for j in act:
            y0, y1, x0, x1 = tiles[j]
            ref, cur = wm[y0:y1, x0:x1], d[y0:y1, x0:x1]
            r = _residual_shift(ref, cur, upsample)
            resid[t, j] = r if np.max(np.abs(r)) <= max_residual else 0
            quality[t, j] = _ncc(ref, cur, np.ones(ref.shape, dtype=bool))

    @lru_cache(maxsize=2 * (int(neighbourhood) // 2) + 1)
    def registered(t):
        f = volume_flow(window_flows, window_starts, window, t, n_t)
        return dog2d(warp2d(mips[t], f, grid=g))

    for k, a in enumerate(window_starts):
        if min(window, n_t - a) == 1 and neighbourhood > 1:
            near = frame_neighbourhood(a, n_t, neighbourhood)
            compare(a, np.mean([registered(s) for s in near], axis=0), registered(a))
            continue
        wm = dog2d(warp2d(mips[a:a + window].astype(np.float32).mean(0), window_flows[k], grid=g))
        for t in range(a, min(a + window, n_t)):
            compare(t, wm, dog2d(warp2d(mips[t], volume_flow(window_flows, window_starts, window, t, n_t), grid=g)))
    return quality, resid


def register_flow_mips(mips):
    """The stage offsets and registered MIPs used for both tile selection and flow."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation import apply_global_offsets, global_offsets_per_volume
    offsets = global_offsets_per_volume(mips)
    return offsets, apply_global_offsets(mips, offsets) if np.any(offsets) else mips


def estimate_flow_motion(mips: np.ndarray, grid, active: np.ndarray, window: int = 5, sigma: float = 1.0,
                         params: Optional[dict] = None, n_threads: int = 8, anchor=0, chain: str = 'time',
                         refine: bool = False, adaptive_step: Optional[float] = None, registered=None):
    """
    The flow counterpart of estimate_tile_motion: whole-field jumps removed per volume (global_offsets_per_volume),
    chained window flows on the jump-corrected MIPs, and per tile (at the tile centres) the window and per-volume
    shifts and the per-volume quality / residual (flow_volume_quality), so that the z model, twitch flags and
    reference weights of the tile pipeline work unchanged.

    Returns window_shifts (n_w, n_tiles, 2), window_quality (n_w, n_tiles; mean per-volume quality of the window),
    window_starts, per-volume shifts (n_t, n_tiles, 2; global offset included), per-volume quality, residual, the global
    offsets (n_t, 2), the jump-corrected MIPs and the window flows (n_w, 2, y, x). n_threads: OpenCV threads.
    anchor: the window whose frame is the reference frame (anchor_window). chain, refine: see chained_window_flows.
    adaptive_step: time resolution adapted to the motion (adaptive_nodes with this max_step, blocks of `window`
    volumes; chain along the tree, refine); the fields are then per volume: window_starts = every volume, and the
    caller must use window 1 from here on. Returns, after the flows, the nodes (None without adaptive_step).
    """
    offsets, mips_c = register_flow_mips(mips) if registered is None else registered
    with cv2_threads(n_threads):
        n_t = mips.shape[0]
        nodes = None
        if adaptive_step:
            nodes = adaptive_nodes(mips_c, adaptive_step, block=window, sigma=sigma, params=params, anchor=anchor)
            inputs = [flow_input(m, sigma) for m in node_means(mips_c, nodes)]
            g = _grid(mips_c.shape[1:])
            a_n = anchor_node(nodes, n_t, anchor)
            nf = _tree_chain(inputs, params, g, a_n)
            refine_to_anchor(inputs, nf, a_n, g, params)
            flows, starts, window = expand_node_flows(nf, nodes, n_t), np.arange(n_t), 1
            del nf
        else:
            flows, starts = chained_window_flows(mips_c, window, sigma=sigma, params=params, anchor=anchor,
                                                 chain=chain, refine=refine)
        ws, vs = tile_shifts_from_flow(flows, starts, window, n_t, grid.centers, offsets)
        vq, vr = flow_volume_quality(mips_c, flows, starts, window, grid, active)
    ws = np.where(active[None, :, None], ws, np.nan).astype(np.float32)
    vs = np.where(active[None, :, None], vs, np.nan).astype(np.float32)
    with np.errstate(invalid='ignore'):
        wq = np.stack([np.nanmean(vq[a:a + window], axis=0) if np.isfinite(vq[a:a + window]).any()
                       else np.full(vq.shape[1], np.nan) for a in starts]).astype(np.float32)
    mag = np.linalg.norm(flows[-1], axis=0)
    mag = np.maximum(mag, np.linalg.norm(flows[0], axis=0))
    logging.info(f"Chained flow over {len(starts)} windows (anchor {anchor_window(len(starts), anchor)}): first / "
                 f"last window median |F| {np.median(mag):.1f} px, "
                 f"max {mag.max():.1f} px; per-volume tile quality median {np.nanmedian(vq):.2f}")
    return ws, wq, starts, vs, vq, vr, offsets, mips_c, flows, nodes


def _window_slice(window_starts, window: int, a: int, b: int, n_t: Optional[int] = None) -> slice:
    """The windows needed to interpolate the flow of volumes a..b-1 (relative to the start of the run)."""
    wc = window_centers(window_starts, window, n_t)
    k0 = max(int(np.searchsorted(wc, a, side='right')) - 1, 0)
    k1 = min(int(np.searchsorted(wc, b - 1, side='left')) + 1, len(wc))
    return slice(k0, max(k1, k0 + 1))


def slab_bounds(nz: int, n_slabs: int) -> list:
    """n_slabs overlapping slabs of planes [(z0, z1), ...] of equal thickness (about 2 nz / (n_slabs + 1)), the first
    starting at plane 0 and the last ending at plane nz."""
    th = max(1, min(nz, int(round(2 * nz / (n_slabs + 1)))))
    return [(int(a), int(a) + th) for a in np.linspace(0, nz - th, n_slabs).round().astype(int)]


def _slab_chunk(args):
    from wbfm.utils.segmentation.util.utils_reference_segmentation import _read_volume
    video_fname, t0, t1, window, slabs, offsets = args
    video = zarr_reader_folder_or_zipstore(video_fname)
    out = []
    for a in range(t0, t1, window):
        acc = None
        n = 0
        for t in range(a, min(a + window, t1)):
            vol, video = _read_volume(video_fname, video, t)
            sm = np.stack([vol[z0:z1].max(0) for z0, z1 in slabs]).astype(np.float32)
            o = offsets[t - t0]
            if np.any(o != 0):
                sm = np.stack([ndimage.shift(p, -np.round(o), order=0, mode='constant', cval=float(np.median(p)))
                               for p in sm])
            acc = sm if acc is None else acc + sm
            n += 1
        out.append(acc / n)
    return t0, np.stack(out)


def slab_window_means(video_fname: ZarrVideoSource, start: int, end: int, window: int, slabs, offsets: Optional[np.ndarray] = None,
                      n_workers: int = 12, chunk: Optional[int] = None) -> np.ndarray:
    """
    Window means (windows of `window` volumes from `start`) of the max projections of each slab of planes, with the
    whole-field jump offsets (n_t, 2) removed per volume as in apply_global_offsets. Returns (n_w, n_slabs, y, x).
    """
    chunk = 5 * window if chunk is None else chunk
    assert chunk % window == 0
    n_t = end - start
    offsets = np.zeros((n_t, 2), np.float32) if offsets is None else offsets
    args = [(video_fname, a, min(a + chunk, end), window, slabs, offsets[a - start:min(a + chunk, end) - start])
            for a in range(start, end, chunk)]
    from wbfm.utils.segmentation.util.utils_reference_segmentation import process_pool
    with process_pool(n_workers, cv2_n_threads=1) as ex:
        res = sorted(ex.map(_slab_chunk, args), key=lambda r: r[0])
    return np.concatenate([r[1] for r in res])


def chained_slab_flows(slab_wm: np.ndarray, sigma: float = 1.0, params: Optional[dict] = None,
                       n_threads: int = 8, anchor=0, chain: str = 'time', refine: bool = False,
                       nodes=None) -> np.ndarray:
    """Chained window flows (as chained_window_flows, relative to the same anchor window) of every slab:
    (n_w, n_slabs, 2, y, x), stored as float16 (the chain itself is accumulated in float32). With chain 'tree' all
    slabs follow one tree, from the max projection over the slabs. nodes (adaptive_nodes; slab_wm then per volume):
    flows of the node means (tree + refine), expanded to every volume."""
    n_w, n_s = slab_wm.shape[:2]
    a = anchor_window(n_w, anchor)
    out = np.zeros((n_w, n_s, 2) + slab_wm.shape[2:], dtype=np.float16)
    grid = _grid(slab_wm.shape[2:])
    if nodes is not None:
        # adaptive: slab_wm per volume; chain the node means along the tree, refine, expand to every volume
        n_t = n_w
        nm = node_means(slab_wm, nodes)
        a_n = anchor_node(nodes, n_t, anchor)
        with cv2_threads(n_threads):
            tree = window_tree([flow_input(nm[k].max(0), sigma) for k in range(len(nodes))], a_n)
            for i in range(n_s):
                inputs = [flow_input(nm[k, i], sigma) for k in range(len(nodes))]
                f = _tree_chain(inputs, params, grid, a_n, tree=tree)
                refine_to_anchor(inputs, f, a_n, grid, params)
                out[:, i] = expand_node_flows(f, nodes, n_t, dtype=np.float16)
        return out
    with cv2_threads(n_threads):
        tree = window_tree([flow_input(slab_wm[k].max(0), sigma) for k in range(n_w)], a) if chain == 'tree' else None
        for i in range(n_s):
            inputs = [flow_input(slab_wm[k, i], sigma) for k in range(n_w)]
            if chain == 'tree':
                f = _tree_chain(inputs, params, grid, a, tree=tree)
            elif chain == 'time':
                f = _chain(inputs, params, grid, a)
            else:
                raise ValueError(f"Unknown chain {chain!r}; expected 'time' or 'tree'")
            if refine:
                refine_to_anchor(inputs, f, a, grid, params)
            out[:, i] = f
    return out


def residual_slab_flows(slab_wm: np.ndarray, base_flows: np.ndarray, anchor=0, nodes=None, sigma: float = 1.0,
                        params: Optional[dict] = None, n_threads: int = 8) -> np.ndarray:
    """
    Slab fields anchored on the common (MIP) field: per window (or adaptive node) and slab, the slab's window mean
    warped with the common field is matched to the anchor window's slab mean (REFINE_LEVELS pyramid levels, only a
    small residual), and the residual is composed with the common field. Unlike independent chains per slab
    (chained_slab_flows), the slabs cannot drift apart, so neurons spanning two slabs are not sheared.
    slab_wm: (n_w, n_slabs, y, x) window means (per volume with nodes); base_flows: the common fields (n_w, 2, y, x),
    same windows (per volume with nodes). Returns (n_w, n_slabs, 2, y, x) float16 (per volume with nodes).
    Why (2026-12-05, flow_tests/slab_check.py, L24 worm6 run 4): in 79 of 300 volumes adjacent slab fields differed by
    > 1 px; there, NCC with the reference slab per 32 px block: own slab field 0.80, the MIP field 0.84, MIP field +
    slab residual 0.89.
    """
    n_w, n_s = slab_wm.shape[:2]
    grid = _grid(slab_wm.shape[2:])
    p = dict(params or {}, levels=REFINE_LEVELS)
    if nodes is not None:
        n_t = n_w
        inputs_all = node_means(slab_wm, nodes)
        centres = [int(round((a + b - 1) / 2)) for a, b in nodes]
        base = np.stack([np.asarray(base_flows[c], dtype=np.float32) for c in centres])
        a_idx = anchor_node(nodes, n_t, anchor)
    else:
        inputs_all, base = slab_wm, base_flows
        a_idx = anchor_window(n_w, anchor)
    out = np.zeros((n_w, n_s, 2) + slab_wm.shape[2:], dtype=np.float16)
    with cv2_threads(n_threads):
        for s in range(n_s):
            tmpl = flow_input(inputs_all[a_idx, s], sigma)
            f = np.zeros((len(inputs_all), 2) + slab_wm.shape[2:], np.float32)
            for i in range(len(inputs_all)):
                b0 = np.asarray(base[i], dtype=np.float32)
                warped = warp2d(flow_input(inputs_all[i, s], sigma), b0, grid=grid).astype(np.uint8)
                f[i] = compose_flows(farneback(tmpl, warped, p), b0, grid)
            out[:, s] = expand_node_flows(f, nodes, n_t, dtype=np.float16) if nodes is not None else f
    return out


def plane_fields(slab_flow: np.ndarray, slabs, nz: int) -> np.ndarray:
    """Per-plane xy field (nz, 2, y, x) from the slab fields (n_slabs, 2, y, x): linear interpolation between the slab
    centres, constant beyond the first / last centre."""
    sf = np.asarray(slab_flow, dtype=np.float32)
    cz = np.array([(z0 + z1 - 1) / 2 for z0, z1 in slabs])
    out = np.empty((nz, 2) + sf.shape[2:], np.float32)
    for z in range(nz):
        if len(cz) == 1 or z <= cz[0]:
            out[z] = sf[0]
        elif z >= cz[-1]:
            out[z] = sf[-1]
        else:
            i1 = int(np.searchsorted(cz, z, side='right'))
            a = (z - cz[i1 - 1]) / (cz[i1] - cz[i1 - 1])
            out[z] = (1 - a) * sf[i1 - 1] + a * sf[i1]
    return out


def dense_z_field(z_tile_shifts_t: np.ndarray, centers: np.ndarray, shape_yx, step: int = 16) -> np.ndarray:
    """Per-pixel z shift (y, x) of one volume from the per-tile z shifts (same interpolation as z_shifts_at, on a
    coarse grid, then bilinear)."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation import z_shifts_at
    ny, nx = shape_yx
    gy, gx = np.arange(0, ny + step, step), np.arange(0, nx + step, step)
    pts = np.stack(np.meshgrid(gy, gx, indexing='ij'), -1).reshape(-1, 2).astype(np.float64)
    v = z_shifts_at(pts, np.asarray(z_tile_shifts_t)[None], centers)[0].reshape(len(gy), len(gx))
    return upsample_grid(v, step, (ny, nx))


def upsample_grid(v: np.ndarray, step: int, shape_yx) -> np.ndarray:
    """Bilinear values (y, x) at every pixel of a field sampled at pixels 0, step, 2 * step, ... (v[i, j] at pixel
    (i * step, j * step)). (ndimage.zoom by step maps the samples' ends onto the output's ends instead, which moved
    the field by up to ~1 grid cell, 15 px, at the far edge; fixed 2026-12-06.)"""
    ny, nx = shape_yx
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float32) / step, np.arange(nx, dtype=np.float32) / step, indexing='ij')
    return ndimage.map_coordinates(np.asarray(v, dtype=np.float32), [yy, xx], order=1, mode='nearest').astype(np.float32)


# How warp_volume treats z samples outside the volume (reference_segmentation_params flow_z_edge)
FLOW_Z_EDGES = ('clamp', 'drop')


def warp_volume(vol: np.ndarray, flow_yx: np.ndarray, z_field: Optional[np.ndarray] = None, grid=None,
                z_interp: str = 'linear', z_edge: str = 'clamp', legacy_nearest: bool = False):
    """Sample vol(z + dz(r), r + F_z(r)) (linear in xy; in z linear or, with z_interp 'nearest', the nearest plane),
    with the xy field F indexed by the reference (output) plane z, as in mask placement; flow_yx: one field (2, y, x)
    for all planes or one per plane (nz, 2, y, x). Returns the warped image and the in-bounds mask of its source
    coordinates. Until 2026-12-07 a per-plane field was indexed by the source plane z + dz instead (every plane was
    warped with its own field before the z shift), which mixed the field of a neighbouring plane into the reference.
    'nearest': a fractional z shift (most are 0.1 - 0.5 planes) does not mix neighbouring planes, which are far apart
    compared with the pixels (2026-12-05, flow_tests/rebuild_ref.py).
    z_edge: samples outside the volume in z ('clamp', default: take the nearest edge plane and count as valid, the
    behaviour before 2026-12-07; 'drop': invalid, i.e. zero weight in a reference and NaN in a registered movie).
    With 'drop', 27% of the top / bottom reference planes of a 561 test crop received no volume (filled with the
    median) where the z field there points slightly outside the volume (2026-12-07 review of 901122dc)."""
    nz, ny, nx = vol.shape
    gy, gx = _grid((ny, nx)) if grid is None else grid
    per_plane = flow_yx.ndim == 4
    sy, sx = gy + flow_yx[..., 0, :, :], gx + flow_yx[..., 1, :, :]
    valid = (sy >= 0) & (sy <= ny - 1) & (sx >= 0) & (sx <= nx - 1)
    if z_interp not in ('linear', 'nearest'):
        raise ValueError(f"Unknown z interpolation {z_interp!r}")
    if z_edge not in FLOW_Z_EDGES:
        raise ValueError(f"Unknown z edge mode {z_edge!r}; expected one of {FLOW_Z_EDGES}")
    if z_field is None or not np.any(z_field):
        warped = np.stack([warp2d(vol[z], flow_yx[z] if per_plane else flow_yx, cval=0., grid=(gy, gx))
                           for z in range(nz)])
        return warped, valid
    valid = np.broadcast_to(valid, vol.shape).copy()
    warped = np.empty(vol.shape, np.float32)
    if z_interp == 'nearest' and not legacy_nearest:
        z_field = np.rint(z_field)  # round the displacement as in mask placement, independent of plane parity
    for z in range(nz):
        source_z = z + z_field
        if z_interp == 'nearest' and legacy_nearest:
            source_z = np.rint(source_z)  # unversioned references rounded the absolute source plane
        if z_edge == 'drop':
            valid[z] &= (source_z >= 0) & (source_z <= nz - 1)
        coords = [np.clip(source_z, 0, nz - 1), sy[z] if per_plane else sy, sx[z] if per_plane else sx]
        ndimage.map_coordinates(vol, coords, output=warped[z], order=1, mode='constant', cval=0.)
    return warped, valid


def _use_weight(use_t: np.ndarray, tiles, hann_sum: np.ndarray, w_tile: np.ndarray) -> np.ndarray:
    """Per-pixel weight in [0, 1]: Hann-blended use flags of the tiles covering the pixel."""
    acc = np.zeros_like(hann_sum)
    for j, (y0, y1, x0, x1) in enumerate(tiles):
        if use_t[j]:
            acc[y0:y1, x0:x1] += w_tile
    return np.where(hann_sum > 0, acc / np.maximum(hann_sum, 1e-6), 0)


def shift_volume_xy(vol: np.ndarray, offset) -> np.ndarray:
    """vol(z, r + offset) for an integer xy offset (as apply_global_offsets per plane: the whole-field jump of
    global_offsets_per_volume removed); pixels moved in from outside are filled with the volume's median."""
    off = np.round(np.asarray(offset, dtype=float))
    if not np.any(off):
        return vol
    return ndimage.shift(vol, (0, -off[0], -off[1]), order=0, mode='constant', cval=float(np.median(vol)))


def _reference_chunk_flow(args):
    from wbfm.utils.segmentation.util.utils_reference_segmentation import _read_volume, _tile_weight
    (video_fname, t0, t1, start, n_t, window_flows, window_starts, window, offsets, z_tiles, centers, tiles, use,
     ref_window, slabs, mid, z_interp, z_edge) = args
    video = zarr_reader_folder_or_zipstore(video_fname)
    acc = wacc = win_acc = win_w = win_max = None
    n_in_win = 0
    raw_acc = mid_acc = None
    n_mid = 0
    for i, t in enumerate(range(t0, t1)):
        vol, video = _read_volume(video_fname, video, t)
        vol = vol.astype(np.float32)
        if acc is None:
            raw_acc, mid_acc = np.zeros_like(vol), np.zeros_like(vol)
            acc, wacc = np.zeros_like(vol), np.zeros_like(vol)
            win_acc, win_w, win_max = np.zeros_like(vol), np.zeros_like(vol), np.zeros_like(vol)
            grid = _grid(vol.shape[1:])
            w_tile = _tile_weight(tiles[0][1] - tiles[0][0], 1)[0]
            hann_sum = np.zeros(vol.shape[1:], np.float32)
            for y0, y1, x0, x1 in tiles:
                hann_sum[y0:y1, x0:x1] += w_tile
        raw_acc += vol
        if mid[0] <= t < mid[1]:
            # in the reference frame as far as the whole-field jumps go (a jump inside the middle volumes, or at the
            # anchor, would otherwise show as blur of the middle volumes that the reference does not have)
            mid_acc += shift_volume_xy(vol, offsets[i])
            n_mid += 1
        f = volume_flow(window_flows, window_starts, window, t - start, n_t).astype(np.float32)
        if slabs is not None:
            f = plane_fields(f, slabs, vol.shape[0])
        f = f + offsets[i][:, None, None]
        zf = dense_z_field(z_tiles[i], centers, vol.shape[1:]) if z_tiles is not None else None
        warped, valid = warp_volume(vol, f, zf, grid, z_interp=z_interp, z_edge=z_edge)
        w = _use_weight(use[i], tiles, hann_sum, w_tile) * valid
        w = np.broadcast_to(w, vol.shape)
        acc += warped * w
        wacc += w
        win_acc += warped * w
        win_w += w
        n_in_win += 1
        if n_in_win == ref_window or t == t1 - 1:
            with np.errstate(invalid='ignore', divide='ignore'):
                m = np.where(win_w > 0, win_acc / np.maximum(win_w, 1e-6), 0)
            np.maximum(win_max, m, out=win_max)
            win_acc[:] = 0
            win_w[:] = 0
            n_in_win = 0
    return acc, wacc, win_max, raw_acc, t1 - t0, mid_acc, n_mid


def build_registered_reference_flow(video_fname: ZarrVideoSource, start: int, end: int, window_flows: np.ndarray,
                                    window_starts: np.ndarray, window: int, offsets: np.ndarray, grid,
                                    use: np.ndarray, z_tile_shifts: Optional[np.ndarray] = None,
                                    n_workers: int = 12, chunk: int = 50, ref_window: int = 10, slabs=None,
                                    n_middle: int = 20, z_interp: str = 'linear', z_edge: str = 'clamp'):
    """
    Motion-corrected mean and max-of-window-means images in the reference frame (as build_registered_reference), with
    every volume warped by its flow field (+ jump offset) in xy and the dense tile z field; pixels are weighted by the
    Hann-blended use flags of the tiles (use: (n_t, n_tiles) bool, e.g. per-volume quality >= min_tile_quality).
    With slabs, window_flows are the slab flows (n_w, n_slabs, 2, y, x) and every plane gets its own field
    (plane_fields). z_interp, z_edge: see warp_volume.
    Returns mean (NaN where no volume contributed), max of window means, weight sum, and a dict with the means of the
    uncorrected volumes: 'raw' (all volumes) and 'middle' (the n_middle volumes around the middle of start..end, with
    little motion), read in the same pass, for the motion-correction check (maxproj_check).
    """
    assert chunk % ref_window == 0
    tiles = grid.tiles
    centers = grid.centers
    sl = lambda a: slice(a - start, min(a + chunk, end) - start)
    m0 = max(start, (start + end) // 2 - n_middle // 2)
    mid = (m0, min(end, m0 + n_middle))
    args = []
    for a in range(start, end, chunk):
        b = min(a + chunk, end)
        ws = _window_slice(window_starts, window, a - start, b - start, end - start)
        args.append((video_fname, a, b, start, end - start, window_flows[ws], np.asarray(window_starts)[ws], window,
                     offsets[sl(a)], None if z_tile_shifts is None else z_tile_shifts[sl(a)], centers, tiles,
                     use[sl(a)], ref_window, slabs, mid, z_interp, z_edge))
    acc = wacc = wmax = raw = midm = None
    n_raw = n_mid = 0
    # one OpenCV thread per worker (set in each spawned worker by process_pool)
    from wbfm.utils.segmentation.util.utils_reference_segmentation import process_pool
    with process_pool(n_workers, cv2_n_threads=1) as ex:
        for a, w, m, r, nr, md, nm in ex.map(_reference_chunk_flow, args):
            if acc is None:
                acc, wacc, wmax, raw, midm = a, w, m, r, md
            else:
                acc += a
                wacc += w
                np.maximum(wmax, m, out=wmax)
                raw += r
                midm += md
            n_raw += nr
            n_mid += nm
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(wacc > 0, acc / np.maximum(wacc, 1e-6), np.nan)
    return mean, wmax, wacc, dict(raw=raw / max(n_raw, 1), middle=midm / max(n_mid, 1), middle_range=np.array(mid))


def mask_shifts_from_flow(mips: np.ndarray, window_starts: np.ndarray, window: int, ref_mip: np.ndarray,
                          centroids_yx: np.ndarray, footprints, window_flows: np.ndarray, patch: int = 32,
                          search_radius: int = 0, n_threads: int = 8, slab_flows: Optional[np.ndarray] = None,
                          slabs=None, mask_coords=None, nz: Optional[int] = None):
    """
    Per window and mask: the flow averaged over the mask's xy footprint (the mask moves rigidly), and its quality, the
    NCC of a patch x patch DoG patch around the mask between the window mean warped into the reference frame and the
    reference MIP. With search_radius > 0, the patch is also searched within +-search_radius px in the warped frame
    and the offset of the best match is added (a residual the flow missed).
    With slab_flows (n_w, n_slabs, 2, y, x), slabs, mask_coords (3D voxel coordinates per mask) and nz, the shift is
    the per-plane field (plane_fields) averaged over the mask's voxels instead; the quality still uses window_flows.
    mips: jump-corrected. Returns shifts (n_windows, n_masks, 2), quality (n_windows, n_masks).
    """
    from wbfm.utils.segmentation.util.utils_reference_segmentation import dog2d, _mask_boxes, _match, _ncc
    n_w, n_m = len(window_starts), len(centroids_yx)
    shifts = np.full((n_w, n_m, 2), np.nan, dtype=np.float32)
    quality = np.full((n_w, n_m), np.nan, dtype=np.float32)
    if n_m == 0:
        return shifts, quality
    ref_d = dog2d(ref_mip)
    boxes, _ = _mask_boxes(centroids_yx, ref_mip.shape, patch)
    templates = [ref_d[y0:y1, x0:x1] for y0, y1, x0, x1 in boxes]
    g = _grid(ref_mip.shape)
    for k, a in enumerate(window_starts):
        f = window_flows[k]
        if slab_flows is not None:
            pf = plane_fields(slab_flows[k], slabs, nz)
            base = np.stack([pf[c[:, 0], :, c[:, 1], c[:, 2]].mean(0) for c in mask_coords])
        else:
            base = np.stack([f[:, fp[:, 0], fp[:, 1]].mean(1) for fp in footprints])
        with cv2_threads(n_threads):
            d = dog2d(warp2d(mips[a:a + window].astype(np.float32).mean(0), f, grid=g))
        for m in range(n_m):
            y0, y1, x0, x1 = boxes[m]
            if search_radius > 0:
                off, q = _match(d, templates[m], boxes[m], (0, 0), search_radius)
                if off is None:
                    off, q = np.zeros(2), np.nan
            else:
                off = np.zeros(2)
                q = _ncc(templates[m], d[y0:y1, x0:x1])  # the complete patch is inside both images
            shifts[k, m] = base[m] + off
            quality[k, m] = q
    return shifts, quality
