"""
Seed footprints for seed traces: each neuron detected in the first reference-segmentation run (a "seed") gets a
fitted 3D footprint in every run, and is followed through the whole recording with its identity fixed from the start.
The traces themselves are solved per volume from these footprints (seed_traces.py).

Why: mask traces (step 4) average the voxels of each neuron's mask, so a neuron has no value where it was not
segmented or linked, and light from a touching neighbour is counted in its mask. A seed always has a footprint (no
gaps), and the footprints of neighbours are solved jointly, so overlapping light is shared instead of counted twice.

Footprint: an ellipsoidal Gaussian (centre, three radii, rotation in the plane) convolved with the microscope's blur
(BlurKernel: per axis a Gaussian plus an exponential tail), scaled to a peak of 1. All footprints of a run are fitted
jointly (they may overlap) on the run's mean image (every volume of the run warped into its reference frame with step
1's motion and averaged; run_mean_images), red + green summed, with a coarse bilinear background grid per plane,
weights 1 / (mean + floor), over the voxels of the footprints' boxes.

Tracking (track_seeds), run by run:
  run 0   seeds = the run's own detections (not carried masks); centres start at the mask centroids and may move
          +-limit_run0 (planes, px); radii start from the mask's own spread
  run k   each seed starts from its run k-1 fitted centre moved into run k's reference by step 1's motion (carry_hop:
          the flow of both runs over the 9 volumes at their switch; seeds without a usable volume take the median hop
          of their 8 nearest neighbours). A seed detected in run k with its own identity (not carried) is anchored:
          it starts from that detection's centroid plus its run-0 offset (fitted centre - mask centroid) and may move
          +-limit; an unanchored seed keeps the flow prediction and may move only +-limit_unanchored. Unanchored
          seeds may be re-acquired (reacquire_radius > 0): by an identity they adopted earlier (dropped if it is more
          than reacquire_gate px / 3 planes from the flow prediction), or by the mutually nearest unclaimed detection
          within reacquire_radius px and 1.5 planes that is not closer to an anchored seed. Radii start from run k-1;
          their log change is penalised.
  nuisance footprints: run-k detections more than nuisance_distance px (or 2 planes) from every seed's start, fitted
          with the seeds so they absorb the light of objects that are not seeds; seeds do not drift onto them.

Ported from the experiment scripts of 2026-12-11 (segqc/rim/seedtrack2.py, the 'prod3' settings: anchoring,
re-acquisition radius 3 px, unanchored limits 1 px / 0.5 planes); the defaults of SeedTrackingOptions are those
settings. Left out: held-out seeds and the checks against hidden detections and link-break audits (evaluation only).
On the muscle-beads recording and six 561 nm immobilized recordings, anchored seeds stayed within 3 px of their own
detection in 99.5% of seed x runs.

The fits use torch, on the GPU when one is visible (device 'auto'; $CNMF_DEVICE=cpu forces the CPU).
"""
import logging
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class BlurKernel:
    """
    Separable blur of a footprint: K(z, y, x) = Kz(z) Kxy(r), each (1 - w) Gaussian(sigma) + w exp(-|d| / tail),
    both parts normalised to sum 1 (planes for z, px for xy). Defaults: fitted on the red mean images of the
    muscle-beads recording (2026-12-10, segqc/rim/plateau_fit.py).
    """
    sigma_z: float = 0.74
    tail_z: float = 1.39
    tail_weight_z: float = 0.57
    sigma_xy: float = 1.72
    tail_xy: float = 4.6
    tail_weight_xy: float = 0.09
    half_size_z: int = 6
    half_size_xy: int = 12

    def array(self) -> np.ndarray:
        """The kernel (2 half_size_z + 1, 2 half_size_xy + 1, 2 half_size_xy + 1), float32."""
        dz = np.arange(-self.half_size_z, self.half_size_z + 1, dtype=np.float64)
        d = np.arange(-self.half_size_xy, self.half_size_xy + 1, dtype=np.float64)
        r = np.hypot(*np.meshgrid(d, d, indexing='ij'))

        def mix(dist, sigma, tail, w):
            g = np.exp(-0.5 * (dist / sigma) ** 2)
            e = np.exp(-np.abs(dist) / tail)
            return (1 - w) * g / g.sum() + w * e / e.sum()

        kz = mix(dz, self.sigma_z, self.tail_z, self.tail_weight_z)
        kxy = mix(r, self.sigma_xy, self.tail_xy, self.tail_weight_xy)
        return (kz[:, None, None] * kxy[None]).astype(np.float32)


@dataclass(frozen=True)
class SeedTrackingOptions:
    """Settings of track_seeds and fit_footprints. Limits are (planes, px); radii bounds (planes, px, px)."""
    iterations: int = 800
    learning_rate: float = 0.03
    box_z: int = 6                           # fit box half-size around each footprint (planes)
    box_xy: int = 14                         # (px)
    limit_run0: Tuple[float, float] = (1.5, 3.0)
    limit: Tuple[float, float] = (1.5, 2.5)
    limit_unanchored: Tuple[float, float] = (0.5, 1.0)
    radius_min: float = 0.4
    radius_max: Tuple[float, float, float] = (4.0, 8.0, 8.0)
    radius_penalty: float = 1.0
    background_grid: int = 40                # px between background grid nodes
    nuisance_distance: float = 5.0           # px
    anchor: bool = True
    reacquire_radius: float = 3.0            # px; 0: no re-acquisition
    reacquire_gate: float = 10.0             # px
    carry_volumes: int = 9                   # volumes at a run switch used to carry the seeds
    neighbours_for_fallback: int = 8
    kernel: BlurKernel = BlurKernel()

    @classmethod
    def from_dict(cls, given: Optional[dict]) -> 'SeedTrackingOptions':
        given = dict(given or {})
        names = {f.name for f in fields(cls)}
        unknown = set(given) - names
        if unknown:
            raise ValueError(f"Unknown seed tracking options: {sorted(unknown)} (known: {sorted(names)})")
        try:
            if 'kernel' in given:
                kernel = dict(given['kernel'] or {})
                known = {f.name for f in fields(BlurKernel)}
                if set(kernel) - known:
                    raise ValueError(f"unknown kernel keys {sorted(set(kernel) - known)} (known: {sorted(known)})")
                given['kernel'] = BlurKernel(**{k: (int if k.startswith('half_size') else float)(v)
                                                for k, v in kernel.items()})
            for key in ('limit_run0', 'limit', 'limit_unanchored', 'radius_max'):
                if key in given:
                    given[key] = tuple(float(v) for v in given[key])
                    if len(given[key]) != (3 if key == 'radius_max' else 2):
                        raise ValueError(f"{key} needs {3 if key == 'radius_max' else 2} numbers")
            defaults = cls()
            for key, value in given.items():
                if isinstance(getattr(defaults, key), bool):
                    if not isinstance(value, bool):
                        raise ValueError(f"{key} must be a boolean")
                elif isinstance(getattr(defaults, key), int):
                    if isinstance(value, bool) or int(value) != value:
                        raise ValueError(f"{key} must be an integer")
                    given[key] = int(value)
                elif isinstance(getattr(defaults, key), float):
                    given[key] = float(value)
        except (TypeError, ValueError) as e:
            raise ValueError(f"Invalid seed tracking options {given}: {e}") from e
        return cls(**given)


def resolve_device(device: str = 'auto') -> str:
    from wbfm.utils.traces.cnmf_demixing import resolve_device as _resolve
    return _resolve(device)


def ellipsoid_from_points(points: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Starting shape of a footprint from a mask's voxels (n, 3) (z, y, x): radii (z, major, minor) = sqrt(2 var),
    at least sqrt(0.5); z variance at least 0.25, xy covariance + 0.25 I; theta = angle of the major axis in the plane.
    """
    p = np.asarray(points, dtype=float)
    c = p.mean(0)
    if len(p) > 1:
        cov = np.cov((p[:, 1:] - c[1:]).T) + 0.25 * np.eye(2)
        var_z = np.var(p[:, 0])
    else:
        cov, var_z = 0.25 * np.eye(2), 0.0
    ev, evec = np.linalg.eigh(cov)
    radii = np.sqrt(np.maximum(2 * np.array([max(var_z, 0.25), ev[1], ev[0]]), 0.5))
    return radii, float(np.arctan2(evec[1, 1], evec[0, 1]))


def mask_shapes(labels: np.ndarray, label_ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """ellipsoid_from_points for each label: radii (n, 3), theta (n,)."""
    objects = ndimage.find_objects(np.asarray(labels))
    radii, theta = np.zeros((len(label_ids), 3)), np.zeros(len(label_ids))
    for i, lab in enumerate(label_ids):
        sl = objects[int(lab) - 1]
        offset = np.array([s.start for s in sl])
        radii[i], theta[i] = ellipsoid_from_points(np.argwhere(np.asarray(labels[sl]) == lab) + offset)
    return radii, theta


def fit_footprints(image: np.ndarray, centres: np.ndarray, radii: np.ndarray, theta: np.ndarray, limits,
                   radius_prior: Optional[np.ndarray] = None, options: SeedTrackingOptions = SeedTrackingOptions(),
                   device: str = 'auto') -> dict:
    """
    Joint fit of n footprints on a mean image (Z, Y, X). centres (n, 3) are the starting centres; each may move
    +-limits from its start: limits (2,) (planes, px) for all, or (n, 3) per footprint. radius_prior (n, 3): radii
    whose log change is penalised (radius_penalty); None: no penalty.
    Returns dict: c (n, 3) fitted centres, r (n, 3) radii, th (n,), a (n,) amplitudes, unexplained (weighted residual
    fraction over the boxes' voxels), S (n, 2 box_z + 1, 2 box_xy + 1, 2 box_xy + 1) footprints (peak 1) in boxes
    centred on box (n, 3) (the rounded starting centres), bg (Z, Y, X) the background.
    """
    import torch
    import torch.nn.functional as Fn
    dev = resolve_device(device)
    o = options
    image = np.asarray(image, dtype=np.float32)
    Z, H, W = image.shape
    centres = np.asarray(centres, dtype=float)
    n = len(centres)
    if n == 0:
        raise ValueError("fit_footprints needs at least one footprint")
    BZ, BXY, KZ, KXY = o.box_z, o.box_xy, o.kernel.half_size_z, o.kernel.half_size_xy

    # kernel in the frequency domain, padded to the box plus the kernel's support
    K3 = torch.tensor(o.kernel.array(), device=dev)
    SZp, SYp = 2 * BZ + 1 + 2 * KZ, 2 * BXY + 1 + 2 * KXY
    Kp = torch.zeros((SZp, SYp, SYp), device=dev)
    Kp[:K3.shape[0], :K3.shape[1], :K3.shape[2]] = K3
    KF = torch.fft.rfftn(torch.roll(Kp, (-KZ, -KXY, -KXY), (0, 1, 2)))
    rmax = torch.tensor(o.radius_max, dtype=torch.float32, device=dev)
    gz = torch.arange(-BZ - KZ, BZ + KZ + 1, device=dev, dtype=torch.float32)
    gy = torch.arange(-BXY - KXY, BXY + KXY + 1, device=dev, dtype=torch.float32)
    ZZ, YY, XX = torch.meshgrid(gz, gy, gy, indexing='ij')

    box = np.round(centres).astype(int)
    oz, oy = np.arange(-BZ, BZ + 1), np.arange(-BXY, BXY + 1)
    vz, vy, vx = box[:, 0, None] + oz[None], box[:, 1, None] + oy[None], box[:, 2, None] + oy[None]
    valid = (((vz >= 0) & (vz < Z))[:, :, None, None] & ((vy >= 0) & (vy < H))[:, None, :, None]
             & ((vx >= 0) & (vx < W))[:, None, None, :])
    flat = (np.clip(vz, 0, Z - 1)[:, :, None, None] * H * W + np.clip(vy, 0, H - 1)[:, None, :, None] * W
            + np.clip(vx, 0, W - 1)[:, None, None, :])
    flat_t = torch.tensor(flat.reshape(n, -1), device=dev)
    valid_t = torch.tensor(valid.reshape(n, -1), device=dev, dtype=torch.float32)
    used = np.zeros(Z * H * W, bool)
    used[flat.reshape(-1)[valid.reshape(-1)]] = True
    ui = torch.tensor(np.flatnonzero(used), device=dev)
    Mt = torch.tensor(image.ravel(), device=dev)
    floor = float(np.percentile(image, 10))
    Wv = 1.0 / (Mt[ui] + floor)
    off = torch.tensor(centres - box, dtype=torch.float32, device=dev)
    limits = np.asarray(limits, dtype=np.float32)
    limt = torch.tensor(limits if limits.ndim == 2 else [limits[0], limits[1], limits[1]], device=dev)
    lr0 = torch.tensor(np.log(np.asarray(radii, dtype=float)), dtype=torch.float32, device=dev)
    peak = image[tuple(np.clip(box, 0, [Z - 1, H - 1, W - 1]).T)]
    par = dict(dc=torch.zeros(n, 3, device=dev, requires_grad=True), lr=lr0.clone().requires_grad_(),
               th=torch.tensor(np.asarray(theta, dtype=float), dtype=torch.float32, device=dev).requires_grad_(),
               la=torch.tensor(np.log(np.maximum(peak - floor, 1.0) * 3), dtype=torch.float32,
                               device=dev).requires_grad_())
    gh, gw = H // o.background_grid + 2, W // o.background_grid + 2
    bgp = torch.tensor(np.percentile(image.reshape(Z, -1), 10, axis=1), dtype=torch.float32,
                       device=dev)[:, None, None].repeat(1, gh, gw).requires_grad_()
    opt = torch.optim.Adam([*par.values(), bgp], lr=o.learning_rate)
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, [int(o.iterations * .6), int(o.iterations * .85)], 0.3)
    rp = None if radius_prior is None else torch.tensor(np.log(np.asarray(radius_prior, dtype=float)),
                                                        dtype=torch.float32, device=dev)

    def radius():
        return torch.minimum(torch.exp(par['lr']).clamp(min=o.radius_min), rmax)

    def model():
        c = off + limt * torch.tanh(par['dc'])
        r = radius()
        dz = (ZZ[None] - c[:, 0, None, None, None]) / r[:, 0, None, None, None]
        dy0, dx0 = YY[None] - c[:, 1, None, None, None], XX[None] - c[:, 2, None, None, None]
        ct, st = torch.cos(par['th'])[:, None, None, None], torch.sin(par['th'])[:, None, None, None]
        u = (ct * dy0 + st * dx0) / r[:, 1, None, None, None]
        v = (-st * dy0 + ct * dx0) / r[:, 2, None, None, None]
        S = torch.exp(-(dz ** 2 + u ** 2 + v ** 2))
        S = torch.fft.irfftn(torch.fft.rfftn(S, dim=(1, 2, 3)) * KF[None], s=S.shape[1:], dim=(1, 2, 3))
        S = S[:, KZ:KZ + 2 * BZ + 1, KXY:KXY + 2 * BXY + 1, KXY:KXY + 2 * BXY + 1]
        S = S / S.amax(dim=(1, 2, 3), keepdim=True)
        bg = Fn.interpolate(bgp[None], size=(H, W), mode='bilinear', align_corners=False)[0].reshape(-1)
        img = torch.zeros(Z * H * W, device=dev).scatter_add_(
            0, flat_t.reshape(-1), (torch.exp(par['la'])[:, None] * S.reshape(n, -1) * valid_t).reshape(-1))
        return img + bg, S, c

    def unexplained(img):
        return ((Mt[ui] - img[ui]) ** 2 * Wv).sum() / (Mt[ui] ** 2 * Wv).sum()

    for _ in range(o.iterations):
        img, S, c = model()
        loss = unexplained(img)
        if rp is not None:
            loss = loss + o.radius_penalty * ((par['lr'] - rp) ** 2).mean() * 0.01
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    with torch.no_grad():
        img, S, c = model()
        bg = Fn.interpolate(bgp[None], size=(H, W), mode='bilinear', align_corners=False)[0]
        return dict(c=c.cpu().numpy() + box, r=radius().cpu().numpy(), th=par['th'].cpu().numpy(),
                    a=torch.exp(par['la']).cpu().numpy(), unexplained=float(unexplained(img)),
                    S=S.cpu().numpy(), box=box, bg=bg.cpu().numpy())


def is_video_source(video) -> bool:
    """A video given by name (a path, or step 1's summed red + green source), opened where it is read."""
    from wbfm.utils.external.utils_zarr import SummedZarrVideos
    return isinstance(video, (str, Path, SummedZarrVideos))


def open_video(video):
    """An array-like (T, Z, Y, X) for a video source (is_video_source); other array-likes as they are."""
    if is_video_source(video):
        from wbfm.utils.external.utils_zarr import SummedZarrVideos, zarr_reader_folder_or_zipstore
        return zarr_reader_folder_or_zipstore(video if isinstance(video, SummedZarrVideos) else str(video))
    return video


def _mean_chunk(args):
    run_dir, video, start, end = args
    from wbfm.utils.traces.cnmf_demixing import registered_run_volumes
    video = open_video(video)
    total, count = None, None
    for vol in registered_run_volumes(run_dir, video, start=start, end=end):
        if total is None:
            total, count = np.zeros(vol.shape), np.zeros(vol.shape, np.int32)
        ok = ~np.isnan(vol)
        total[ok] += vol[ok]
        count += ok
    return total, count


def run_mean_images(run_dir: Union[str, Path], videos: Dict[str, object], n_workers: int = 1,
                    chunk: int = 6) -> Dict[str, np.ndarray]:
    """
    The mean image of each channel over every volume of one reference-segmentation run, warped into the run's
    reference frame with its saved motion (registered_run_volumes). videos: channel -> preprocessed video (a path or
    a summed source, opened in each worker, or an array-like (T, Z, Y, X), read serially). Voxels sampled outside the
    volume in a volume are left out of that voxel's mean (NaN if never inside). Returns channel -> (Z, Y, X) float32.
    """
    from wbfm.utils.segmentation.util.utils_reference_segmentation import process_pool
    run_dir = Path(run_dir)
    with np.load(run_dir / 'motion.npz') as mo:
        start, end = int(mo['start']), int(mo['end'])
    bounds = [(a, min(a + chunk, end)) for a in range(start, end, chunk)]
    out = {}
    for channel, video in videos.items():
        args = [(str(run_dir), video, a, b) for a, b in bounds]
        total = count = None

        def add(part):     # summed as the chunks arrive: one sum and count in memory, not one per chunk
            nonlocal total, count
            if part[0] is not None:
                total = part[0] if total is None else total + part[0]
                count = part[1] if count is None else count + part[1]

        if n_workers > 1 and is_video_source(video):
            with process_pool(n_workers, cv2_n_threads=1) as ex:
                for part in ex.map(_mean_chunk, args):
                    add(part)
        else:
            for a in args:
                add(_mean_chunk(a))
        if total is None:
            raise ValueError(f"No volumes in run {run_dir}")
        with np.errstate(invalid='ignore', divide='ignore'):
            out[channel] = (total / count).astype(np.float32)
    return out


def _run_masks(refseg_dir: Path, segments: dict, k: int):
    """Run k's own label image, labels, centroids, global identities and whether each mask was carried."""
    from wbfm.utils.segmentation.util.utils_reference_segmentation import load_reference_labels
    labels = np.asarray(load_reference_labels(refseg_dir / f'segment_{k:02d}' / 'masks_ref'))
    ids = np.unique(labels)
    ids = ids[ids > 0]
    centroids = np.array(ndimage.center_of_mass(labels > 0, labels, ids)) if len(ids) else np.zeros((0, 3))
    carried = segments.get(f'carried_{k:02d}', np.zeros((0, 4)))
    carried = set(np.asarray(carried).reshape(-1, 4)[:, 0].tolist()) if np.size(carried) else set()
    return labels, ids, centroids, segments[f'global_of_{k:02d}'][ids], np.array([lab in carried for lab in ids])


def _carry_volumes(segments: dict, k: int, n: int = 9) -> np.ndarray:
    """The n volumes around the switch from run k-1 to run k (within both runs' windows)."""
    b = segments['bounds']
    lo, hi = int(b[k][2]), int(b[k - 1][3])
    c = min(max(int(segments['ranges'][k][0]), lo), hi - 1)
    return np.arange(max(lo, c - n // 2), min(hi, c + n - n // 2))


def _ball(c):
    """Voxels of a small ball (3 planes, radius 2 px) around a centre, as carry_hop's mask coordinates."""
    zz, yy, xx = np.mgrid[-1:2, -2:3, -2:3]
    o = np.c_[zz.ravel(), yy.ravel(), xx.ravel()]
    return np.round(c).astype(int) + o[(o[:, 1] ** 2 + o[:, 2] ** 2) <= 4]


def _neighbour_distance(points, p):
    """Distance used to choose neighbours: xy distance + 4.6 x |dz| (planes are ~4.6 px apart)."""
    return np.hypot(*(points[:, 1:] - p[1:]).T) + 4.6 * np.abs(points[:, 0] - p[0])


def carry_seeds(prev_centres: np.ndarray, flow_prev, flow_next, volumes, n_neighbours: int = 8) -> np.ndarray:
    """
    Displacement (n, 3) moving seed centres from one run's reference into the next run's (carry_hop on a small ball
    around each centre); seeds without a usable volume take the median displacement of their n_neighbours nearest
    neighbours that have one.
    """
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import carry_hop
    d = carry_hop(flow_prev, flow_next, [_ball(c) for c in prev_centres], volumes)
    bad = np.isnan(d).any(1)
    if bad.all():
        raise ValueError("No seed could be carried to the next run (no usable volume at the switch)")
    good = np.flatnonzero(~bad)
    for i in np.flatnonzero(bad):
        near = good[np.argsort(_neighbour_distance(prev_centres[good], prev_centres[i]))[:n_neighbours]]
        d[i] = np.median(d[near], 0)
    return d


def _reacquire(start, anchored, seed_offsets, centroids, own_index, run_identities, seed_identities, adopted,
               last_anchor, k, o: SeedTrackingOptions):
    """
    Re-acquisition of unanchored seeds (in place: start, anchored, adopted, last_anchor). own_index: identity ->
    index of a run-k detection that is not carried; run_identities: the identity of each run-k detection.
    Returns {seed: (identity, 'adopt' | 'spatial')}.
    """
    found = {}
    claimed = {own_index[int(seed_identities[i])] for i in np.flatnonzero(anchored)
               if int(seed_identities[i]) in own_index}
    for i, g in list(adopted.items()):
        if anchored[i] or g not in own_index or own_index[g] in claimed:
            continue
        j = own_index[g]
        at = centroids[j] + seed_offsets[i]
        if np.hypot(*(at[1:] - start[i, 1:])) > o.reacquire_gate or abs(at[0] - start[i, 0]) > 3:
            del adopted[i]            # the adopted identity jumped away from the flow prediction
            continue
        start[i] = at
        anchored[i] = True
        claimed.add(j)
        found[i] = (g, 'adopt')
        last_anchor[i] = k
    candidates = np.array([j for j in own_index.values() if j not in claimed], dtype=int)
    free = np.flatnonzero(~anchored)
    if len(candidates) and len(free):
        P = centroids[candidates][None] + seed_offsets[free][:, None]
        dxy = np.hypot(start[free][:, None, 1] - P[..., 1], start[free][:, None, 2] - P[..., 2])
        dxy[np.abs(start[free][:, None, 0] - P[..., 0]) > 1.5] = np.inf
        an = np.flatnonzero(anchored)
        for a, i in enumerate(free):
            b = int(np.argmin(dxy[a]))
            if dxy[a, b] >= o.reacquire_radius or int(np.argmin(dxy[:, b])) != a:
                continue                                     # mutual nearest, within the radius
            j = candidates[b]
            if len(an):
                Pj = centroids[j] + seed_offsets[an]
                to_anchored = np.hypot(*(start[an, 1:] - Pj[:, 1:]).T) + 100 * (np.abs(start[an, 0] - Pj[:, 0]) > 1.5)
                if np.min(to_anchored) < dxy[a, b]:
                    continue                                 # closer to an anchored seed
            start[i] = centroids[j] + seed_offsets[i]
            anchored[i] = True
            adopted[i] = int(run_identities[j])
            found[i] = (adopted[i], 'spatial')
            last_anchor[i] = k
    return found


def track_seeds(refseg_dir: Union[str, Path], mean_images: Callable[[int], Dict[str, np.ndarray]],
                out_dir: Optional[Union[str, Path]] = None, runs: Optional[Sequence[int]] = None,
                options: SeedTrackingOptions = SeedTrackingOptions(), device: str = 'auto',
                logger: Optional[logging.Logger] = None,
                after_run: Optional[Callable[[int, dict, Dict[str, np.ndarray]], None]] = None):
    """
    Fit the seeds' footprints in every run (module docstring). refseg_dir: the reference segmentation folder
    (segments.npz, segment_XX/). mean_images(k): channel -> mean image of run k (run_mean_images); the fit uses the
    sum of the channels given. out_dir: if given, each run's footprints are saved as footprints_kXX.npz (S float16,
    box, n_seed, gids, nuis_labels, c, r, th, shape) and the seeds' centres as seed_tracks.npz. after_run(k,
    footprints, means): called after each run's fit, with that run's mean images (e.g. to solve its traces while the
    means are in memory; they are not kept).
    Returns (footprints per run {k: dict}, QC rows (list of dicts, one per run)).
    """
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import RunFlow
    log = logger or logging.getLogger(__name__)
    refseg_dir = Path(refseg_dir)
    o = options
    with np.load(refseg_dir / 'segments.npz') as s:
        segments = {key: s[key] for key in s.files}
    n_runs = len(segments['ranges'])
    runs = list(range(n_runs)) if runs is None else list(runs)
    if runs != list(range(runs[0], runs[0] + len(runs))) or runs[0] != 0:
        raise ValueError(f"Seeds are tracked from run 0 through consecutive runs, not {runs}")
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    labels0, ids0, centroids0, gids0, carried0 = _run_masks(refseg_dir, segments, 0)
    keep = ~carried0
    seeds = gids0[keep]
    n = len(seeds)
    if n == 0:
        raise ValueError(f"Run 0 of {refseg_dir} has no detections to use as seeds")
    mask_centres = centroids0[keep]
    radii0, theta0 = mask_shapes(labels0, ids0[keep])
    log.info(f"Seed tracking: {n} seeds (run-0 detections), {n_runs} runs, device {resolve_device(device)}")

    flows, footprints, qc, tracks = {}, {}, [], {}
    adopted, last_anchor = {}, np.zeros(n, int)
    prev, seed_offsets, first = None, None, None
    for k in runs:
        means = mean_images(k)
        image = sum(np.asarray(m, dtype=np.float32) for m in means.values())
        # voxels never sampled inside the volume (at its borders): the image's median (the scripts had 0 there)
        image = np.where(np.isnan(image), np.nanmedian(image), image).astype(np.float32)
        labels_k, ids_k, centroids_k, gids_k, carried_k = _run_masks(refseg_dir, segments, k)
        anchored = np.zeros(n, bool)
        found = {}
        if k == 0:
            start, radii, theta, prior = mask_centres.copy(), radii0, theta0, radii0
            limits = np.tile([o.limit_run0[0], o.limit_run0[1], o.limit_run0[1]], (n, 1))
        else:
            for j in (k - 1, k):
                if j not in flows:
                    flows[j] = RunFlow(refseg_dir / f'segment_{j:02d}')
            hop = prev['c'][:n] + carry_seeds(prev['c'][:n], flows[k - 1], flows[k],
                                              _carry_volumes(segments, k, o.carry_volumes), o.neighbours_for_fallback)
            del flows[k - 1]          # ~0.3 GB per run; only the next switch needs run k's
            start, radii, theta, prior = hop.copy(), prev['r'][:n], prev['th'][:n], prev['r'][:n]
            own_index = {int(g): i for i, g in enumerate(gids_k) if not carried_k[i]}
            if o.anchor:
                for i, g in enumerate(seeds):
                    if int(g) in own_index:
                        start[i] = centroids_k[own_index[int(g)]] + seed_offsets[i]
                        anchored[i] = True
                        last_anchor[i] = k
                if o.reacquire_radius > 0:
                    found = _reacquire(start, anchored, seed_offsets, centroids_k, own_index, gids_k, seeds,
                                       adopted, last_anchor, k, o)
                free = [o.limit_unanchored[0], o.limit_unanchored[1], o.limit_unanchored[1]]
                limits = np.where(anchored[:, None], [[o.limit[0], o.limit[1], o.limit[1]]], [free])
            else:
                limits = np.tile([o.limit[0], o.limit[1], o.limit[1]], (n, 1))
        # nuisance footprints: run-k detections away from every seed's start
        if len(centroids_k):
            dmin = np.array([np.min(np.hypot(start[:, 1] - c[1], start[:, 2] - c[2]) + 100 * (np.abs(start[:, 0] - c[0]) > 2))
                             for c in centroids_k])
            nuisance = np.flatnonzero(dmin > o.nuisance_distance)
        else:
            nuisance = np.zeros(0, int)
        radii_n, theta_n = mask_shapes(labels_k, ids_k[nuisance])
        lim_nuisance = np.tile([(o.limit if k else o.limit_run0)[0]] + [(o.limit if k else o.limit_run0)[1]] * 2,
                               (len(nuisance), 1))
        all_start = np.r_[start, centroids_k[nuisance]]
        fit = fit_footprints(image, all_start, np.r_[radii, radii_n], np.r_[theta, theta_n],
                             np.r_[limits, lim_nuisance], np.r_[prior, radii_n], o, device)
        if k == 0:
            seed_offsets = fit['c'][:n] - mask_centres
            first = fit['c'][:n]
        moves = np.hypot(*(fit['c'][:n, 1:] - start[:, 1:]).T)
        row = dict(run=k, seeds=n, anchored=int(anchored.sum()) if k else n,
                   reacquired_spatial=sum(v[1] == 'spatial' for v in found.values()),
                   reacquired_adopted=sum(v[1] == 'adopt' for v in found.values()),
                   nuisance=len(nuisance), unexplained=fit['unexplained'], move_median_px=float(np.median(moves)),
                   at_xy_limit=float(np.mean(moves > 0.95 * limits[:, 1])))
        if k:
            cc = fit['c'][:n]
            close = (np.hypot(cc[:, None, 1] - cc[None, :, 1], cc[:, None, 2] - cc[None, :, 2]) < 2.5) & \
                    (np.abs(cc[:, None, 0] - cc[None, :, 0]) < 1.5)
            close0 = (np.hypot(first[:, None, 1] - first[None, :, 1], first[:, None, 2] - first[None, :, 2]) < 2.5) & \
                     (np.abs(first[:, None, 0] - first[None, :, 0]) < 1.5)
            row['merged_pairs'] = int(np.triu(close & ~close0, 1).sum())
        qc.append(row)
        log.info(f"Seed tracking run {k}: " + ', '.join(f"{key} {v:.3g}" if isinstance(v, float) else f"{key} {v}"
                                                         for key, v in row.items() if key != 'run'))
        footprints[k] = dict(S=fit['S'].astype(np.float16), box=fit['box'], n_seed=n, gids=seeds,
                             nuis_labels=ids_k[nuisance], c=fit['c'], r=fit['r'], th=fit['th'],
                             shape=np.array(image.shape))
        tracks[k] = dict(c=fit['c'][:n], r=fit['r'][:n], th=fit['th'][:n], start=start, anchored=anchored)
        if out_dir is not None:
            np.savez_compressed(out_dir / f'footprints_k{k:02d}.npz', **footprints[k])
            np.savez_compressed(out_dir / 'seed_tracks.npz', gids=seeds, runs=np.array(sorted(tracks)),
                                **{f'{key}_{kk:02d}': v for kk, t in tracks.items() for key, v in t.items()})
        if after_run is not None:
            after_run(k, footprints[k], means)
        prev = fit
    return footprints, qc
