"""How accurately can a mask be carried into later runs with the flow alone? (session immob_segmentation, 2026-12-05)
For neurons segmented (natively) in runs j..j+d, carry the run-j mask hop by hop: its absolute position at the switch
volume between runs i and i+1 is (position in run i's reference + run i's shift there), and its position in run i+1's
reference is that minus run i+1's shift at the predicted place, from run i+1's saved flow (flow.npz, slab fields every
4 px) as if it had no mask there (fixed point, 3 iterations). Only run j's own shifts are used; then compare with the
native centroid in run j+d. Also: the flow-derived shift of native masks vs their saved shifts (self-check).
    python -I carry_test.py PROJECT [MAX_HOPS]"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2_snap_blend2')
from wbfm.utils.segmentation.util.utils_reference_segmentation import z_shifts_at
from wbfm.utils.segmentation.util.utils_reference_segmentation_flow import plane_fields
from skimage.measure import regionprops

P = Path(sys.argv[1]); H = int(sys.argv[2]) if len(sys.argv) > 2 else 4
R = P / '1-segmentation' / 'reference_segmentation'; s = np.load(R / 'segments.npz')
K = len(s['bounds'])


class Run:
    def __init__(self, k):
        d = R / f'segment_{k:02d}'
        self.ms = np.load(d / 'mask_shifts.npz'); mo = np.load(d / 'motion.npz'); fl = np.load(d / 'flow.npz')
        self.start = int(mo['start']); self.off = mo['global_offsets']; self.zt = mo['z_shifts']; self.centers = mo['centers']
        self.sf = fl['slab_flows'].astype(np.float32) if fl['slab_flows'].size else None
        self.wf = fl['window_flows'].astype(np.float32); self.step = int(fl['step']); self.slabs = fl['slabs']
        self.wc = fl['window_starts'] + (int(fl['window']) - 1) / 2
        m = np.load(d / 'masks_ref.npy'); self.nz = m.shape[0]
        self.props = {p.label: p for p in regionprops(m)}
        self.labels = list(self.ms['labels']); self._pf = {}

    def pf(self, w):
        if w not in self._pf:
            self._pf[w] = plane_fields(self.sf[w], self.slabs, self.nz) if self.sf is not None else np.broadcast_to(self.wf[w][None], (self.nz,) + self.wf[w].shape)
        return self._pf[w]

    def shift(self, coords, t):
        """flow-derived (dz, dy, dx) at absolute volume t of a mask with voxel coords (z, y, x) in this reference"""
        i = t - self.start
        w1 = int(np.clip(np.searchsorted(self.wc, i), 1, len(self.wc) - 1)); w0 = w1 - 1
        a = np.clip((i - self.wc[w0]) / (self.wc[w1] - self.wc[w0]), 0, 1)
        z = np.clip(np.round(coords[:, 0]).astype(int), 0, self.nz - 1)
        yx = [coords[:, 1] / self.step, coords[:, 2] / self.step]
        v = []
        for w in (w0, w1):
            f = self.pf(w); out = np.zeros(2)
            for c in range(2):
                vals = np.array([ndimage.map_coordinates(f[zz, c], [yx[0][z == zz], yx[1][z == zz]], order=1, mode='nearest').sum()
                                 for zz in np.unique(z)]).sum()
                out[c] = vals / len(z)
            v.append(out)
        sxy = (1 - a) * v[0] + a * v[1] + self.off[i]
        dz = z_shifts_at(coords[:, 1:].mean(0)[None], self.zt[i:i + 1], self.centers)[0, 0]
        return np.array([dz, *sxy])

    def saved(self, lab, t):
        m = self.labels.index(lab); i = t - self.start
        return np.array([self.ms['shifts_z'][i, m], *self.ms['shifts'][i, m]])


runs = [Run(k) for k in range(K)]
switch = [None] + [int(s['ranges'][k][0]) for k in range(1, K)]
# self-check
chk = []
for k in (1, K // 2):
    r = runs[k]
    for lab in r.labels[::10]:
        t = switch[k]; sv = r.saved(int(lab), t)
        if np.isnan(sv[1]): continue
        chk.append(r.shift(r.props[int(lab)].coords.astype(float), t) - sv)
chk = np.array(chk)
print(P.name[11:45], 'self-check flow-derived - saved shift (z, y, x): median abs', np.round(np.nanmedian(np.abs(chk), 0), 3),
      'p90', np.round(np.nanpercentile(np.abs(chk), 90, axis=0), 3), flush=True)

lab_of = [{int(g): l for l, g in enumerate(s[f'global_of_{k:02d}']) if g > 0} for k in range(K)]
NN, RMAX = 6, 30.0


def sw(k):
    t = switch[k]
    return t - 1 if t >= s['bounds'][k - 1][3] else t


NV = 9


def ovols(k):
    """NV volumes spread over the overlap of runs k-1 and k, the middle half (both chains shortest there)"""
    a, b = int(s['bounds'][k][2]), int(s['bounds'][k - 1][3]); q = (b - a) // 4
    return np.linspace(a + q, b - q - 1, NV).round().astype(int)


def hop(coords, k, sh=None, lab=None):
    """median over the overlap volumes of (absolute position by run k-1) - run k's flow shift there (fixed point);
    run k-1's shift: saved for its own label (gated volumes skipped), else flow-derived"""
    ests = []
    for t in ovols(k):
        s0 = runs[k - 1].saved(lab, t) if lab is not None else runs[k - 1].shift(coords, t)
        if lab is not None and (np.isnan(s0[1]) or not runs[k - 1].ms['ok'][t - runs[k - 1].start, runs[k - 1].labels.index(lab)]):
            continue
        absc = coords + s0; p = coords.copy()
        for _ in range(2):
            p = absc - runs[k].shift(p, t)
        ests.append(p.mean(0) - coords.mean(0))
    if not ests:
        return None
    return coords + np.median(np.array(ests), 0)


# landmarks per boundary k: neurons native in k-1 and k; residual = native centroid in k - one-hop prediction
land = [None]
for k in range(1, K):
    L = []
    for g, la in lab_of[k - 1].items():
        if g not in lab_of[k]: continue
        p = hop(runs[k - 1].props[la].coords.astype(float), k, lab=la)
        if p is None: continue
        p = p.mean(0)
        L.append((g, p, np.array(runs[k].props[lab_of[k][g]].centroid) - p))
    land.append(L)
    print('n_landmarks', k, len(L), flush=True)


def correct(coords, k, g):
    L = [x for x in land[k] if x[0] != g]
    if not L: return coords, 0
    P_ = np.array([x[1] for x in L]); Rr = np.array([x[2] for x in L]); c = coords.mean(0)
    d = np.hypot(P_[:, 1] - c[1], P_[:, 2] - c[2]) + 10 * np.abs(P_[:, 0] - c[0])
    i = np.argsort(d)[:NN]; i = i[d[i] < RMAX]
    if len(i) < 3: return coords, 0
    return coords + np.median(Rr[i], 0), len(i)


LR = []
for k in range(1, K):
    for g, p, r in land[k]:
        LR.append(dict(k=k, g=g, z=p[0], y=p[1], x=p[2], rz=r[0], ry=r[1], rx=r[2]))
pd.DataFrame(LR).to_csv(P / 'carry_landmarks.csv', index=False)
print('landmarks saved', flush=True)
if os.environ.get('LANDMARKS_ONLY'):
    sys.exit(0)
rows = []
for j in range(K - 1):
    for g, lab in lab_of[j].items():
        c0 = runs[j].props[lab].coords.astype(float); cu, cc = c0.copy(), c0.copy()
        for h in range(1, min(H, K - 1 - j) + 1):
            k = j + h
            src = runs[k - 1]
            cu = hop(cu, k, lab=lab if h == 1 else None)
            if cu is None: break
            cc2 = hop(cc, k, lab=lab if h == 1 else None)
            cc, nn = correct(cc2, k, g)
            if g in lab_of[k]:
                nat = np.array(runs[k].props[lab_of[k][g]].centroid)
                for how, c in (('flow', cu), ('landmarks', cc)):
                    e = c.mean(0) - nat
                    rows.append(dict(j=j, h=h, g=g, how=how, ez=e[0], exy=float(np.hypot(e[1], e[2])), nn=nn))
d = pd.DataFrame(rows)
print(d.groupby(['how', 'h']).agg(n=('g', 'size'), exy_med=('exy', 'median'), exy_p90=('exy', lambda x: x.quantile(.9)),
                         frac_exy_gt2=('exy', lambda x: (x > 2).mean()), ez_absmed=('ez', lambda x: x.abs().median()),
                         frac_ez_gt1=('ez', lambda x: (x.abs() > 1).mean())).round(3).to_string(), flush=True)
d.to_csv(P / 'carry_test3.csv', index=False)
