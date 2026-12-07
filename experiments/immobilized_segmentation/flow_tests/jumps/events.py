"""Step events per neuron and their context. Event: d(t) = log(median F[t+1..t+5] / median F[t-4..t]), |d| > TH,
local maximum of |d| within +-5 volumes (neurons present >= 50%, F = summed red in the mask, NaN where gated).
Per event: size, sign, recovery r = log(median F[t+8..t+17] / median F[t-4..t]) (transient if |r| < |d| / 2 or the
sign flips), number of neurons with an event within +-1 volume, gating (NaN) within t-5..t+6, area change (median
area after / before), and for the run(s) covering t (blend weights): whether the rounded mask shift (dz, dy, dx) of
the dominant run changes between [t-4..t] and [t+1..t+5] (mode), the stitched-range start / blend window / run anchor
distances, global_offsets change, max |z tile shift change|. Base rates of the same attributes over all neuron-volumes.
    python -I events.py PROJECT [TH]  -> jumps/events/<name>.csv, <name>_base.csv"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2_snap_final1')
from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import segment_blend_weights
OUT = Path(__file__).parent / 'events'; OUT.mkdir(exist_ok=True)
P = Path(sys.argv[1]); TH = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
R = P / '1-segmentation/reference_segmentation'
d = pd.read_hdf(P / '4-traces/red_traces.h5')
A = d.xs('area', axis=1, level=1); F = d.xs('intensity_image', axis=1, level=1).astype(float).where(A > 0)
A = A.where(A > 0)
keep = F.columns[F.notna().mean() >= .5]; F = F[keep]; A = A[keep]; T = len(F)
gid = np.array([int(c.split('_')[-1]) for c in keep])
pre = F.rolling(5, min_periods=4).median(); post = F[::-1].rolling(5, min_periods=4).median()[::-1].shift(-1)
D = np.log(post / pre).values
late = F[::-1].rolling(10, min_periods=6).median()[::-1].shift(-8)
Rr = np.log(late / pre).values
apre = A.rolling(5, min_periods=4).median(); apost = A[::-1].rolling(5, min_periods=4).median()[::-1].shift(-1)
DA = np.log(apost / apre).values
nan = F.isna().values.astype(float)
gate_near = pd.DataFrame(nan).rolling(12, min_periods=1).max().shift(-6).values > 0   # NaN in t-5..t+6
absD = np.nan_to_num(np.abs(D))
locmax = absD == pd.DataFrame(absD).rolling(11, center=True, min_periods=1).max().values
ev = (absD > TH) & locmax
# run structure
s = np.load(R / 'segments.npz'); bounds, ranges = s['bounds'], s['ranges']
w = segment_blend_weights(bounds, ranges, int(s['n_total']))[:, :T]
dom = w.argmax(0)
range_starts = np.array([int(r[0]) for r in ranges[1:]])
anchors = np.array([(b[2] + b[3]) // 2 for b in bounds])
blend = (w > 0).sum(0) >= 2
# per run: rounded shifts for its own labels, as global (T, n_keep, 3), NaN where absent
RS = np.full((len(bounds), T, len(gid), 3), np.nan)
gof = np.zeros(len(bounds), dtype=bool)
zt = np.zeros(T); gofs = np.zeros(T)
for k, b in enumerate(bounds):
    sd = R / f'segment_{k:02d}'
    ms = np.load(sd / 'mask_shifts.npz', allow_pickle=True); mo = np.load(sd / 'motion.npz')
    t0 = int(mo['start']); n = ms['shifts'].shape[0]
    lut = s[f'global_of_{k:02d}']
    col = {g: j for j, g in enumerate(gid)}
    for m, lab in enumerate(ms['labels']):
        g = int(lut[lab]) if lab < len(lut) else 0
        if g in col:
            sh = ms['shifts'][:, m]; sz = ms['shifts_z'][:, m] if ms['shifts_z'].ndim == 2 else np.zeros(n)
            ok = ms['ok'][:, m] | ms['overlap'][:, m]
            v = np.stack([np.round(sz), np.round(sh[:, 0]), np.round(sh[:, 1])], 1).astype(float)
            v[~ok] = np.nan
            RS[k, t0:t0 + n, col[g]] = v[:T - t0]
    # whole-field offsets and z shift changes, for the dominant run's volumes
    go = mo['global_offsets']; zs = mo['z_shifts']
    tt = np.arange(t0, min(t0 + n, T))
    sel = dom[tt] == k
    dgo = np.r_[np.abs(np.diff(go, axis=0)).max(1), 0]; dz = np.r_[np.nanmax(np.abs(np.diff(zs, axis=0)), 1), 0]
    gofs[tt[sel]] = dgo[:len(tt)][sel]; zt[tt[sel]] = dz[:len(tt)][sel]
# rounded shift change of the dominant run between the windows [t-4..t] and [t+1..t+5] (any component of the median)
RSd = RS[dom, np.arange(T)]   # (T, n, 3)
def wmed(a, lo, hi):
    out = np.full_like(a, np.nan)
    for t in range(T):
        x = a[max(0, t + lo):max(0, t + hi + 1)]
        if len(x):
            out[t] = np.nanmedian(x, 0)
    return out
# per volume: any flip of the rounded shift in t-1..t+2 of the dominant run (step-boundary is t|t+1)
flip1 = np.zeros((T, len(gid)), bool)
ch = np.nan_to_num(np.abs(np.diff(RSd, axis=0)).max(2)) > 0   # change t -> t+1
for o in (-1, 0, 1):
    flip1[max(0, -o):T - 1 - max(0, o)] |= ch[max(0, o):T - 1 - max(0, -o)] if o >= 0 else ch[:T - 1 + o]
zflip = np.zeros((T, len(gid)), bool); chz = np.nan_to_num(np.abs(np.diff(RSd[..., 0], axis=0))) > 0
zflip[:T - 1] = chz
xyflip = np.zeros((T, len(gid)), bool); chxy = np.nan_to_num(np.abs(np.diff(RSd[..., 1:], axis=0)).max(2)) > 0
xyflip[:T - 1] = chxy
# the two runs' placements disagree (blend volumes): |rounded shift A - B| in the reference frames is not comparable,
# so use the distance of the trace centroid from its running median instead (mask jump in the output)
ti, ni = np.nonzero(ev)
nsim = pd.Series(ev.sum(1)).rolling(3, center=True, min_periods=1).sum().values
dist_rs = np.array([np.min(np.abs(t + 1 - range_starts)) if len(range_starts) else 999 for t in range(T)])
dist_anchor = np.array([np.min(np.abs(t - anchors)) for t in range(T)])
spf = Path(__file__).parent / 'video_stats' / f'{P.name}.npz'
vs = np.load(spf) if spf.exists() else None
rows = dict(t=ti, neuron=keep[ni].values, d=D[ti, ni], r=Rr[ti, ni], dA=DA[ti, ni], n_same=nsim[ti] - 1,
            gate_near=gate_near[ti, ni], flip_any=flip1[ti, ni], dist_range_start=dist_rs[ti],
            dist_anchor=dist_anchor[ti], blend=blend[ti], gofs=gofs[ti], ztile=zt[ti],
            dz_shift_change=np.abs(wmed(RSd[..., 0], 1, 5) - wmed(RSd[..., 0], -4, 0))[ti, ni],
            F_level=pre.values[ti, ni], area=apre.values[ti, ni])
if vs is not None:
    sp = vs['speed'][:T]; rows['speed'] = np.nanmax(np.stack([sp, np.r_[sp[1:], np.nan]]), 0)[ti]
    rows['speed_rank'] = pd.Series(sp).rank(pct=True).values[ti]
    rows['bg_step'] = np.log(pd.Series(vs['bg'][:T])[::-1].rolling(5).median()[::-1].shift(-1) / pd.Series(vs['bg'][:T]).rolling(5).median()).values[ti]
E = pd.DataFrame(rows)
E['transient'] = (np.abs(E.r) < np.abs(E.d) / 2) | (np.sign(E.r) != np.sign(E.d))
E.to_csv(OUT / f'{P.name}_th{TH}.csv', index=False)
# base rates over all neuron-volumes with a finite D
okv = np.isfinite(D)
base = dict(n_neuron_volumes=int(okv.sum()), n_events=len(E), events_per_1000=1000 * len(E) / okv.sum(),
            gate_near=gate_near[okv].mean(), flip_any=flip1[okv].mean(), blend=float(np.mean(blend[np.nonzero(okv)[0]])),
            areachg=float(np.mean(np.abs(np.nan_to_num(DA[okv])) > .02)))
pd.Series(base).to_csv(OUT / f'{P.name}_th{TH}_base.csv')
print(P.name[11:45], {k: round(float(v), 4) for k, v in base.items()})
print('events: up %.2f transient %.2f |d| med %.3f, gate_near %.2f, flip_any %.2f, |dA|>.02 %.2f, blend %.2f, n_same med %d p90 %d, gofs>0 %.2f, ztile>.3 %.2f'
      % ((E.d > 0).mean(), E.transient.mean(), E.d.abs().median(), E.gate_near.mean(), E.flip_any.mean(), (E.dA.abs() > .02).mean(),
         E.blend.mean(), E.n_same.median(), E.n_same.quantile(.9), (E.gofs > 0).mean(), (E.ztile > .3).mean()))
