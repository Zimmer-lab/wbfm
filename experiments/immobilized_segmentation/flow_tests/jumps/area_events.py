"""Events with a voxel-count change (|dA| > 0.02, events.py csv): where are they? Per event: the neuron's distance to
the image border (x, y px; z planes to the first / last plane) at the event, the distance to the nearest other neuron
(median positions, <= 1 plane apart), whether the step survives in F/A (mean) and in F - offset*A (offset = 10th
percentile of the volume, video_stats, if present).
    python -I area_events.py PROJECT"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial.distance import cdist
warnings.simplefilter('ignore')
J = Path(__file__).parent; P = Path(sys.argv[1])
E = pd.read_csv(J / 'events' / f'{P.name}_th0.05.csv')
d = pd.read_hdf(P / '4-traces/red_traces.h5'); A = d.xs('area', axis=1, level=1); A = A.where(A > 0)
F = d.xs('intensity_image', axis=1, level=1).astype(float).where(A > 0)
X = {c: d.xs(c, axis=1, level=1).where(A > 0) for c in 'xyz'}
med = pd.DataFrame({c: X[c].median() for c in 'xyz'})
keep = F.columns[F.notna().mean() >= .5]; m = med.loc[keep]
D = cdist(m[['x', 'y']].values, m[['x', 'y']].values); D[np.abs(m.z.values[:, None] - m.z.values[None]) > 1] = np.inf
np.fill_diagonal(D, np.inf); nn = pd.Series(D.min(1), index=keep)
vsf = J / 'video_stats' / f'{P.name}.npz'
bg = np.load(vsf)['bg'] if vsf.exists() else None
def dd(S, t):
    pre = S.iloc[max(0, t - 4):t + 1].median(); post = S.iloc[t + 1:t + 6].median(); return np.log(post / pre)
rows = []
for _, e in E.iterrows():
    n, t = e.neuron, int(e.t)
    r = dict(t=t, neuron=n, d=e.d, dA=e.dA, x=X['x'][n].iloc[t], y=X['y'][n].iloc[t], z=X['z'][n].iloc[t], nn=nn[n],
             d_mean=dd(F[n] / A[n], t))
    if bg is not None:
        r['d_bgsub'] = dd(F[n] - bg[:len(F)] * A[n], t) if True else np.nan
        r['d_bgsub_signal_frac'] = float(np.nanmedian(1 - bg[:len(F)] * A[n] / F[n]))
    rows.append(r)
R = pd.DataFrame(rows)
nz = int(np.load(P / '1-segmentation/reference_segmentation/segment_00/masks_ref.npy', mmap_mode='r').shape[0])
R['edge_xy'] = np.minimum.reduce([R.x, R.y, 511 - R.x, 511 - R.y]); R['edge_z'] = np.minimum(R.z, nz - 1 - R.z)
a = R.dA.abs() > .02
print(P.name[11:45], 'events', len(R), 'area-change events', int(a.sum()))
for nm, sel in (('area-change', a), ('other', ~a)):
    S = R[sel]
    print(f'  {nm}: n {len(S)}, edge_xy<15 {np.mean(S.edge_xy < 15):.2f}, edge_z<1.5 {np.mean(S.edge_z < 1.5):.2f}, nn<8px {np.mean(S.nn < 8):.2f}, '
          f'|d_mean|>.05 {np.mean(S.d_mean.abs() > .05):.2f}' + (f', |d_bgsub|>.05 {np.mean(S.d_bgsub.abs() > .05):.2f}, signal share of F {S.d_bgsub_signal_frac.median():.2f}' if 'd_bgsub' in S else ''))
print('  all neurons: nn<8px %.2f' % np.mean(nn < 8))
R.to_csv(J / 'events' / f'{P.name}_area.csv', index=False)
