"""Placement (placement_check2 matching) per detection volume, grouped by the distance from the middle volume (the
single reference's anchor): near |t - mid| < n/6, mid < n/3, far (outer thirds' outer half).
python -I placement_by_anchor.py LABEL:RUNS_DIR ...  (8 representative recordings)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.argv, args = sys.argv[:1], sys.argv[1:]; sys.path.insert(0, str(Path(__file__).parent))
from placement_check2 import match, placed, OUT
rows = []
for f in sorted(OUT.glob('*_det.npz')):
    name = f.name[:-8]; D = np.load(f); n = len(D['speed']); mid = n // 2
    ts = [int(t) for t in np.concatenate([D['fast'], D['calm']])]
    for arg in args:
        label, d = arg.split(':', 1); h = Path(d) / name / '4-traces/red_traces.h5'
        if not h.exists():
            continue
        tr = pd.read_hdf(h); A = tr.xs('area', axis=1, level=1)
        X = {c: tr.xs(c, axis=1, level=1).where(A > 0) for c in ('z', 'x', 'y')}
        for t in ts:
            det = D[f't{t}']; det = det[det[:, 3] >= 0.6][:, :3]; pl = placed(X, t)
            _, _, dist = match(pl, det)
            r = abs(t - mid) / (n / 2)
            rows.append(dict(rec=name[11:40], label=label, t=t, zone='near' if r < 1 / 3 else 'mid' if r < 2 / 3 else 'far',
                             fast=t in set(int(x) for x in D['fast']), n_placed=len(pl), n_match=len(dist), n_det=len(det),
                             gt2=int((dist > 2).sum())))
R = pd.DataFrame(rows); R.to_csv(OUT / 'by_anchor.csv', index=False)
g = R.groupby(['rec', 'label', 'zone'])[['n_placed', 'n_match', 'n_det', 'gt2']].sum()
g['precision'] = (g.n_match / g.n_placed).round(3); g['recall'] = (g.n_match / g.n_det).round(3); g['frac_gt2'] = (g.gt2 / g.n_match).round(3)
t = g[['precision', 'recall', 'frac_gt2']].unstack('zone')
pd.set_option('display.width', 250); print(t.to_string())
a = R.groupby(['label', 'zone'])[['n_placed', 'n_match', 'n_det', 'gt2']].sum()
a['precision'] = (a.n_match / a.n_placed).round(3); a['recall'] = (a.n_match / a.n_det).round(3); a['frac_gt2'] = (a.gt2 / a.n_match).round(3)
print(a[['precision', 'recall', 'frac_gt2']].unstack('zone').to_string())
