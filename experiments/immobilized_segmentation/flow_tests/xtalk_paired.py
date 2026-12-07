"""Crosstalk of hard vs crossfaded traces on the SAME neuron pairs (pairs and neurons fixed from the hard version).
    BLEND_MASKS=blend_scratch/TAG python -I xtalk_paired.py PROJECT"""
import sys, os
import numpy as np, pandas as pd
sys.argv = sys.argv[:2]
import importlib.util
spec = importlib.util.spec_from_file_location('bt', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'blend_test.py'))
bt = importlib.util.module_from_spec(spec); spec.loader.exec_module(bt)
from pathlib import Path
from scipy.spatial.distance import cdist
P = sys.argv[1]
s = np.load(Path(P) / '1-segmentation' / 'reference_segmentation' / 'segments.npz')
runs = bt.run_sums(P, s, bt.red_of(P))
allc = np.concatenate([r[2] for r in runs], 0)
pos = pd.DataFrame(np.nanmedian(allc, 0)[1:], columns=['z', 'y', 'x'], index=np.arange(1, allc.shape[1]))
X = {}
for how, md in (('hard', 3), ('blend', 3), ('pairgate', 3)):
    v = pd.DataFrame(bt.combine(runs, s, how, 'sum', max_dist=md)[:, 1:]); v.columns = np.arange(1, v.shape[1] + 1); X[how] = v
keep = X['hard'].columns[(X['hard'].notna().mean() >= 0.5) & (X['blend'].notna().mean() >= 0.5)]
p = pos.loc[keep]
dxy = cdist(p[['x', 'y']].values, p[['x', 'y']].values); dz = np.abs(p.z.values[:, None] - p.z.values[None, :])
iu = np.triu_indices(len(p), 1)
for lo, hi in ((4, 8), (8, 12), (15, 30)):
    sel = (dxy[iu] >= lo) & (dxy[iu] < hi) & (dz[iu] <= 1)
    out = {}
    for how, v in X.items():
        H = v[keep] - v[keep].rolling(31, center=True, min_periods=5).median()
        out[how] = H.corr(min_periods=100).values[iu[0][sel], iu[1][sel]]
    ok = np.all([np.isfinite(c) for c in out.values()], 0)
    print(f'{lo}-{hi} px: n pairs {ok.sum()}; median corr ' +
          ', '.join(f'{h} {np.median(c[ok]):.3f}' for h, c in out.items()) +
          '; paired median diff vs hard ' + ', '.join(f'{h} {np.median(c[ok] - out["hard"][ok]):+.3f}' for h, c in out.items() if h != 'hard'))
