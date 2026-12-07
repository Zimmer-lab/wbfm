"""Crosstalk of a variant in motion vs still volumes: near (8-12 px) and far (15-30 px) pair correlations (<= 1 plane,
high-passed traces, neurons >= 50%), on volumes where the baseline's NaN fraction is > THR (motion: gated out) vs <= 0.05.
    python -I xtalk_motion.py BASE VARIANT [THR]"""
import sys, warnings
from pathlib import Path
import numpy as np
warnings.simplefilter('ignore')
sys.path.insert(0, str(Path(__file__).parent))
from compare_methods import highpass
from scipy.spatial.distance import cdist
src = open(Path(__file__).parent / 'compare_variants.py').read().split("out = sys.argv[1]")[0]
ns = {"__file__": str(Path(__file__).parent / 'compare_variants.py')}; exec(src, ns)
thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
Fb, pb = ns['load'](ns['files'](sys.argv[1])[0])
nan_b = Fb[Fb.columns[Fb.notna().mean() >= .5]].isna().mean(1).values
for lab, p in (('base', sys.argv[1]), ('variant', sys.argv[2])):
    F, pos = ns['load'](ns['files'](p)[0])
    keep = list(F.columns[F.notna().mean() >= .5]); H = highpass(F[keep])
    q = pos.loc[keep]; dxy = cdist(q[['x', 'y']].values, q[['x', 'y']].values); dz = np.abs(q.z.values[:, None] - q.z.values[None])
    iu = np.triu_indices(len(q), 1)
    out = []
    for nm, sel_t in (('motion', nan_b > thr), ('still', nan_b <= 0.05)):
        C = H[sel_t].corr(min_periods=30).values
        r = []
        for lo, hi in ((8, 12), (15, 30), (40, 80)):
            s = (dxy[iu] >= lo) & (dxy[iu] < hi) & (dz[iu] <= 1); c = C[iu[0][s], iu[1][s]]; c = c[np.isfinite(c)]
            r.append(np.median(c) if len(c) else np.nan)
        out.append(f'{nm} ({sel_t.sum()} vols): near {r[0]:.3f} far {r[1]:.3f} distant {r[2]:.3f}')
    print(f'{lab:8s}', ' | '.join(out))
