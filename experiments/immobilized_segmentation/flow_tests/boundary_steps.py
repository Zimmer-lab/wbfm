"""Size of the trace steps at the segment switches of a segment-wise run (vs the same volumes in another run).
    python -I boundary_steps.py SEGMENT_PROJECT [OTHER_PROJECT]
Per switch volume: median |log ratio| of the 5-volume medians after / before, for intensity sum and for mean
(sum / area), and area itself, over neurons present on both sides."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

def load(p):
    d = pd.read_hdf(Path(p) / '4-traces' / 'red_traces.h5')
    A = d.xs('area', axis=1, level=1).astype(float)
    S = d.xs('intensity_image', axis=1, level=1).astype(float).where(A > 0)
    return S, S / A.where(A > 0), A.where(A > 0)

def steps(X, t, k=5):
    pre = X.iloc[t - k:t].median(); post = X.iloc[t:t + k].median()
    r = np.abs(np.log(post / pre)).dropna()
    return r

seg = np.load(Path(sys.argv[1]) / '1-segmentation/reference_segmentation/segments.npz')
cuts = [int(r[0]) for r in seg['ranges'][1:]]
runs = [('seg', load(sys.argv[1]))] + ([('other', load(sys.argv[2]))] if len(sys.argv) > 2 else [])
ctrl = [c + 37 for c in cuts]   # control: volumes away from the switches
for name, (S, M, A) in runs:
    for lab, ts in (('switch', cuts), ('control', ctrl)):
        rs = [steps(S, t) for t in ts]; rm = [steps(M, t) for t in ts]; ra = [steps(A, t) for t in ts]
        print(f"{name:5s} {lab:7s} |dlog| sum {np.median(np.concatenate(rs)):.3f} (p90 {np.percentile(np.concatenate(rs), 90):.3f})"
              f"  mean {np.median(np.concatenate(rm)):.3f} (p90 {np.percentile(np.concatenate(rm), 90):.3f})"
              f"  area {np.median(np.concatenate(ra)):.3f} (p90 {np.percentile(np.concatenate(ra), 90):.3f})")
