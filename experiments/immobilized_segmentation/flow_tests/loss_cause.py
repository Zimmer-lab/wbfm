"""Why are flow neurons present < 90%? Per global neuron present 50-90%: its missing volumes split into (a) volumes whose
stitched run does not have the identity (not segmented there, or not linked across the boundary) and (b) volumes whose
run has it but the mask is empty (twitch / quality gating, crowding). Also how many tiles neurons >= 90% have no flow
neuron >= 90% within 3 px (|dz| <= 1).
    python -I loss_cause.py PROJECT ..."""
import sys, warnings, yaml
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial.distance import cdist
warnings.simplefilter('ignore')


def load(P):
    d = pd.read_hdf(Path(P) / '4-traces' / 'red_traces.h5')
    A = d.xs('area', axis=1, level=1) > 0
    pos = pd.DataFrame({c: d.xs(c, axis=1, level=1).where(A).median() for c in ('z', 'x', 'y')})
    return A, pos


for P in sys.argv[1:]:
    P = Path(P)
    s = np.load(P / '1-segmentation/reference_segmentation/segments.npz')
    A, pos = load(P); T = len(A)
    pres = A.mean()
    run_of = np.zeros(T, int)
    for k, (a, b) in enumerate(s['ranges']):
        run_of[a:b] = k
    has = np.zeros((len(s['bounds']), int(s['n_global']) + 1), bool)
    for k in range(len(s['bounds'])):
        g = s[f'global_of_{k:02d}']; has[k, g[g > 0]] = True
    mid = pres.index[(pres >= .5) & (pres < .9)]
    no_run = gated = 0
    per_run_missing = []
    for c in mid:
        g = int(c.split('_')[-1]); miss = ~A[c].values
        hr = has[run_of, g]
        no_run += (miss & ~hr).sum(); gated += (miss & hr).sum()
        per_run_missing.append((~has[:, g]).sum())
    src = Path(yaml.safe_load(open(P / 'dat/preprocessing_config.yaml'))['preprocessed_red_fname']).parent.parent
    At, pt = load(src); kt = At.columns[At.mean() >= .9]; kf = pres.index[pres >= .9]
    D = cdist(pt.loc[kt, ['x', 'y']].values, pos.loc[kf, ['x', 'y']].values)
    D[np.abs(pt.loc[kt].z.values[:, None] - pos.loc[kf].z.values[None]) > 1] = 1e6
    lost = kt[D.min(1) > 3]
    # those lost tiles neurons: what flow neuron is nearest (any presence) and its presence
    kall = pres.index
    D2 = cdist(pt.loc[lost, ['x', 'y']].values, pos.loc[kall, ['x', 'y']].values)
    D2[np.abs(pt.loc[lost].z.values[:, None] - pos.loc[kall].z.values[None]) > 1] = 1e6
    near_pres = pres.values[D2.argmin(1)][D2.min(1) <= 3]
    print(f'{P.name[11:50]:40s} runs {len(s["bounds"])} | flow 50-90%: {len(mid)} ids, missing volumes: no run {no_run}, '
          f'gated in run {gated}; runs without it median {np.median(per_run_missing) if per_run_missing else 0:.0f} | '
          f'tiles>=90% w/o flow>=90%: {len(lost)} (flow id within 3px: {len(near_pres)}, its presence median '
          f'{np.median(near_pres) if len(near_pres) else np.nan:.2f})', flush=True)
