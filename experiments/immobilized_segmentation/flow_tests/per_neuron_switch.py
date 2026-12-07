"""Per-neuron switch volumes instead of one global switch (session immob_segmentation, 2026-12-05). Offline, from the
full-run shared masks (blend_masks.py) of two neighbouring runs: for every neuron linked across a boundary, over the
volumes both runs cover (and +-W around the global switch), is there a volume where its masks are identical, and how
far is it from the global switch? Also the red-sum step if the neuron switched there instead (|log sum_k / sum_k-1|
in that volume: the step a switch at that volume makes), vs at the global switch.
    python -I per_neuron_switch.py PROJECT MASK_DIR [W]
"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd, zarr, yaml


def red_of(p):
    f = yaml.safe_load(open(Path(p) / 'dat' / 'preprocessing_config.yaml'))['preprocessed_red_fname']
    if not os.path.exists(f):
        c = yaml.safe_load(open(Path(p) / 'project_config.yaml'))['subfolder_configs']['preprocessing'].strip()
        f = str(Path(c).parent / Path(f).name)
    return zarr.open(zarr.ZipStore(f, mode='r') if f.endswith('.zip') else f, mode='r')


P, M = Path(sys.argv[1]), Path(sys.argv[2]); W = int(sys.argv[3]) if len(sys.argv) > 3 else 40
s = np.load(P / '1-segmentation' / 'reference_segmentation' / 'segments.npz')
red = red_of(P)
rows = []
for k in range(1, len(s['bounds'])):
    c = int(s['ranges'][k][0])
    a = max(int(s['bounds'][k][2]), c - W); b = min(int(s['bounds'][k - 1][3]), c + W)
    ma = zarr.open(str(M / f'segment_{k - 1:02d}.zarr'), mode='r'); mb = zarr.open(str(M / f'segment_{k:02d}.zarr'), mode='r')
    ga, gb = s[f'global_of_{k - 1:02d}'], s[f'global_of_{k:02d}']
    common = np.intersect1d(ga[ga > 0], gb[gb > 0])
    ia = {int(g): l for l, g in enumerate(ga) if g > 0}; ib = {int(g): l for l, g in enumerate(gb) if g > 0}
    same = {int(g): [] for g in common}; step = {int(g): [] for g in common}; ts = list(range(a, b))
    for t in ts:
        A = np.asarray(ma[t]).ravel(); B = np.asarray(mb[t]).ravel(); img = np.asarray(red[t]).ravel().astype(np.float64)
        # sorted voxel lists per label, via argsort
        oa = np.argsort(A, kind='stable'); ob = np.argsort(B, kind='stable')
        ca = np.bincount(A, minlength=len(ga)); cb = np.bincount(B, minlength=len(gb))
        sa = np.concatenate([[0], np.cumsum(ca)]); sb = np.concatenate([[0], np.cumsum(cb)])
        wa = np.bincount(A, weights=img, minlength=len(ga)); wb = np.bincount(B, weights=img, minlength=len(gb))
        for g in common:
            la, lb = ia[int(g)], ib[int(g)]
            if ca[la] == 0 or cb[lb] == 0:
                same[int(g)].append(np.nan); step[int(g)].append(np.nan); continue
            va = oa[sa[la]:sa[la + 1]]; vb = ob[sb[lb]:sb[lb + 1]]
            same[int(g)].append(float(len(va) == len(vb) and np.array_equal(va, vb)))
            step[int(g)].append(abs(np.log(wb[lb] / wa[la])))
    for g in common:
        sm, st = np.array(same[int(g)]), np.array(step[int(g)])
        i0 = ts.index(c) if c in ts else None
        ok = np.isfinite(st)
        if i0 is None or not ok.any():
            continue
        j = np.where(ok)[0]
        best = j[np.argmin(np.abs(st[j]) + 1e-6 * np.abs(j - i0))]   # smallest step, nearest the switch on ties
        idn = np.where(sm == 1)[0]
        rows.append(dict(boundary=k, g=int(g), any_same=len(idn) > 0, frac_same=np.nanmean(sm),
                         d_same=int(np.min(np.abs(idn - i0))) if len(idn) else -1,
                         step_global=st[i0], step_best=st[best], t_best=ts[best] - c))
    print('boundary', k, flush=True)
d = pd.DataFrame(rows)
d.to_csv(M / 'per_neuron_switch.csv', index=False)
print(d.groupby('boundary').agg(n=('g', 'size'), any_same=('any_same', 'mean'), frac_same=('frac_same', 'mean'),
                                 step_global_p90=('step_global', lambda x: x.quantile(.9)),
                                 step_best_p90=('step_best', lambda x: x.quantile(.9)),
                                 gt5_global=('step_global', lambda x: (x > .05).mean()),
                                 gt5_best=('step_best', lambda x: (x > .05).mean())).round(3).to_string())
print('all: any_same %.3f, global gt5 %.3f p90 %.4f, best gt5 %.3f p90 %.4f, |t_best| median %d' % (
    d.any_same.mean(), (d.step_global > .05).mean(), d.step_global.quantile(.9), (d.step_best > .05).mean(),
    d.step_best.quantile(.9), d.t_best.abs().median()))
print('spread of t_best per boundary (unique switch volumes):', d.groupby('boundary').t_best.nunique().to_dict())
