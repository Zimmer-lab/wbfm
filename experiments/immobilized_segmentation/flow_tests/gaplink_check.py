"""Linking across runs that lack a neuron: for each carry entry (g carried into run b, 1-2 hops, flow only), a native
neuron g' of b whose identity never shares a run with g, within MAXD px in xy and 1 plane of the carried place ->
the same neuron (merge). Counts, distances, the uniqueness, and the neurons covering >= 90% (identity sets) with the
merges, then with carry on top.   python -I gaplink_check.py PROJECT   (env MAXD=2)"""
import sys, os, warnings, inspect
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
import wbfm.utils.segmentation.util.utils_reference_segmentation_segments as S
MAXD = float(os.environ.get('MAXD', 2))
src = inspect.getsource(S.carry_unlinked_masks)
a = "    from scipy import ndimage\n"
assert src.count(a) == 1
src = src.replace(a, "    ENTRIES.extend(entries)\n" + a)
ns = dict(S.__dict__); ns['ENTRIES'] = ENTRIES = []
exec(src, ns)
P = Path(sys.argv[1]); R = P / '1-segmentation/reference_segmentation'; s = np.load(R / 'segments.npz')
K = len(s['bounds']); seg_dirs = [R / f'segment_{k:02d}' for k in range(K)]
labels_of = [np.load(d / 'mask_shifts.npz')['labels'] for d in seg_dirs]
global_of = [s[f'global_of_{k:02d}'][:int(labels_of[k].max()) + 1] for k in range(K)]
refs = [np.load(d / 'masks_ref.npy') for d in seg_dirs]
bounds, ranges = s['bounds'], s['ranges']
switch = [None]
for k in range(1, K):
    t = int(ranges[k][0]); t = t if t < bounds[k - 1][3] else t - 1
    switch.append((S.rounded_shifts_at(seg_dirs[k - 1], t), S.rounded_shifts_at(seg_dirs[k], t)))
new_refs, placed, _ = S.shared_mask_shapes(refs, labels_of, global_of, switch_shifts=switch, return_shapes=True,
                                           max_dev=(1, 1, 1), cut_overlaps_all_segments=True)
out, stats = ns['carry_unlinked_masks'](seg_dirs, bounds, ranges, labels_of, global_of, placed, new_refs, max_runs=2)
native = [{int(global_of[k][l]): int(l) for l in labels_of[k]} for k in range(K)]
runs_of = {}
for k in range(K):
    for g in native[k]: runs_of.setdefault(g, set()).add(k)
cands = []
for b, ent in enumerate(ENTRIES):
    nat = list(native[b].items())
    cen = np.array([placed[b][l].mean(0) for _, l in nat])
    for g, (base, off, h, dr) in ent.items():
        p = np.asarray(base, float).mean(0) + off
        dxy = np.hypot(cen[:, 1] - p[1], cen[:, 2] - p[2]); dz = np.abs(cen[:, 0] - p[0])
        ok = (dxy <= MAXD) & (dz <= 1) & np.array([not (runs_of[g] & runs_of[g2]) for g2, _ in nat])
        if ok.any():
            i = np.flatnonzero(ok); j = i[np.argmin(dxy[i])]
            cands.append(dict(b=b, g=g, g2=nat[j][0], hops=h, dxy=dxy[j], n_ok=len(i)))
C = pd.DataFrame(cands)
L = np.diff(ranges, axis=1).ravel() / ranges[-1][1]
def cover(sets): return sum(L[list(r)].sum() >= .9 for r in sets.values())
base_cover = cover(runs_of)
if len(C):
    pairs = {tuple(sorted((r.g, r.g2))) for r in C.itertuples()}
    # union-find merge
    par = {}
    def f(x):
        while par.get(x, x) != x: x = par[x]
        return x
    for x, y in pairs: par[f(x)] = f(y)
    merged = {}
    for g, r in runs_of.items(): merged.setdefault(f(g), set()).update(r)
    carried_into = {}
    for k in range(K):
        for g in out[k]['globals']: carried_into.setdefault(f(g), set()).add(k)
    both = {m: r | carried_into.get(m, set()) for m, r in merged.items()}
    print(P.name[11:45], f'merge candidates {len(C)} ({len(pairs)} pairs; hops {C.hops.value_counts().to_dict()}; dxy median {C.dxy.median():.2f}; '
          f'ambiguous {(C.n_ok > 1).sum()}) | >= 90%: native {base_cover}, merged {cover(merged)}, merged + carry {cover(both)}, '
          f'carry only {cover({g: r | {k for k in range(K) if g in out[k]["globals"]} for g, r in runs_of.items()})}')
else:
    print(P.name[11:45], 'no merge candidates')
