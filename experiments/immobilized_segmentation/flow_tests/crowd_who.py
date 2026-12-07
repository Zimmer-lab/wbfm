"""Crowded carries (carry v4 dry run): which mask blocks them, a run's own or another carried one; for carried blockers,
are the two identities never present in the same run (one physical neuron, two identities on either side of a run
that lacks it)?  python -I crowd_who.py PROJECT"""
import sys, warnings, inspect, textwrap
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
import wbfm.utils.segmentation.util.utils_reference_segmentation_segments as S
src = inspect.getsource(S.carry_unlinked_masks)
src = src.replace("""            if free.sum() < min_free * len(base):
                n_crowded += 1
                continue""", """            if free.sum() < min_free * len(base):
                n_crowded += 1
                occ = ref[tuple(c.T)]; occ = occ[occ > 0]
                CROWD.append((k, int(g), int(h), int(np.bincount(occ).argmax()) if len(occ) else 0, int(np.max(labels_of[k]))))
                continue""")
assert 'CROWD.append' in src
ns = dict(S.__dict__); ns['CROWD'] = CROWD = []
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
runs_of = {}
for k in range(K):
    for g in set(global_of[k][labels_of[k]].tolist()): runs_of.setdefault(int(g), set()).add(k)
rows = []
for k, g, h, lab, maxlab in CROWD:
    r = dict(k=k, g=g, hops=h)
    if lab == 0: r['by'] = 'gap only'
    elif lab <= maxlab: r['by'] = 'own'; r['blk'] = int(global_of[k][lab])
    else:
        i = out[k]['labels'].index(lab); r['by'] = 'carried'; r['blk'] = out[k]['globals'][i]; r['blk_hops'] = out[k]['hops'][i]
        r['disjoint'] = not (runs_of.get(g, set()) & runs_of.get(r['blk'], set()))
    rows.append(r)
D = pd.DataFrame(rows)
print(P.name[11:45], stats['carried'], 'carried,', len(D), 'crowded:', D.by.value_counts().to_dict(),
      '| carried blockers with disjoint runs (one neuron, two ids):', int(D.get('disjoint', pd.Series(dtype=bool)).fillna(False).sum()),
      '| crowded hops', D.hops.value_counts().to_dict())
