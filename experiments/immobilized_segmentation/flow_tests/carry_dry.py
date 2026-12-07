"""Dry run of carry_unlinked_masks on a project's cached segment runs (nothing written): counts and gate stats.
    python -I carry_dry.py PROJECT [MAX_RUNS] [MAX_LANDMARK_ERROR]"""
import sys, time, logging
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
import wbfm.utils.segmentation.util.utils_reference_segmentation_segments as S
P = Path(sys.argv[1]); D = int(sys.argv[2]) if len(sys.argv) > 2 else 2; E = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
R = P / '1-segmentation/reference_segmentation'; s = np.load(R / 'segments.npz')
K = len(s['bounds']); seg_dirs = [R / f'segment_{k:02d}' for k in range(K)]
labels_of = [np.load(d / 'mask_shifts.npz')['labels'] for d in seg_dirs]
global_of = [s[f'global_of_{k:02d}'][:int(labels_of[k].max()) + 1] for k in range(K)]
refs = [np.load(d / 'masks_ref.npy') for d in seg_dirs]
bounds, ranges = s['bounds'], s['ranges']
switch = [None]
for k in range(1, K):
    t = int(ranges[k][0]); t = t if t < bounds[k - 1][3] else t - 1
    switch.append((S.rounded_shifts_at(seg_dirs[k - 1], t), S.rounded_shifts_at(seg_dirs[k], t)))
new_refs, shapes, _ = S.shared_mask_shapes(refs, labels_of, global_of, switch_shifts=switch, return_shapes=True,
                                           max_dev=(1, 1, 1), cut_overlaps_all_segments=True)
import os
cands = None
if os.environ.get('RESCUE'):
    from wbfm.utils.segmentation.util.utils_pipeline import initialize_stardist_model
    model = None if all((d / 'candidates.npz').exists() for d in seg_dirs) else initialize_stardist_model('students_and_lukas_3d_zarr', verbose=0)
    tc = time.time(); cands = [S.stardist_candidates(d, prob_thresh=float(os.environ['RESCUE']), model=model) for d in seg_dirs]
    print('candidates', [len(c['prob']) for c in cands], 'time %.0f s' % (time.time() - tc), flush=True)
t0 = time.time()
carried, stats = S.carry_unlinked_masks(seg_dirs, bounds, ranges, labels_of, global_of, shapes, new_refs, max_runs=D,
                                        max_landmark_error=E, candidates=cands, **({'min_free': float(__import__('os').environ['MIN_FREE'])} if 'MIN_FREE' in __import__('os').environ else {}),
                                        **({'gap': False} if __import__('os').environ.get('NO_GAP') else {}))
print(P.name[11:45], f'D={D} E={E}', 'time %.0f s' % (time.time() - t0))
print('  per run carried:', [len(c['labels']) for c in carried], 'hops:', np.bincount(np.concatenate([c['hops'] for c in carried if c['hops']] or [[0]])))
print('  ', {k: v for k, v in stats.items() if k != 'landmarks_median_error'}, {k: round(v, 2) for k, v in stats['landmarks_median_error'].items()}, flush=True)
# coverage: runs per global neuron, native vs with carried
M = np.zeros((int(s['n_global']) + 1, K), bool); C = M.copy()
for k in range(K):
    g = global_of[k][labels_of[k]]; M[g, k] = True; C[g, k] = True
    C[np.array(carried[k]['globals'], dtype=int), k] = True
L = np.diff(ranges, axis=1).ravel() / ranges[-1][1]
print('   neurons covering >= 90%% of volumes: native %d, with carry %d (of %d); neuron-runs per run %.0f -> %.0f' %
      (((M[1:] @ L) >= .9).sum(), ((C[1:] @ L) >= .9).sum(), M.shape[0] - 1, M.sum() / K, C.sum() / K))
c0 = carried[min(1, K - 1)]
if c0['globals']:
    import pickle; pickle.dump(dict(carried=carried, stats=stats), open(P / 'carry_dry.pkl', 'wb'))
