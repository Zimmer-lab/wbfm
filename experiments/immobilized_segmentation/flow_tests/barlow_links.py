"""Zero-shot Barlow re-ID links between neighbouring segments (fused image + position networks, round_shared_v1
trial 59, Zimmer checkpoints), added as columns to reid_<TAG>.csv.
Per segment: frames = its reference and the 5 volumes nearest its reference frame (masks at their propagated
positions); every frame embedded in one forward (all masks), stage 'auto' (contextual) and 'backbone' (image only);
embedding per mask = mean over the 6 frames, unit norm. Per network: Hungarian on cosine distance A x B, kept if mutual
nearest neighbours (optionally within a 20 px gate around the chained position). Ensemble: link kept if >= 5 of the
7 networks give it.
    python barlow_links.py PROJECT_DIR TAG
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
import sys, yaml, logging
import numpy as np
import pandas as pd
from pathlib import Path
from skimage.measure import regionprops
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow')
sys.path.insert(1, '/home/charles/Current_work/repos/barlow_track')
import torch
torch.set_num_threads(4)
import torchio as tio
from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
from barlow_track.utils.barlow import load_barlow_model
from barlow_track.utils.barlow_superglue import set_visnet_z_scale
from barlow_track.utils.volume_data import extract_crops
from barlow_track.scripts.eval_accuracy import _trained_stage_emb

HERE = Path(__file__).parent
proj, tag = Path(sys.argv[1]), sys.argv[2]
NET = '/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/config_files/round_shared_v1/trial_59'
NETS = ['zimmer_1128', 'zimmer_1128_rep1', 'zimmer_1128_rep2', 'zimmer_1128_rep3', 'zimmer_1128_rep4',
        'zimmer_1123', 'zimmer_1210']
DEV = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
Z_SCALE = 1.5 / 0.325          # our voxels (same as the Zimmer training data)
TRAIN_MAX = 900.0              # largest axis of the training volumes (22, 650, 900): same physical scale per unit
rs = proj / '1-segmentation/reference_segmentation'
pc = yaml.safe_load(open(proj / 'dat/preprocessing_config.yaml'))
vf = pc['preprocessed_red_fname']
V = zarr_reader_folder_or_zipstore(vf if vf.startswith('/') else str(proj / vf))
S = np.load(rs / 'segments.npz')
bounds = S['bounds']
J = [0, 2, 4, 6, 8]
NORM = tio.RescaleIntensity(percentiles=(5, 99.5))


def load_seg(k):
    d = rs / f'segment_{k:02d}'
    ms = np.load(d / 'mask_shifts.npz')
    mo = np.load(d / 'motion.npz')
    props = {p.label: p for p in regionprops(np.load(d / 'masks_ref.npy'))}
    labels = [int(l) for l in ms['labels']]
    shifts = ms['shifts']
    a0 = int(np.argmin(np.nanmedian(np.linalg.norm(shifts, axis=2), axis=1)[:len(shifts) - 9]))
    return dict(ms=ms, start=int(mo['start']), labels=labels, ref=np.load(d / 'ref_mean.npy'),
                cent=np.array([props[l].centroid for l in labels]), a0=a0)


def positions(Sg, t):
    i = t - Sg['start']
    return Sg['cent'] + np.column_stack([np.nan_to_num(Sg['ms']['shifts_z'][i]), Sg['ms']['shifts'][i]])


def frames(Sg):
    out = [(Sg['ref'].astype(np.float32), Sg['cent'])]
    for j in J:
        t = Sg['start'] + Sg['a0'] + j
        out.append((np.asarray(V[t]).astype(np.float32), positions(Sg, t)))
    return out


def norm_kpts(zxy, shape):
    size = np.array(shape, np.float32)
    return torch.from_numpy(((zxy - size / 2) / (0.7 * TRAIN_MAX)).astype(np.float32))


def embed(model, fr, stage):
    es = []
    for vol, zxy in fr:
        crops = NORM(torch.from_numpy(extract_crops(vol, zxy, (8, 64, 64)).astype(np.float32))).unsqueeze(1).float()
        with torch.no_grad():
            e = np.asarray(_trained_stage_emb(model, crops, norm_kpts(zxy, vol.shape), stage, DEV), dtype=np.float64)
        es.append(e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12))
    e = np.mean(es, 0)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def match(eA, eB, gate=None):
    cos = 1 - eA @ eB.T
    cost = cos if gate is None else np.where(gate, cos, 10.0)
    r, c = linear_sum_assignment(cost)
    m = np.where(gate, cos, np.inf) if gate is not None else cos
    nnA, nnB = m.argmin(1), m.argmin(0)
    return {i: j for i, j in zip(r, c) if (gate is None or gate[i, j]) and nnA[i] == j and nnB[j] == i}, cos


segs = [load_seg(k) for k in range(len(bounds))]
frs = [frames(s) for s in segs]
emb = {}     # (net, stage, seg) -> embedding
for net in NETS:
    model = load_barlow_model(f'{NET}/{net}/resnet50.pth')[1].to(DEV).eval()
    n_enc = set_visnet_z_scale(model, Z_SCALE)
    for stage in ('auto', 'backbone'):
        if stage == 'backbone' and net != NETS[0]:
            continue
        for k in range(len(segs)):
            emb[(net, stage, k)] = embed(model, frs[k], stage)
    print(f'{net}: {n_enc} ViSNet encoders, has contextual {hasattr(model, "contextual_descriptors")}', flush=True)
    del model
    torch.cuda.empty_cache()

R = pd.read_csv(HERE / f'reid_{tag}.csv')
for col in ('bt_img', 'bt_fused', 'bt_fused_ens', 'bt_fused_ens_gated', 'bt_ens_votes', 'bt_margin'):
    R[col] = -1 if col != 'bt_margin' else np.nan
for k in range(1, len(bounds)):
    A, B = segs[k - 1], segs[k]
    la, lb = A['labels'], B['labels']
    ov = list(range(bounds[k][2], bounds[k - 1][3]))
    tm = ov[len(ov) // 2]
    pA, pB = positions(A, tm), positions(B, tm)
    gate = np.linalg.norm(pA[:, None, 1:] - pB[None, :, 1:], axis=2) <= 20
    res = {}
    res['bt_img'], _ = match(emb[(NETS[0], 'backbone', k - 1)], emb[(NETS[0], 'backbone', k)])
    res['bt_fused'], cos0 = match(emb[(NETS[0], 'auto', k - 1)], emb[(NETS[0], 'auto', k)])
    votes, votes_g = {}, {}
    for net in NETS:
        m, _ = match(emb[(net, 'auto', k - 1)], emb[(net, 'auto', k)])
        for i, j in m.items():
            votes[(i, j)] = votes.get((i, j), 0) + 1
        m, _ = match(emb[(net, 'auto', k - 1)], emb[(net, 'auto', k)], gate)
        for i, j in m.items():
            votes_g[(i, j)] = votes_g.get((i, j), 0) + 1
    res['bt_fused_ens'] = {i: j for (i, j), v in votes.items() if v >= 5}
    res['bt_fused_ens_gated'] = {i: j for (i, j), v in votes_g.items() if v >= 5}
    srt = np.sort(cos0, axis=1)
    sel = R.boundary == k
    for idx in R.index[sel]:
        i = la.index(int(R.at[idx, 'label']))
        for col, m in res.items():
            R.at[idx, col] = lb[m[i]] if i in m else -1
        R.at[idx, 'bt_ens_votes'] = max([v for (a, _), v in votes.items() if a == i], default=0)
        R.at[idx, 'bt_margin'] = srt[i, 1] - srt[i, 0]
    print(f'boundary {k}: ' + ', '.join(f'{c} {len(m)}' for c, m in res.items()), flush=True)
R.to_csv(HERE / f'reid_{tag}.csv', index=False)

M = ['iou', 'superglue', 'direct', 'bt_img', 'bt_fused', 'bt_fused_ens', 'bt_fused_ens_gated']
print('\nagreement with IoU / with SuperGlue (same partner among masks linked by both; n both)')
for k, g in R.groupby('boundary'):
    s = f'  {k}:'
    for m in M[3:]:
        both_i = (g.iou >= 0) & (g[m] >= 0)
        both_s = (g.superglue >= 0) & (g[m] >= 0)
        s += (f' {m} {(g[m] >= 0).sum()}: iou {np.mean(g.iou[both_i] == g[m][both_i]):.2f} ({both_i.sum()}),'
              f' sg {np.mean(g.superglue[both_s] == g[m][both_s]):.2f};')
    print(s)
