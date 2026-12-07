"""Link the masks of neighbouring segments by re-identification instead of (or in addition to) mask IoU, and compare.
Per boundary (A = segment k-1, B = segment k):
  iou      : the links of the run (segments.npz)
  superglue: the pipeline's global SuperGlue matcher (VGG features + positions) on pairs of frames near the two
             reference frames: (A reference, B reference) and (A volume a0 + j, B volume b0 + j), j = 0, 2, 4, 6, 8;
             a pair (a, b) is a link if matched in >= 4 of the 6 frame pairs
  barlow   : Barlow embeddings (backbone) of every mask, averaged over the 5 volumes nearest its own reference frame
             (positions from its own propagation: accurate there), cosine distance, Hungarian restricted to
             candidates within 20 px (xy, after removing the local median displacement) of the chained position,
             accepted if mutual nearest neighbours within the gate
  direct   : patch matching of the two references (link_analysis.py), B mask within 3 px of the direct position
    python reid_links.py PROJECT_DIR TAG [barlow_model_path]
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
import sys, yaml, pickle, logging
import numpy as np
import pandas as pd
from pathlib import Path
from skimage.measure import regionprops
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow')
sys.path.insert(1, '/home/charles/Current_work/repos/barlow_track')
import torch
torch.set_num_threads(4)
from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore

HERE = Path(__file__).parent
proj, tag = Path(sys.argv[1]), sys.argv[2]
BARLOW = sys.argv[3] if len(sys.argv) > 3 else \
    '/lisc/data/scratch/neurobiology/zimmer/wbfm/TrainedBarlow/c_tropicalis_immob_pinky/resnet50.pth'
DEVICE = 'cpu'
rs = proj / '1-segmentation/reference_segmentation'
pc = yaml.safe_load(open(proj / 'dat/preprocessing_config.yaml'))
vf = pc['preprocessed_red_fname']
V = zarr_reader_folder_or_zipstore(vf if vf.startswith('/') else str(proj / vf))
ALPHA = float(pc.get('alpha_red') or 0.0236)
S = np.load(rs / 'segments.npz')
bounds = S['bounds']
J = [0, 2, 4, 6, 8]


def load_seg(k):
    d = rs / f'segment_{k:02d}'
    ms = np.load(d / 'mask_shifts.npz')
    mo = np.load(d / 'motion.npz')
    masks = np.load(d / 'masks_ref.npy')
    props = {p.label: p for p in regionprops(masks)}
    labels = [int(l) for l in ms['labels']]
    anchor = str(mo['anchor']) if 'anchor' in mo.files else 'start'
    start, end = int(mo['start']), int(mo['end'])
    shifts = ms['shifts']
    # volumes nearest the reference frame: where the masks barely move (median |shift| smallest)
    a0 = int(np.argmin(np.nanmedian(np.linalg.norm(shifts, axis=2), axis=1)[:len(shifts) - 9]))
    return dict(dir=d, ms=ms, start=start, end=end, props=props, labels=labels, ref=np.load(d / 'ref_mean.npy'),
                cent=np.array([props[l].centroid for l in labels]), a0=a0, anchor=anchor)


def positions(Sg, t):
    """(n, 3) z, axis1, axis2 of every mask of segment Sg at absolute volume t."""
    i = t - Sg['start']
    s = Sg['ms']['shifts'][i]
    z = np.nan_to_num(Sg['ms']['shifts_z'][i])
    return Sg['cent'] + np.column_stack([z, s])


# ------------------------------------------------------------------ SuperGlue
from wbfm.utils.general.utils_hardcoded import load_hardcoded_neural_network_paths
from wbfm.utils.nn_utils.superglue import SuperGlueModel, SuperGlueUnpackerWithTemplate
from wbfm.utils.neuron_matching.class_reference_frame import ReferenceFrame
paths = load_hardcoded_neural_network_paths()['tracking_paths']
SG = SuperGlueModel.load_from_checkpoint(os.path.join(paths['model_parent_folder'], paths['global_tracking_model_name']),
                                         map_location=DEVICE, device=DEVICE)
SG.eval()
UNP = SuperGlueUnpackerWithTemplate(project_data=None)


def frame(vol, locs):
    f = ReferenceFrame(frame_ind=0, vol_shape=vol.shape, z_depth=3, alpha_red=ALPHA,
                       _raw_data=np.clip(vol, 0, 65535).astype(np.uint16))
    f.neuron_locs = np.asarray(locs, dtype=float)
    f.copy_neurons_to_keypoints_locs()
    f.encode_neurons_using_2d_network()
    return f


def superglue_pair(f0, f1):
    d0, k0, s0 = UNP.unpack_frame(f0)
    d1, k1, s1 = UNP.unpack_frame(f1)
    sz = torch.tensor((1, 1) + tuple(f0.vol_shape))
    data = UNP.pack_data_dict([], d0, d1, sz, k0, k1, s0, s1)
    data = {k: (v.unsqueeze(0) if torch.is_tensor(v) else torch.tensor(v).unsqueeze(0)) for k, v in data.items()
            if k != 'all_matches'}
    with torch.no_grad():
        out = SG.superglue.match_and_output_list(data)
    return {i: int(m) for i, m, c in out if m >= 0}


# ------------------------------------------------------------------ Barlow
from barlow_track.utils.barlow import load_barlow_model, Transform
from barlow_track.utils.data_loading import get_3d_crop_using_bbox_or_centroid
from barlow_track.utils.utils_tracking import get_target_size_from_args
_gpu, BM, bargs = load_barlow_model(BARLOW)
BM = BM.to(DEVICE).eval()
TSZ = get_target_size_from_args(bargs)
NORM = Transform().final_normalization_no_copy


def barlow_embed(vol, locs):
    crops = []
    for z, x, y in locs:
        dat, _ = get_3d_crop_using_bbox_or_centroid([z, x, y, z, x, y], (1,) + vol.shape, TSZ, vol)
        crops.append(dat.astype(float))
    # as NeuronImageWithGTDataset: the crops of one volume are normalized together
    crops = NORM(torch.as_tensor(np.stack(crops), dtype=torch.float32))
    with torch.no_grad():
        x = crops[:, None].to(DEVICE)
        e = torch.cat([BM.backbone(x[i:i + 64]) for i in range(0, len(x), 64)])
    e = e.cpu().numpy().reshape(len(locs), -1)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


rows, link_rows = [], []
for k in range(1, len(bounds)):
    A, B = load_seg(k - 1), load_seg(k)
    la, lb = A['labels'], B['labels']
    links_iou = {int(a): int(b) for a, b, _ in S[f'links_{k:02d}']}
    ov = list(range(bounds[k][2], bounds[k - 1][3]))
    tm = ov[len(ov) // 2]
    # SuperGlue votes
    votes = {}
    pairs = [(A['ref'], A['cent'], B['ref'], B['cent'])]
    for j in J:
        ta, tb = A['start'] + A['a0'] + j, B['start'] + B['a0'] + j
        pairs.append((np.asarray(V[ta]).astype(np.float32), positions(A, ta),
                      np.asarray(V[tb]).astype(np.float32), positions(B, tb)))
    embA, embB = [], []
    for n, (va, pa, vb, pb) in enumerate(pairs):
        m = superglue_pair(frame(va, pa), frame(vb, pb))
        for i, jj in m.items():
            votes[(la[i], lb[jj])] = votes.get((la[i], lb[jj]), 0) + 1
        if n > 0:
            embA.append(barlow_embed(va, pa))
            embB.append(barlow_embed(vb, pb))
    links_sg = {a: b for (a, b), v in votes.items() if v >= 4}
    # Barlow: mean embedding near each reference frame, position-gated Hungarian
    eA = np.mean(embA, 0)
    eA /= np.linalg.norm(eA, axis=1, keepdims=True)
    eB = np.mean(embB, 0)
    eB /= np.linalg.norm(eB, axis=1, keepdims=True)
    pA, pB = positions(A, tm), positions(B, tm)
    dxy = np.linalg.norm(pA[:, None, 1:] - pB[None, :, 1:], axis=2)
    cos = 1 - eA @ eB.T
    gate = dxy <= 20
    cost = np.where(gate, cos, 10.0)
    r, c = linear_sum_assignment(cost)
    nnA = np.where(gate, cos, np.inf).argmin(1)
    nnB = np.where(gate, cos, np.inf).argmin(0)
    links_bt = {la[i]: lb[j] for i, j in zip(r, c) if gate[i, j] and nnA[i] == j and nnB[j] == i}
    # direct matches from link_analysis
    D = pd.read_csv(HERE / f'link_{tag}_masks.csv')
    Dk = D[(D.boundary == k) & (D.side == 'A')].set_index('label')
    links_dir = {int(l): int(r_.nn_direct_label) for l, r_ in Dk.iterrows()
                 if r_.direct_ncc >= 0.6 and r_.nn_direct_xy <= 3 and abs(r_.nn_direct_dz) <= 2.5}
    meth = dict(iou=links_iou, superglue=links_sg, barlow=links_bt, direct=links_dir)
    for a in la:
        rr = dict(boundary=k, label=a, **{m: v.get(a, -1) for m, v in meth.items()},
                  sg_votes=max([v for (x, _), v in votes.items() if x == a], default=0),
                  chain_err=Dk.chain_err.get(a, np.nan), direct_ncc=Dk.direct_ncc.get(a, np.nan))
        ia = la.index(a)
        if rr['iou'] >= 0:
            rr['barlow_cos_iou_pair'] = cos[ia, lb.index(rr['iou'])]
        rows.append(rr)
    print(f'boundary {k}: links iou {len(links_iou)}, superglue {len(links_sg)}, barlow {len(links_bt)}, '
          f'direct {len(links_dir)} (of {len(la)} / {len(lb)} masks)', flush=True)
    pickle.dump(dict(votes=votes, cos=cos, dxy=dxy, la=la, lb=lb), open(HERE / f'reid_{tag}_b{k}.pkl', 'wb'))

R = pd.DataFrame(rows)
R.to_csv(HERE / f'reid_{tag}.csv', index=False)
M = ['iou', 'superglue', 'barlow', 'direct']
print('\nper boundary: links per method; pairwise agreement = same partner among masks linked by both (n both)')
for k, g in R.groupby('boundary'):
    s = f'  {k}: ' + ', '.join(f'{m} {(g[m] >= 0).sum()}' for m in M)
    for i, m1 in enumerate(M):
        for m2 in M[i + 1:]:
            both = (g[m1] >= 0) & (g[m2] >= 0)
            s += f'; {m1}/{m2} {np.mean(g[m1][both] == g[m2][both]):.2f} ({both.sum()})'
    print(s)
# consensus classes of IoU links and of the masks IoU left unlinked
print('\nIoU links: confirmed by >= 1 re-ID method (superglue / barlow) / contradicted (a re-ID method links A to a '
      'different B) / no re-ID opinion')
for k, g in R.groupby('boundary'):
    L = g[g.iou >= 0]
    conf = (L.superglue == L.iou) | (L.barlow == L.iou)
    contra = ((L.superglue >= 0) & (L.superglue != L.iou)) | ((L.barlow >= 0) & (L.barlow != L.iou))
    both_contra = (L.superglue >= 0) & (L.superglue != L.iou) & (L.barlow >= 0) & (L.barlow != L.iou)
    agree_reid = both_contra & (L.superglue == L.barlow)
    U = g[g.iou < 0]
    rec_sg = U.superglue >= 0
    rec_both = rec_sg & (U.superglue == U.barlow)
    print(f'  {k}: IoU {len(L)}: confirmed {conf.sum()}, contradicted {contra.sum()} (by both re-ID {both_contra.sum()}, '
          f'both re-ID agree on the other partner {agree_reid.sum()}), no opinion {(~conf & ~contra).sum()}; '
          f'unlinked by IoU {len(U)}: superglue links {rec_sg.sum()}, superglue+barlow agree {rec_both.sum()}')
