"""Placement check v2 (after review): 1:1 matching (Hungarian, max 3 px xy and 1.5 planes), precision / recall and the
distance distribution of matched pairs, with
  - a floor: StarDist on volume t vs on t+1 for the calm volumes (detector jitter + real motion in one volume),
  - a null: a variant's placements of volume t+20 scored against the detections of t (chance level at this density).
  floor PROJECT: StarDist on t+1 for the calm volumes of placement/<name>_det.npz -> placement/<name>_det_next.npz
  score PROJECT LABEL:TRACES_H5 ...  -> placement/scores2.csv
"""
import sys, os, warnings
from pathlib import Path
import numpy as np
warnings.simplefilter('ignore')
OUT = Path(__file__).parent / 'placement'
SC = np.array([2.0, 1.0, 1.0])     # z in planes x2: 1.5 planes ~ 3 px


def match(a, b, max_xy=3.0, max_z=1.5):
    """1:1 matching of points a (n, 3) and b (m, 3) (z, row, col); returns index pairs and xy distances."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree
    if not len(a) or not len(b):
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    tb = cKDTree(b * SC)
    pairs = tb.query_ball_point(a * SC, r=np.hypot(max_xy, max_z * SC[0]))
    rows, cols, cost = [], [], []
    for i, js in enumerate(pairs):
        for j in js:
            dxy = np.linalg.norm(a[i, 1:] - b[j, 1:]); dz = abs(a[i, 0] - b[j, 0])
            if dxy <= max_xy and dz <= max_z:
                rows.append(i); cols.append(j); cost.append(dxy + dz)
    if not rows:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching
    rows, cols, cost = np.array(rows), np.array(cols), np.array(cost)
    # dense assignment on the touched sub-problem (small)
    ui, ri = np.unique(rows, return_inverse=True); uj, cj = np.unique(cols, return_inverse=True)
    M = np.full((len(ui), len(uj)), 1e6); M[ri, cj] = cost
    r, c = linear_sum_assignment(M)
    ok = M[r, c] < 1e6
    ia, ib = ui[r[ok]], uj[c[ok]]
    return ia, ib, np.linalg.norm(a[ia, 1:] - b[ib, 1:], axis=1)


def video_of(P):
    import yaml
    f = yaml.safe_load(open(P / 'dat/preprocessing_config.yaml'))['preprocessed_red_fname']
    if not os.path.exists(f):
        c = yaml.safe_load(open(P / 'project_config.yaml'))['subfolder_configs']['preprocessing'].strip()
        f = str(Path(c).parent / Path(f).name)
    return f


def floor(P):
    from csbdeep.utils import normalize
    from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
    from wbfm.utils.segmentation.util.utils_pipeline import initialize_stardist_model
    D = np.load(OUT / f'{P.name}_det.npz')
    video = zarr_reader_folder_or_zipstore(video_of(P))
    model = initialize_stardist_model('students_and_lukas_3d_zarr', verbose=0)
    out = {}
    for t in D['calm']:
        t1 = int(t) + 1
        if t1 >= video.shape[0]:
            continue
        _, det = model.predict_instances(normalize(np.asarray(video[t1]).astype(np.float32), 1, 99.8, axis=(0, 1, 2)), show_tile_progress=False)
        out[f't{int(t)}'] = np.concatenate([np.asarray(det['points'], np.float32), np.asarray(det['prob'], np.float32)[:, None]], 1)
    np.savez(OUT / f'{P.name}_det_next.npz', **out)
    print(P.name[:45], 'floor detections done', len(out), flush=True)


def placed(X, t):
    if t < 0 or t >= len(X['z']):
        return np.zeros((0, 3))
    pl = np.stack([X['z'].iloc[t].values, X['x'].iloc[t].values, X['y'].iloc[t].values], 1)
    return pl[np.isfinite(pl).all(1)]


def stats(pairs_list, n_a, n_b):
    d = np.concatenate([p for p in pairs_list]) if pairs_list else np.zeros(0)
    na, nb = sum(n_a), sum(n_b)
    return dict(precision=round(len(d) / max(na, 1), 3), recall=round(len(d) / max(nb, 1), 3),
                d_med=round(float(np.median(d)), 2) if len(d) else np.nan, d_p90=round(float(np.percentile(d, 90)), 2) if len(d) else np.nan,
                frac_gt2=round(float((d > 2).mean()), 3) if len(d) else np.nan)


def score(P, variants):
    import pandas as pd
    D = np.load(OUT / f'{P.name}_det.npz')
    rows = []
    nx = OUT / f'{P.name}_det_next.npz'
    if nx.exists():
        Dn = np.load(nx); dd, na, nb = [], [], []
        for t in D['calm']:
            k = f't{int(t)}'
            if k not in Dn.files:
                continue
            a = D[k]; b = Dn[k]; a = a[a[:, 3] >= 0.6][:, :3]; b = b[b[:, 3] >= 0.6][:, :3]
            _, _, d = match(a, b); dd.append(d); na.append(len(a)); nb.append(len(b))
        r = dict(rec=P.name[11:45], label='floor: StarDist t vs t+1', stratum='calm', **stats(dd, na, nb)); rows.append(r); print(r, flush=True)
    for arg in variants:
        label, f = arg.split(':', 1)
        d = pd.read_hdf(f)
        A = d.xs('area', axis=1, level=1)
        X = {c: d.xs(c, axis=1, level=1).where(A > 0) for c in ('z', 'x', 'y')}
        for stratum in ('fast', 'calm'):
            for null in (False, True):
                dd, na, nb = [], [], []
                for t in D[stratum]:
                    det = D[f't{int(t)}']; det = det[det[:, 3] >= 0.6][:, :3]
                    pl = placed(X, int(t) + (20 if null else 0))
                    if not len(pl) or int(t) >= len(d):
                        continue
                    _, _, dist = match(pl, det); dd.append(dist); na.append(len(pl)); nb.append(len(det))
                r = dict(rec=P.name[11:45], label=label + (' (null: t+20)' if null else ''), stratum=stratum, n_placed=round(np.mean(na), 1) if na else np.nan, **stats(dd, na, nb))
                rows.append(r); print(r, flush=True)
    out = OUT / 'scores2.csv'
    pd.DataFrame(rows).to_csv(out, mode='a', header=not out.exists(), index=False)


if __name__ == '__main__':
    mode, P = sys.argv[1], Path(sys.argv[2])
    floor(P) if mode == 'floor' else score(P, sys.argv[3:])
