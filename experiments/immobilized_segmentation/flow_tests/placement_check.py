"""Independent placement check: StarDist on single raw volumes vs the masks each motion model placed there.
  detect PROJECT [N_MOTION N_CALM]: model-free motion per volume (1 - NCC of DoG MIPs of consecutive volumes, /2,
      after the integer jump offset that maximizes it within +-30 px is NOT removed: jumps count as motion), then
      StarDist (students_and_lukas_3d_zarr, its default thresholds, normalize 1 / 99.8) on the N_MOTION fastest volumes
      (>= 5 apart) and N_CALM random volumes with motion below the median. -> placement/<name>.npz
  score PROJECT LABEL:TRACES_H5 ...: per variant and stratum (motion / calm): placed masks (neurons with a value in
      that volume, centroids x (row), y (col), z of the traces file) with a detection within 3 px xy and 1.5 planes;
      median distance to the nearest detection; detections (prob >= 0.6) with a placed mask within 3 px / 1.5 planes.
      Appends to placement/scores.csv.
"""
import sys, os, warnings
from pathlib import Path
import numpy as np
warnings.simplefilter('ignore')
OUT = Path(__file__).parent / 'placement'


def video_of(P):
    import yaml
    f = yaml.safe_load(open(P / 'dat/preprocessing_config.yaml'))['preprocessed_red_fname']
    if not os.path.exists(f):
        c = yaml.safe_load(open(P / 'project_config.yaml'))['subfolder_configs']['preprocessing'].strip()
        f = str(Path(c).parent / Path(f).name)
    return f


def detect(P, n_motion=15, n_calm=15):
    from scipy import ndimage
    from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
    video = zarr_reader_folder_or_zipstore(video_of(P))
    T = video.shape[0]
    f = OUT / f'{P.name}_motion.npz'
    if f.exists():
        speed = np.load(f)['speed']
    else:
        dog = lambda x: ndimage.gaussian_filter(x, 1) - ndimage.gaussian_filter(x, 3)
        prev = None; speed = np.full(T, np.nan, np.float32)
        for t in range(T):
            m = dog(np.asarray(video[t]).max(0)[::2, ::2].astype(np.float32))
            if prev is not None:
                a = m - m.mean(); b = prev - prev.mean()
                speed[t] = 1 - (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
            prev = m
        np.savez(f, speed=speed)
    print(P.name[:45], 'speed median %.3f p90 %.3f max %.3f' % (np.nanmedian(speed), np.nanpercentile(speed, 90), np.nanmax(speed)), flush=True)
    order = np.argsort(-np.nan_to_num(speed, nan=-1))
    fast = []
    for t in order:
        if all(abs(t - u) >= 5 for u in fast):
            fast.append(int(t))
        if len(fast) >= n_motion:
            break
    rng = np.random.default_rng(0)
    calm_pool = np.flatnonzero(speed < np.nanmedian(speed))
    calm = sorted(rng.choice(calm_pool, min(n_calm, len(calm_pool)), replace=False).tolist())
    from csbdeep.utils import normalize
    from wbfm.utils.segmentation.util.utils_pipeline import initialize_stardist_model
    model = initialize_stardist_model('students_and_lukas_3d_zarr', verbose=0)
    dets = {}
    for t in fast + calm:
        vol = np.asarray(video[t]).astype(np.float32)
        labels, det = model.predict_instances(normalize(vol, 1, 99.8, axis=(0, 1, 2)), show_tile_progress=False)
        dets[t] = np.concatenate([np.asarray(det['points'], np.float32), np.asarray(det['prob'], np.float32)[:, None]], 1)
    np.savez(OUT / f'{P.name}_det.npz', fast=np.array(fast), calm=np.array(calm), speed=speed,
             **{f't{t}': v for t, v in dets.items()})
    print(P.name[:45], 'detections per volume: fast %.0f calm %.0f' % (np.mean([len(dets[t]) for t in fast]), np.mean([len(dets[t]) for t in calm])), flush=True)


def score(P, variants):
    import pandas as pd
    from scipy.spatial import cKDTree
    D = np.load(OUT / f'{P.name}_det.npz')
    rows = []
    for arg in variants:
        label, f = arg.split(':', 1)
        d = pd.read_hdf(f)
        A = d.xs('area', axis=1, level=1)
        X = {c: d.xs(c, axis=1, level=1).where(A > 0) for c in ('z', 'x', 'y')}
        for stratum in ('fast', 'calm'):
            hit, dist, rec, n_pl = [], [], [], []
            for t in D[stratum]:
                det = D[f't{int(t)}']
                if t >= len(d) or len(det) == 0:
                    continue
                pl = np.stack([X['z'].iloc[t].values, X['x'].iloc[t].values, X['y'].iloc[t].values], 1)
                pl = pl[np.isfinite(pl).all(1)]
                n_pl.append(len(pl))
                if not len(pl):
                    continue
                sc = np.array([1 / 1.5 * 3, 1, 1])     # z in planes scaled so 1.5 planes ~ 3 px
                tree = cKDTree(det[:, :3] * sc)
                dd, ii = tree.query(pl * sc)
                ok = (np.abs(det[ii, 0] - pl[:, 0]) <= 1.5) & (np.linalg.norm(det[ii, 1:3] - pl[:, 1:], axis=1) <= 3)
                hit.append(ok.mean()); dist.append(np.median(np.linalg.norm(det[ii, 1:3] - pl[:, 1:], axis=1)))
                good = det[det[:, 3] >= 0.6]
                if len(good):
                    t2 = cKDTree(pl * sc); d2, i2 = t2.query(good[:, :3] * sc)
                    rec.append(((np.abs(pl[i2, 0] - good[:, 0]) <= 1.5) & (np.linalg.norm(pl[i2, 1:] - good[:, 1:3], axis=1) <= 3)).mean())
            r = dict(rec=P.name[11:45], label=label, stratum=stratum, n_vols=len(hit), placed=float(np.mean(n_pl)) if n_pl else np.nan,
                     placed_hit=round(float(np.mean(hit)), 3) if hit else np.nan, med_dist=round(float(np.median(dist)), 2) if dist else np.nan,
                     det_covered=round(float(np.mean(rec)), 3) if rec else np.nan)
            rows.append(r); print(r, flush=True)
    out = OUT / 'scores.csv'
    pd.DataFrame(rows).to_csv(out, mode='a', header=not out.exists(), index=False)


if __name__ == '__main__':
    mode, P = sys.argv[1], Path(sys.argv[2])
    if mode == 'detect':
        detect(P, *[int(x) for x in sys.argv[3:5]])
    else:
        score(P, sys.argv[3:])
