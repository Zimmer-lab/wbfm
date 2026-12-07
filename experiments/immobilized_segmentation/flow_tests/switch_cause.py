"""Trace steps at the segment switches by cause, straight from the stitched label video and the red data (no step 4).
For every switch c (and a control at c+37): per label, its sum of red over the mask in volumes c-5..c+4; step =
|log(median after / median before)|. Category from the voxels at c-1 vs c:
    same    identical voxels
    shift   same voxel count, translated
    area    voxel count differs (overlap / gap / edge / other shape)
'stable' = the mask did not change within c-5..c-1 nor within c..c+4 (else movement inside the windows mixes in).
    python -I switch_cause.py PROJECT [PROJECT ...]   -> prints a table, appends switch_cause.csv"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd, zarr, yaml

OUT = Path(__file__).parent / 'switch_cause.csv'


def red_of(p):
    f = yaml.safe_load(open(Path(p) / 'dat' / 'preprocessing_config.yaml'))['preprocessed_red_fname']
    if not os.path.exists(f):   # projects whose preprocessing lives in another project (project_config 'preprocessing')
        c = yaml.safe_load(open(Path(p) / 'project_config.yaml'))['subfolder_configs']['preprocessing'].strip()
        f = str(Path(c).parent / Path(f).name)
    return zarr.open(zarr.ZipStore(f, mode='r') if f.endswith('.zip') else f, mode='r')


def at(p, red, m, c, kind):
    lab = np.stack([np.asarray(m[t]) for t in range(c - 5, c + 5)])
    img = np.stack([np.asarray(red[t]).astype(np.float64) for t in range(c - 5, c + 5)])
    rows = []
    labels = np.intersect1d(np.unique(lab[4]), np.unique(lab[5]))
    for g in labels[labels > 0]:
        sums, vox = [], []
        for i in range(10):
            idx = np.flatnonzero(lab[i] == g)
            vox.append(idx)
            sums.append(img[i].ravel()[idx].sum() if len(idx) else np.nan)
        sums = np.array(sums)
        if np.isnan(sums).any():
            continue
        a, b = vox[4], vox[5]
        cat = 'same' if np.array_equal(a, b) else ('shift' if len(a) == len(b) else 'area')
        stable = all(np.array_equal(vox[i], vox[4]) for i in range(5)) and all(np.array_equal(vox[i], vox[5]) for i in range(5, 10))
        rows.append(dict(project=Path(p).name[:40], version=os.environ.get("VERSION", ""), switch=c, kind=kind, label=int(g), cat=cat, stable=stable,
                         dn=(len(b) - len(a)) / len(a),
                         step=abs(np.log(np.median(sums[5:]) / np.median(sums[:5])))))
    return rows


for p in sys.argv[1:]:
    R = Path(p) / '1-segmentation' / 'reference_segmentation'
    s = np.load(R / 'segments.npz')
    m = zarr.open(str(Path(p) / '1-segmentation' / 'masks.zarr'), mode='r')
    red = red_of(p)
    T = m.shape[0]
    rows = []
    for r in s['ranges'][1:]:
        c = int(r[0])
        rows += at(p, red, m, c, 'switch')
        if c + 42 < T:
            rows += at(p, red, m, c + 37, 'ctrl')
    d = pd.DataFrame(rows)
    d.to_csv(OUT, mode='a', header=not OUT.exists(), index=False)
    g = d.groupby(['kind', 'cat']).step
    tab = pd.DataFrame(dict(n=g.size(), med=g.median().round(4), p90=g.quantile(.9).round(4),
                            frac_gt5=g.apply(lambda x: (x > .05).mean()).round(3),
                            frac_gt15=g.apply(lambda x: (x > .15).mean()).round(3)))
    print('==', Path(p).name)
    print(tab.to_string())
    st = d[d.stable].groupby(['kind', 'cat']).step
    print('stable only:', {k: (len(v), round(v.median(), 4), round(v.quantile(.9), 4)) for k, v in st})
    # share of all switch steps > 5% by category
    sw = d[d.kind == 'switch']
    big = sw[sw.step > .05]
    print('switch steps > 5% by cat:', big.cat.value_counts().to_dict(), 'of', len(sw), flush=True)
