"""Pool the per-run outputs of cnmf_run.py (cnmf/<recording[:45]>_run<k>.npz, version 5+) per recording.

    python -I cnmf_pool.py [RECORDING_PREFIX ...]      (default: every recording with v5 outputs)

Per recording: the neighbour excess (median correlation of near pairs 8-12 px minus far pairs 15-30 px, <= 1 plane, of
high-passed traces with the field-wide common signal removed; exactly as cnmf_run.excess_boot) pooled over the
recording's runs: the pairs of all runs together (a pair lives in one run; a neuron keeps its global identity across
runs and appears in ~5 of them, so the pooled pairs are not independent). 90% intervals by a cluster bootstrap over the
recording's GLOBAL neuron identities (segments.npz global_of_XX): one draw of counts per identity, a pair weighted
count_gi * count_gj in every run that has it; the method differences vs 'sum' paired on the same draws. The weighted
median is the median of the expanded sample (np.median with equal weights). The traces are
re-derived from the saved sums / demix / cnmf with the same high-pass, use mask and common-signal removal as
cnmf_run.py."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from cnmf_run import pairs  # noqa: E402

D = Path(__file__).parent / 'cnmf'
PROJECTS = Path(__file__).parent / 'final1'


def wmedian(x, w):
    """Median of the sample in which x[i] appears w[i] times (non-negative weights; np.median for equal weights):
    the value where the cumulative weight first reaches half, averaged with the next value if it hits half exactly."""
    o = np.argsort(x, kind='stable')
    x, w = np.asarray(x, float)[o], np.asarray(w, float)[o]
    keep = w > 0
    x, w = x[keep], w[keep]
    c = np.cumsum(w)
    h = 0.5 * c[-1]
    i = int(np.searchsorted(c, h, side='left'))
    if c[i] == h and i + 1 < len(x):          # integer weights: exact
        return float(0.5 * (x[i] + x[i + 1]))
    return float(x[i])
METHODS = ('sum', 'demix', 'cnmf')


def hp(X):
    Df = pd.DataFrame(X)
    return (Df - Df.rolling(31, center=True, min_periods=5).median()).values


def no_common(H):
    H = H / np.maximum(np.nanstd(H, 0), 1e-9)
    g = np.nanmean(H, 1)
    g = g - np.nanmean(g)
    fin = np.isfinite(H)
    beta = np.nansum(H * g[:, None], 0) / np.maximum(np.sum(np.where(fin, (g * g)[:, None], 0), 0), 1e-12)
    return H - g[:, None] * beta[None]


def run_pairs(f, global_of):
    z = np.load(f)
    use = z['use'].astype(bool)
    gid = np.asarray(global_of)[z['labels'][use]]                   # local mask label -> global neuron id
    assert (gid > 0).all(), 'mask without a global identity'
    pos = z['pos'][use]
    key = {'sum': 'sums', 'demix': 'demix', 'cnmf': 'cnmf'}
    C = {m: pd.DataFrame(no_common(hp(z[key[m]][:, use]))).corr(min_periods=100).values for m in METHODS}
    ni, nj = pairs(pos, 8, 12)
    fi, fj = pairs(pos, 15, 30)
    ok_n = np.all([np.isfinite(C[m][ni, nj]) for m in METHODS], 0)
    ok_f = np.all([np.isfinite(C[m][fi, fj]) for m in METHODS], 0)
    ni, nj, fi, fj = ni[ok_n], nj[ok_n], fi[ok_f], fj[ok_f]
    return dict(K=int(use.sum()), gid=gid, ni=ni, nj=nj, fi=fi, fj=fj,
                near={m: C[m][ni, nj] for m in METHODS}, far={m: C[m][fi, fj] for m in METHODS})


def pooled(runs, n_boot=2000, seed=0):
    def ex(m, wn, wf):
        near = np.concatenate([r['near'][m] for r in runs])
        far = np.concatenate([r['far'][m] for r in runs])
        return wmedian(near, np.concatenate(wn)) - wmedian(far, np.concatenate(wf))
    ones_n = [np.ones(len(r['ni'])) for r in runs]
    ones_f = [np.ones(len(r['fi'])) for r in runs]
    point = {m: ex(m, ones_n, ones_f) for m in METHODS}
    rng = np.random.default_rng(seed)
    draws = {m: [] for m in METHODS}
    ids = np.unique(np.concatenate([r['gid'] for r in runs]))
    pos_id = {g: i for i, g in enumerate(ids)}
    for r in runs:
        r['gi'] = np.array([pos_id[g] for g in r['gid']])
    G = len(ids)
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        wn, wf = [], []
        for r in runs:
            c = cnt[r['gi']]
            wn.append(c[r['ni']] * c[r['nj']])
            wf.append(c[r['fi']] * c[r['fj']])
        if sum(w.sum() for w in wn) == 0 or sum(w.sum() for w in wf) == 0:
            continue
        for m in METHODS:
            draws[m].append(ex(m, wn, wf))
    out = {}
    for m in METHODS:
        d = np.array(draws[m])
        out[m] = (round(point[m], 3), np.round(np.percentile(d, [5, 95]), 3).tolist())
        if m != 'sum':
            dd = d - np.array(draws['sum'])
            out[m + ' - sum'] = (round(point[m] - point['sum'], 3), np.round(np.percentile(dd, [5, 95]), 3).tolist())
    return out


def main():
    files = sorted(D.glob('*_run*.npz'))
    recs = sorted({f.name.rsplit('_run', 1)[0] for f in files})
    if len(sys.argv) > 1:
        recs = [r for r in recs if any(r.startswith(p) or p in r for p in sys.argv[1:])]
    rows = []
    for rec in recs:
        fs = sorted(D.glob(f'{rec}_run*.npz'), key=lambda f: int(f.stem.rsplit('_run', 1)[1]))
        fs = [f for f in fs if 'use' in np.load(f).files]          # version 4+ (traces as v5; the pool recomputes
        if not fs:                                                 # no_common and the medians itself)
            continue
        proj = [p for p in PROJECTS.glob(rec + '*') if p.is_dir()]
        assert len(proj) == 1, (rec, proj)
        seg = np.load(proj[0] / '1-segmentation/reference_segmentation/segments.npz')
        runs = [run_pairs(f, seg['global_of_%02d' % int(f.stem.rsplit('_run', 1)[1])]) for f in fs]
        res = pooled(runs)
        n_near = sum(len(r['ni']) for r in runs)
        n_far = sum(len(r['fi']) for r in runs)
        n_ids = len(np.unique(np.concatenate([r['gid'] for r in runs])))
        print(f'{rec}: {len(fs)} runs, {n_ids} neurons, {n_near} near / {n_far} far pairs')
        for m, v in res.items():
            print(f'    {m:12s} {v}')
        rows.append(dict(recording=rec, runs=len(fs), near_pairs=n_near, far_pairs=n_far,
                         **{m: v[0] for m, v in res.items()}, **{m + ' ci': v[1] for m, v in res.items()}))
    out = D / ('pooled.csv' if len(sys.argv) == 1 else 'pooled_' + '_'.join(p[:16] for p in sys.argv[1:]) + '.csv')
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == '__main__':
    main()
