"""Pool the per-run outputs of cnmf_run.py (cnmf/<recording[:45]>_run<k>.npz, version 5+) per recording.

    python -I cnmf_pool.py [RECORDING_PREFIX ...]      (default: every recording with v5 outputs)

Per recording: the neighbour excess (median correlation of near pairs 8-12 px minus far pairs 15-30 px, <= 1 plane, of
high-passed traces with the field-wide common signal removed; exactly as cnmf_run.excess_boot) pooled over the
recording's runs: the pairs of all runs together (a pair lives in one run; runs overlap by half, so a neuron appears in
about two runs and the pooled pairs are not independent). 90% intervals by a bootstrap that resamples neurons within
each run (pair weight = count_i * count_j), the method differences vs 'sum' paired on the same draws. The traces are
re-derived from the saved sums / demix / cnmf with the same high-pass, use mask and common-signal removal as
cnmf_run.py."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from cnmf_run import pairs, wmedian  # noqa: E402

D = Path(__file__).parent / 'cnmf'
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


def run_pairs(f):
    z = np.load(f)
    use = z['use'].astype(bool)
    pos = z['pos'][use]
    key = {'sum': 'sums', 'demix': 'demix', 'cnmf': 'cnmf'}
    C = {m: pd.DataFrame(no_common(hp(z[key[m]][:, use]))).corr(min_periods=100).values for m in METHODS}
    ni, nj = pairs(pos, 8, 12)
    fi, fj = pairs(pos, 15, 30)
    ok_n = np.all([np.isfinite(C[m][ni, nj]) for m in METHODS], 0)
    ok_f = np.all([np.isfinite(C[m][fi, fj]) for m in METHODS], 0)
    ni, nj, fi, fj = ni[ok_n], nj[ok_n], fi[ok_f], fj[ok_f]
    return dict(K=int(use.sum()), ni=ni, nj=nj, fi=fi, fj=fj,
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
    for _ in range(n_boot):
        wn, wf = [], []
        for r in runs:
            cnt = np.bincount(rng.integers(0, r['K'], r['K']), minlength=r['K']).astype(float)
            wn.append(cnt[r['ni']] * cnt[r['nj']])
            wf.append(cnt[r['fi']] * cnt[r['fj']])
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
        fs = [f for f in fs if 'use' in np.load(f).files]          # version 4+ outputs only
        if not fs:
            continue
        runs = [run_pairs(f) for f in fs]
        res = pooled(runs)
        n_near = sum(len(r['ni']) for r in runs)
        n_far = sum(len(r['fi']) for r in runs)
        print(f'{rec}: {len(fs)} runs, {n_near} near / {n_far} far pairs')
        for m, v in res.items():
            print(f'    {m:12s} {v}')
        rows.append(dict(recording=rec, runs=len(fs), near_pairs=n_near, far_pairs=n_far,
                         **{m: v[0] for m, v in res.items()}, **{m + ' ci': v[1] for m, v in res.items()}))
    pd.DataFrame(rows).to_csv(D / 'pooled.csv', index=False)


if __name__ == '__main__':
    main()
