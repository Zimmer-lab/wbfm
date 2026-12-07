"""Summary of the representative recordings: flow (overlapping middle-anchored segments, shared shapes, contact gap)
vs the batch-7 tiles project each copy was made from. Writes rep_summary.csv.
    python -I rep_summary.py [PROJECT ...]   (default: all of rep_overlap/jobs.txt)"""
import sys, os
sys.path.insert(0, '/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests')
from pathlib import Path
import numpy as np, pandas as pd, yaml
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from compare_methods import metrics, big_steps

D = Path('/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests')
projs = sys.argv[1:] or open(D / 'rep_overlap' / 'jobs.txt').read().split()


def source_of(p):
    c = yaml.safe_load(open(Path(p) / 'dat' / 'preprocessing_config.yaml'))
    return Path(c['preprocessed_red_fname']).parent.parent


def switch_steps(p, F):
    s = np.load(Path(p) / '1-segmentation' / 'reference_segmentation' / 'segments.npz')
    cuts = [int(r[0]) for r in s['ranges'][1:]]
    def st(ts):
        r = [np.abs(np.log(F.iloc[t:t + 5].median() / F.iloc[t - 5:t].median())).dropna() for t in ts if t >= 5]
        r = np.concatenate(r) if r else np.array([np.nan])
        return np.median(r), np.percentile(r, 90)
    return st(cuts), st([c + 37 for c in cuts if c + 42 < len(F)])


rows = []
for p in projs:
    src = source_of(p)
    name = Path(p).name.split('_oh20916_')[0][-5:] + '_' + Path(p).name.split('_oh20916_')[1][:30]
    mt, Ft, pt, kt = metrics(src)
    mf, Ff, pf, kf = metrics(p)
    # matched neurons, both present
    Dm = cdist(pt.loc[kt, ['x', 'y']].values, pf.loc[kf, ['x', 'y']].values)
    Dm[np.abs(pt.loc[kt].z.values[:, None] - pf.loc[kf].z.values[None]) > 1] = 1e6
    r, c = linear_sum_assignment(Dm); ok = Dm[r, c] < 4
    ma, mb = list(kt[r[ok]]), list(kf[c[ok]])
    both = Ft[ma].notna().values & Ff[mb].notna().values
    (sw_med, sw_p90), (ct_med, ct_p90) = switch_steps(p, Ff)
    row = dict(recording=name, n_valid90_tiles=mt['n_valid90'], n_valid90_flow=mf['n_valid90'],
               presence_p05_tiles=mt['presence_p05'], presence_p05_flow=mf['presence_p05'],
               dropout_vols_tiles=mt['n_dropout_vols'], dropout_vols_flow=mf['n_dropout_vols'],
               step_events_tiles=mt['step_events'], step_events_flow=mf['step_events'],
               big_steps_tiles=mt['big_steps'], big_steps_flow=mf['big_steps'], n_matched=len(ma),
               big_steps_matched_tiles=round(big_steps(Ft[ma].where(both)), 3),
               big_steps_matched_flow=round(big_steps(Ff[mb].where(both)), 3),
               xtalk_tiles=mt['xtalk_near'], xtalk_flow=mf['xtalk_near'], xtalk_far_tiles=mt['xtalk_far'],
               xtalk_far_flow=mf['xtalk_far'], links=mf.get('links'), n_global=mf.get('n_global'),
               switch_step_med=round(sw_med, 4), switch_step_p90=round(sw_p90, 4),
               ctrl_step_med=round(ct_med, 4), ctrl_step_p90=round(ct_p90, 4))
    rows.append(row)
    print(row, flush=True)
pd.DataFrame(rows).to_csv(os.environ.get('OUT', str(D / 'rep_summary.csv')), index=False)
