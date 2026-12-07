"""blend2 vs carry3 per project: summary rows, same-neuron paired steps, carried neurons' step rates in carried vs native
parts. python -I carry_summary.py PROJECT ..."""
import sys, warnings; warnings.simplefilter('ignore')
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from compare_methods import big_steps
v = pd.read_csv(Path(__file__).parent / 'rep_summary_versions.csv')
for P in map(Path, sys.argv[1:]):
    s = np.load(P / 'versions/carry3/segments.npz'); K = len(s['bounds'])
    per_run = {k: set(s[f'carried_{k:02d}'][:, 1].tolist()) for k in range(K) if f'carried_{k:02d}' in s.files}
    cg = set().union(*per_run.values()) if per_run else set()
    def load(tag):
        d = pd.read_hdf(P / 'versions' / tag / 'red_traces.h5'); A = d.xs('area', axis=1, level=1)
        return d.xs('intensity_image', axis=1, level=1).astype(float).where(A > 0)
    Fb, Fc = load('blend2'), load('carry3')
    same = [c for c in Fb.columns if c in Fc.columns and Fb[c].notna().mean() >= .5 and Fc[c].notna().mean() >= .5]
    cn = [c for c in Fc.columns if int(c.split('_')[1]) in cg]
    pre = Fc[cn].rolling(3, min_periods=3).median(); post = Fc[cn][::-1].rolling(3, min_periods=3).median()[::-1].shift(-1)
    st = (np.abs(np.log(post / pre)) > .05).values; valid = (post / pre).notna().values
    inrun = np.zeros(st.shape, bool)
    for k, (a, b) in enumerate(s['ranges']):
        for j, n in enumerate(cn):
            if int(n.split('_')[1]) in per_run.get(k, set()): inrun[a:b, j] = True
    r = v[v.recording.str[:25] == P.name[11:].replace('oh20916_', '')[:25]].set_index('version')
    g = lambda t, c: r.loc[t, c] if t in r.index else np.nan
    print(f"{P.name[11:45]:36s} valid90 {g('blend2','n_valid90_flow')}->{g('carry3','n_valid90_flow')} | big steps all {g('blend2','big_steps_flow')}->{g('carry3','big_steps_flow')}"
          f" matched {g('blend2','big_steps_matched_flow')}->{g('carry3','big_steps_matched_flow')} | same {len(same)} neurons {big_steps(Fb[same]):.3f}->{big_steps(Fc[same]):.3f}"
          f" | carried neurons {len(cn)}: steps carried {100*st[inrun&valid].mean():.2f}% native {100*st[~inrun&valid].mean():.2f}%"
          f" | xtalk {g('blend2','xtalk_flow')}->{g('carry3','xtalk_flow')} switch p90 {g('carry3','switch_step_p90')} (ctrl {g('carry3','ctrl_step_p90')})")
