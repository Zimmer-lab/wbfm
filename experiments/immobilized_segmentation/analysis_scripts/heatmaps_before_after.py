"""
Side-by-side heatmaps of step-4 traces before vs after the z-tracking fix, computed identically from the raw
red_traces.h5 files (the pipeline's own heatmap.png from before the fix was overwritten by the rerun).

    python -I heatmaps_before_after.py OUT_FOLDER LABEL=BEFORE_H5,AFTER_H5 [...]

Traces: intensity with left-out masks (area 0) as missing -> dF/F50 (F / median - 1) -> rolling mean over 3 volumes.
Rows are ordered per panel by hierarchical clustering of correlations (neuron identities are not matched between
runs, since step 1 was rerun). Grey = missing (twitch-gated / not matched). Same colour scale in both panels.
Marks above each panel: volumes where > 5% of neurons step simultaneously (trace_checks.step_fraction).
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trace_checks import load_raw, step_fraction


def processed(fname):
    F = load_raw(fname)
    F = F.loc[:, F.notna().mean() > 0.5]
    X = (F / F.median() - 1).rolling(3, center=True, min_periods=1).mean()
    return F, X


def order(X):
    C = X.fillna(X.mean()).corr().fillna(0).values
    return leaves_list(linkage(1 - C[np.triu_indices(len(C), 1)], 'average'))


def main(out, pairs):
    os.makedirs(out, exist_ok=True)
    for lab, fnames in pairs:
        runs = [processed(f) for f in fnames]
        vmax = max(np.nanpercentile(np.abs(X.values), 98) for _, X in runs)
        fig, axes = plt.subplots(2, len(runs), figsize=(9 * len(runs), 7), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1, 8]), squeeze=False)
        for j, ((F, X), name) in enumerate(zip(runs, ['before z fix', 'after z fix'])):
            frac = step_fraction(F)
            axes[0, j].plot(frac.index, frac.values, lw=0.7, color='k')
            axes[0, j].axhline(0.05, color='r', lw=0.5, ls='--')
            axes[0, j].set_ylim(0, max(0.3, float(frac.max()) * 1.05))
            axes[0, j].set_ylabel('step frac')
            axes[0, j].set_title(f"{lab}: {name}  ({X.shape[1]} neurons, {int((frac > 0.05).sum())} step vols)")
            cmap = plt.get_cmap('RdBu_r').copy()
            cmap.set_bad('0.75')
            im = axes[1, j].imshow(X.iloc[:, order(X)].T.values, aspect='auto', cmap=cmap, vmin=-vmax, vmax=vmax,
                                   interpolation='nearest')
            axes[1, j].set_xlabel('volume')
            axes[1, j].set_ylabel('neuron (clustered)')
        fig.colorbar(im, ax=axes[1, :].tolist(), label='dF/F50', fraction=0.02)
        fname = os.path.join(out, lab.replace('/', '_') + '.png')
        fig.savefig(fname, dpi=110)
        plt.close(fig)
        print('saved', fname)


if __name__ == '__main__':
    main(sys.argv[1], [(a.split('=')[0], a.split('=')[1].split(',')) for a in sys.argv[2:]])
