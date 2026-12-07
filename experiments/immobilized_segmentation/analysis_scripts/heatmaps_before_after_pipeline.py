"""
Before vs after the z-tracking fix, using the pipeline's paper traces (exactly what step 4 caches as paper_traces.h5):
ProjectData.calc_default_traces(**paper_trace_settings(single_channel)), i.e. for single-channel projects bleach-corrected
dF/F (df_over_f_50) instead of dR/R, with all other paper preprocessing unchanged (background subtraction, outlier
removal, rolling mean, tracking-failure / PPCA-manifold NaNs, min_nonnan 0.75, NaN interpolation, physical time).
Two-channel projects (cmos_dual) use the paper default dR/R.

The traces are computed directly (not via the paper_traces cache files). "after" is checked against the project's
cached 4-traces/paper_traces.h5. "before" = a separate ProjectData of the same project with red/green_traces.h5 swapped
for before_z_fix/ (with the loader's 0 -> NaN conversion) and its disk cache turned off (so its PPCA outlier matrix is
computed from the before traces). One approximation: the tracking-failure volumes (dips in the number of masks per
volume, from the segmentation metadata) come from the current run for both, as the old metadata was overwritten; these
dips are the twitch-gated volumes, which do not depend on the z tracking.

Also reports the gap fraction of the no-interpolation variant (paper_traces_no_interpolation settings), since the
plotted traces interpolate over left-out masks.

    python -I heatmaps_before_after_pipeline.py OUT_FOLDER LABEL=PROJECT_CONFIG [...]      (REPO env var: code)
"""
import os
import sys
import logging
import shutil
import tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list

sys.path.insert(0, os.environ.get('REPO', '/home/charles/Current_work/repos/dlc_for_wbfm'))
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.general.utils_paper import paper_trace_settings

logging.disable(logging.WARNING)


def paper_traces(p, interpolate=True):
    opt = paper_trace_settings(single_channel=p.is_single_channel)
    if not interpolate:
        opt['interpolate_nan'] = False
        opt['nan_using_ppca_manifold'] = False
    return p.calc_default_traces(**opt), opt['channel_mode']


def order(df):
    C = df.fillna(df.mean()).corr().fillna(0).values
    return leaves_list(linkage(1 - C[np.triu_indices(len(C), 1)], 'average'))


def main(out, items):
    os.makedirs(out, exist_ok=True)
    for lab, cfg in items:
        p = ProjectData.load_final_project_data(cfg, verbose=0)
        after, mode = paper_traces(p)
        after_gaps = paper_traces(p, interpolate=False)[0].isna().values.mean()
        cached = os.path.join(os.path.dirname(cfg), '4-traces', 'paper_traces.h5')
        check = ''
        if os.path.exists(cached):
            c = pd.read_hdf(cached)
            same = c.shape == after.shape and np.allclose(c.values, after.values, equal_nan=True, atol=1e-6)
            check = 'matches cached paper_traces.h5' if same else f'DIFFERS from cached paper_traces.h5 {c.shape}'
        bz = os.path.join(os.path.dirname(cfg), 'before_z_fix')
        red = pd.read_hdf(os.path.join(bz, 'red_traces.h5')).replace(0, np.nan)
        g = os.path.join(bz, 'green_traces.h5')
        green = pd.read_hdf(g).replace(0, np.nan) if (os.path.exists(g) and not p.is_single_channel) else red.copy()
        # A separate ProjectData: trace calculations are memoized per object (lru_cache on calc_raw_traces), and no
        # disk cache: the PPCA outlier matrix (.cache/invalid_indices.npy) belongs to the current (after) traces
        pb = ProjectData.load_final_project_data(cfg, verbose=0)
        tmp_cache = tempfile.mkdtemp(prefix='before_cache_', dir='/dev/shm')
        dc = pb.data_cacher
        dc.__class__ = type('BeforeCache', (type(dc),), {'cache_dir': property(lambda self: tmp_cache)})
        assert pb.data_cacher.invalid_indices_cache_fname().startswith(tmp_cache)
        pb.red_traces, pb.green_traces = red, green
        before, _ = paper_traces(pb)
        before_gaps = paper_traces(pb, interpolate=False)[0].isna().values.mean()
        shutil.rmtree(tmp_cache, ignore_errors=True)
        if before.shape == after.shape and np.allclose(before.values, after.values, equal_nan=True):
            check += ' | WARNING: before == after'
        both = np.concatenate([before.values.ravel(), after.values.ravel()])
        vmin, vmax = 2 * np.nanquantile(both, 0.1), 2 * np.nanquantile(both, 0.95)   # as make_heatmap_using_project
        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        for ax, df, gaps, name in zip(axes, [before, after], [before_gaps, after_gaps], ['before z fix', 'after z fix']):
            t = df.index.values
            im = ax.imshow(df.iloc[:, order(df)].T.values, aspect='auto', cmap='jet', vmin=vmin, vmax=vmax,
                           interpolation='nearest', extent=[t[0], t[-1], df.shape[1], 0])
            ax.set_title(f"{lab}: {name}\n{df.shape[1]} neurons in paper traces; "
                         f"{100 * gaps:.1f}% of values interpolated")
            ax.set_xlabel('time (s)')
            ax.set_ylabel('neuron (clustered per panel)')
        fig.colorbar(im, ax=axes.tolist(), label=f'paper traces: {mode}', fraction=0.02)
        fname = os.path.join(out, lab.replace('/', '_') + '.png')
        fig.savefig(fname, dpi=110)
        plt.close(fig)
        print(f"saved {fname} | {mode} | before {before.shape} after {after.shape} | {check}", flush=True)


if __name__ == '__main__':
    main(sys.argv[1], [tuple(a.split('=', 1)) for a in sys.argv[2:]])
