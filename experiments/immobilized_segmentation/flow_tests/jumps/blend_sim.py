"""Final-trace effect of fractional placement: crossfade (segment_blend_weights) the per-run round / frac / dil sums
of consecutive runs 0..K (frac_test npz) over the volumes they cover completely, and compare big_steps (as
compare_variants: 3-volume medians, |log| > 0.05, neurons present >= 50%) with the step-4 trace there.
    python -I blend_sim.py PROJECT K"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2_snap_final1')
from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import segment_blend_weights
J = Path(__file__).parent; P = Path(sys.argv[1]); K = int(sys.argv[2])
s = np.load(P / '1-segmentation/reference_segmentation/segments.npz'); b = s['bounds']
w = segment_blend_weights(b, s['ranges'], int(s['n_total']))
T = int(b[K][3]) if K == len(b) - 1 else int(b[K + 1][2])   # volumes covered only by runs 0..K
d = pd.read_hdf(P / '4-traces/red_traces.h5'); A = d.xs('area', axis=1, level=1)
Ffin = d.xs('intensity_image', axis=1, level=1).astype(float).where(A > 0).iloc[:T]
def steps(F, k=3):
    pre = F.rolling(k, min_periods=k).median(); post = F[::-1].rolling(k, min_periods=k).median()[::-1].shift(-1)
    return np.abs(np.log(post / pre))
def pct(F):
    F = F[F.columns[F.notna().mean() >= .5]]; S = steps(F); return round(100 * float((S > .05).sum().sum() / S.notna().sum().sum()), 3), F.shape[1]
out = {}
for v in ('round', 'frac', 'dil'):
    num = pd.DataFrame(0.0, index=range(T), columns=Ffin.columns); den = num.copy()
    for k in range(K + 1):
        fz = np.load(J / 'frac' / f'{P.name}_run{k:02d}.npz'); t0 = int(fz['t0']); lut = s[f'global_of_{k:02d}']
        names = {int(c.split('_')[-1]): c for c in Ffin.columns}
        for j, lab in enumerate(fz['labels']):
            n = names.get(int(lut[lab]))
            if n is None: continue
            x = fz[v][:, j]; tt = np.arange(t0, min(t0 + len(x), T)); x = x[:len(tt)]
            ww = w[k, tt] * np.isfinite(x)
            num.loc[tt, n] += np.nan_to_num(x) * ww; den.loc[tt, n] += ww
    out[v] = (num / den).where(den > 0)
cols = [c for c in Ffin.columns if out['round'][c].notna().mean() >= .5]
print(P.name[11:40], f'volumes 0-{T}, neurons {len(cols)} (own masks of runs 0..{K} present >= 50%)')
print('  step-4 final traces, same neurons:', pct(Ffin[cols]))
for v in out:
    print(f'  blended {v}:', pct(out[v][cols]))
