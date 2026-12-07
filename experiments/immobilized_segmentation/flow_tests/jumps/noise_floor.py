"""Is big_steps (|log| of 3-volume medians before/after > 0.05) driven by noise? Per recording: the metric on the real
traces, on a noise-only surrogate (31-volume running median of the trace x exp(Gaussian with the neuron's own
per-volume noise, from the MAD of first differences)), and on the real traces with volumes shuffled inside 10-volume
blocks (keeps noise and slow level, destroys sharp steps only partly). Also the per-neuron step rate vs noise.
    python -I noise_floor.py  -> noise_floor.csv"""
import sys, glob, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
F1 = Path('/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests/final1')
OUT = Path(__file__).parent

def load(f):
    d = pd.read_hdf(f); A = d.xs('area', axis=1, level=1)
    F = d.xs('intensity_image', axis=1, level=1).astype(float).where(A > 0)
    return F, A.where(A > 0)

def steps(F, k=3):
    pre = F.rolling(k, min_periods=k).median()
    post = F[::-1].rolling(k, min_periods=k).median()[::-1].shift(-1)
    return np.abs(np.log(post / pre))

def pct(S, th=.05):
    return 100 * float((S > th).sum().sum() / max(S.notna().sum().sum(), 1))

rows = []
rng = np.random.default_rng(0)
for P in sorted(F1.glob('20*')):
    F, A = load(P / '4-traces/red_traces.h5')
    keep = F.columns[F.notna().mean() >= .5]; F = F[keep]; A = A[keep]
    L = np.log(F)
    sig = (L.diff().abs().median() * 1.4826 / np.sqrt(2))
    smooth = F.rolling(31, center=True, min_periods=5).median()
    sur = smooth * np.exp(rng.standard_normal(F.shape) * sig.values[None])
    sur = sur.where(F.notna())
    # block shuffle
    Fs = F.copy().values
    for a in range(0, len(Fs), 10):
        p = rng.permutation(min(10, len(Fs) - a)); Fs[a:a + len(p)] = Fs[a + p]
    Fs = pd.DataFrame(Fs, index=F.index, columns=F.columns)
    S = steps(F); Ssur = steps(sur); Ssh = steps(Fs)
    Mean = F / A  # mean intensity
    per = (S > .05).sum() / S.notna().sum()
    r = dict(rec=P.name[11:45], n=len(keep), big_steps=pct(S), big_steps_noise_surrogate=pct(Ssur), big_steps_mean_int=pct(steps(Mean)),
             big10=pct(S, .1), big10_sur=pct(Ssur, .1), sigma_med=float(sig.median()), sigma_p90=float(sig.quantile(.9)),
             corr_rate_sigma=float(np.corrcoef(per.values, sig.values)[0, 1]),
             area_change_frac=float((A.diff().abs() > 0).sum().sum() / A.diff().notna().sum().sum()))
    rows.append(r); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
pd.DataFrame(rows).to_csv(OUT / 'noise_floor.csv', index=False)
