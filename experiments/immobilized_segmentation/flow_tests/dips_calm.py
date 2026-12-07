"""Dimming in motion volumes against a calm baseline: per neuron, F / median of F over calm volumes (model-free speed
below its median) within +-150 volumes; dips < 0.85, < 0.7. Rates in calm vs fast (top 10% speed) volumes.
    python -I dips_calm.py LABEL TRACES_H5 MOTION_NPZ"""
import sys, warnings
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
label, f, mf = sys.argv[1:4]
d = pd.read_hdf(f); A = d.xs('area', axis=1, level=1); F = d.xs('intensity_image', axis=1, level=1).where(A > 0)
F = F[F.columns[F.notna().mean() > 0.5]]
sp = np.load(mf)['speed'][:len(F)]
calm = sp < np.nanmedian(sp); fast = sp >= np.nanpercentile(sp, 90)
Fc = F.where(pd.Series(calm, index=F.index), axis=0)
base = Fc.rolling(301, center=True, min_periods=30).median()
rel = (F / base).values
out = []
for nm, m in (('calm', calm), ('fast', fast)):
    r = rel[m]; ok = np.isfinite(r)
    out.append(f"{nm}: <0.85 {np.mean(r[ok] < 0.85) * 100:.2f}%, <0.7 {np.mean(r[ok] < 0.7) * 100:.2f}% (present {np.isfinite(F.values[m]).mean():.2f})")
print(f"{label:8s} {f.split('/')[-3][11:40] if 'versions' not in f else f.split('/')[-4][11:40]}: " + ' | '.join(out))
