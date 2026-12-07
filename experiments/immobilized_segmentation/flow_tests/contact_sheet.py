"""One PDF of the step-1 max-projection diagnostics (diagnostics/maxproj.png) of every recording in a batch folder,
worst first: the largest gap floor_p10 - single_p10 over its runs (CMOS recordings: read the ratio against its
floor). Page 1: a table of all recordings.   python -I contact_sheet.py BATCH_DIR"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
B = Path(sys.argv[1])
rows = []
for p in sorted(B.glob('2026-*')):
    s = p / '1-segmentation/reference_segmentation/diagnostics/maxproj_summary.csv'
    if not s.exists():
        rows.append(dict(rec=p.name, worst_gap=np.inf, worst_run=None, note='no diagnostics')); continue
    d = pd.read_csv(s)
    gap = d.floor_p10 - d.single_p10
    i = int(gap.idxmax())
    rows.append(dict(rec=p.name, worst_gap=round(float(gap.max()), 3), worst_run=int(d.run[i]),
                     single_p10=round(float(d.single_p10[i]), 3), floor_p10=round(float(d.floor_p10[i]), 3),
                     median_single=round(float(d.single_med.median()), 3), note=''))
T = pd.DataFrame(rows).sort_values('worst_gap', ascending=False)
T.to_csv(B / 'contact_sheet.csv', index=False)
with PdfPages(B / 'contact_sheet.pdf') as pdf:
    fig = plt.figure(figsize=(11, 8.5)); fig.text(0.02, 0.98, f'{B.name}: recordings, worst first (floor_p10 - single_p10)', va='top')
    fig.text(0.02, 0.94, T.to_string(index=False), va='top', family='monospace', fontsize=6); pdf.savefig(fig); plt.close(fig)
    for _, r in T.iterrows():
        png = B / r.rec / '1-segmentation/reference_segmentation/diagnostics/maxproj.png'
        if not png.exists():
            continue
        img = plt.imread(png)
        fig = plt.figure(figsize=(11, 11 * img.shape[0] / img.shape[1] + 0.4))
        ax = fig.add_axes([0, 0, 1, 0.97]); ax.imshow(img); ax.axis('off')
        fig.text(0.01, 0.99, f"{r.rec}   worst run {r.worst_run}: single p10 {r.get('single_p10')} vs floor {r.get('floor_p10')}", va='top', fontsize=9)
        pdf.savefig(fig, dpi=110); plt.close(fig)
print(T.to_string(index=False))
