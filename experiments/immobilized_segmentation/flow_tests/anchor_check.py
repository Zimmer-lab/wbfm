"""Per volume of a run: NCC of its raw MIP (DoG, /4) with the anchor volume's MIP and with the median MIP of the run;
and of its warped MIP with the reference MIP.   python -I anchor_check.py PROJECT RUN"""
import sys, warnings
from pathlib import Path
import numpy as np
from scipy import ndimage
warnings.simplefilter('ignore')
sys.path.insert(1, str(Path(__file__).parent))
from blend_test import red_of
P = Path(sys.argv[1]); k = int(sys.argv[2])
d = P / '1-segmentation/reference_segmentation' / f'segment_{k:02d}'
m = np.load(d / 'motion.npz'); start, end = int(m['start']), int(m['end']); anchor = start + (end - start - 1) // 2
red = red_of(P)
dog = lambda x: ndimage.gaussian_filter(x, 1) - ndimage.gaussian_filter(x, 3)
mips = np.stack([dog(np.asarray(red[t]).max(0).astype(np.float32)[::2, ::2]) for t in range(start, end)])
def ncc(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
med = np.median(mips, 0); ref = dog(np.load(d / 'ref_mean.npy').max(0)[::2, ::2])
a_i = anchor - start
to_anchor = np.array([ncc(x, mips[a_i]) for x in mips]); to_med = np.array([ncc(x, med) for x in mips])
print(P.name[:45], 'run', k, 'anchor', anchor, ' anchor vs median MIP %.2f, anchor vs ref %.2f, median vs ref %.2f' % (ncc(mips[a_i], med), ncc(mips[a_i], ref), ncc(med, ref)))
print('volumes closer to the anchor than to the median:', int((to_anchor > to_med).sum()), 'of', len(mips))
for t0 in range(0, len(mips), 10):
    print(start + t0, ' '.join('%.2f/%.2f' % (to_anchor[i], to_med[i]) for i in range(t0, min(t0 + 10, len(mips)))))
