import sys, time, numpy as np
sys.argv = ['x', 'worm1', 'x']
import flow3d as F
F.NAME = 'worm1'
for m in ['ilk_3d', 'tvl1_3d', 'demons_3d']:
    t0 = time.time(); k, f, dt = F.pair_flow((m, 100)); print(m, f'{dt:.1f} s', f.shape, np.abs(f).reshape(3, -1).mean(1), flush=True)
