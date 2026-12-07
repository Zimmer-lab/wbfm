#!/bin/bash
# restore_blend2.sh PROJECT ... : carry off in the config, steps 1 + 4 with the blend2 snapshot (the state the 561
# figures were made from), one at a time; then check the traces equal versions/blend2.
D=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests; cd $D
export REPO=/home/charles/Current_work/repos/dlc_for_wbfm_flow2_snap_blend2
L=$D/restore_blend2.log; echo "start $(date)" >> $L
for P in "$@"; do
  C=$P/1-segmentation/segment_config.yaml
  sed -i '/^  segment_carry_runs: 2$/d' $C
  $D/run_copy_shared.sh $P >> $L 2>&1
  /home/charles/anaconda3/envs/wbfm/bin/python -I -c "
import pandas as pd, numpy as np
a = pd.read_hdf('$P/4-traces/red_traces.h5'); b = pd.read_hdf('$P/versions/blend2/red_traces.h5')
same = a.shape == b.shape and np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True)
print('$(basename $P)', 'traces equal versions/blend2:', same, a.shape, b.shape)" >> $L 2>&1
done
echo "RESTORE_DONE $(date)" >> $L
