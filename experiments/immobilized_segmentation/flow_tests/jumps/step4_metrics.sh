#!/bin/bash
# compare_variants + step4_extra for the step-4 variants of the validation recordings
cd /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests
PY=/home/charles/anaconda3/envs/wbfm/bin/python
for r in "$@"; do
  P=final1/$r; V=jumps/step4_variants/$r
  OMP_NUM_THREADS=2 PYTHONPATH=/home/charles/Current_work/repos/dlc_for_wbfm_flow2 $PY jumps/step4_extra.py $P 2>&1 | grep -v INFO
  OMP_NUM_THREADS=2 $PY -I compare_variants.py jumps/step4_compare_$r.csv old:$P recomputed:$V/recomputed sub_pervol:$V/sub_pervol rnd_fixed:$V/rnd_fixed sub_fixed:$V/sub_fixed blur_fixed:$V/blur_fixed > /dev/null 2>&1
done
