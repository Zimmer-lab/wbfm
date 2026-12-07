#!/bin/bash
# sub_fixed (the new step-4 default) for every final1 recording, then compare_variants old vs sub_fixed per recording
cd /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests
PY=/home/charles/anaconda3/envs/wbfm/bin/python
export PYTHONPATH=/home/charles/Current_work/repos/dlc_for_wbfm_flow2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p jumps/step4_all_logs
ls -d final1/2026-*/ | xargs -n1 basename | xargs -P 4 -I{} bash -c "$PY jumps/step4_variants.py \$PWD/final1/{} sub_fixed > jumps/step4_all_logs/{}.log 2>&1; echo '{} exit' \$?"
for P in final1/2026-*/; do r=$(basename $P); V=jumps/step4_variants/$r/sub_fixed
  [ -f $V/red_traces.h5 ] && $PY -I compare_variants.py jumps/step4_all_logs/compare_$r.csv old:$P sub_fixed:$V > /dev/null 2>&1
done
echo compare done
