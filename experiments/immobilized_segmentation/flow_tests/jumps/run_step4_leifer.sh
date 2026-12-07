#!/bin/bash
# new step-4 default (sub_fixed) for the 15 Leifer 488/505 copies, then compare: original (per-volume StarDist,
# ItamarLev's project, read only) vs leifer_final1 step 4 (rounded) vs sub_fixed
cd /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests
PY=/home/charles/anaconda3/envs/wbfm/bin/python
L=/lisc/data/scratch/neurobiology/zimmer/ItamarLev/505_paper/WBFM_datasets
export PYTHONPATH=/home/charles/Current_work/repos/dlc_for_wbfm_flow2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p jumps/step4_leifer_logs
ls -d leifer_final1/2026-*/ | xargs -n1 basename | xargs -P 4 -I{} bash -c "$PY jumps/step4_variants.py \$PWD/leifer_final1/{} sub_fixed > jumps/step4_leifer_logs/{}.log 2>&1; echo '{} exit' \$?"
for P in leifer_final1/2026-*/; do r=$(basename $P); V=jumps/step4_variants/$r/sub_fixed
  O=$(ls -d $L/4*_agar_immob_leifer/$r $L/5*_agar_immob_leifer/$r 2>/dev/null | head -1)
  [ -f $V/red_traces.h5 ] && [ -n "$O" ] && $PY -I compare_variants.py jumps/step4_leifer_logs/compare_$r.csv orig:$O final1:$P sub_fixed:$V > jumps/step4_leifer_logs/compare_$r.out 2>&1
done
echo compare done
