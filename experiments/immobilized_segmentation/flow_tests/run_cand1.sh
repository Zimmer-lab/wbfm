#!/bin/bash
# candidate 1 (snap_cand1: tree + refine + adaptive 2.0 + residual slabs, linear z, quality fix) end to end, 4 at a time
D=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests; cd $D
export REPO=/home/charles/Current_work/repos/dlc_for_wbfm_flow2_snap_cand1
L=$D/run_cand1.log; echo "start $(date)" >> $L
one() {
  n=$1; B=$(ls -d $D/rep_overlap/$n $D/flow_all/$n 2>/dev/null | head -1)
  $D/run_copy_shared.sh $D/cand1_runs/$n >> $L 2>&1
  A=""; [ -f $D/adapt_runs/$n/4-traces/red_traces.h5 ] && A="adaptive:adapt_runs/$n"
  /home/charles/anaconda3/envs/wbfm/bin/python -I compare_variants.py variants_compare.csv blend2:$B/versions/blend2 $A cand1:cand1_runs/$n 2>&1 | grep "'cand1'" >> $L
  echo "$n maxproj single p10: $(tail -n +2 cand1_runs/$n/1-segmentation/reference_segmentation/diagnostics/maxproj_summary.csv | cut -d, -f1-20 | tr '\n' ' ')" >> $L
}
export -f one; export D L
printf '%s\n' "$@" | xargs -P 4 -I{} bash -c 'one {}'
echo "CAND1_DONE $(date)" >> $L
