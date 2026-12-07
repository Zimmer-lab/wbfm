#!/bin/bash
# single reference (whole recording, no runs) with the cand2 flow settings, 3 at a time (memory)
D=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests; cd $D
export REPO=/home/charles/Current_work/repos/dlc_for_wbfm_flow2_snap_cand2
L=$D/run_single2.log; echo "start $(date)" >> $L
one() {
  n=$1; B=$(ls -d $D/rep_overlap/$n $D/flow_all/$n 2>/dev/null | head -1)
  $D/run_copy_shared.sh $D/single2_runs/$n >> $L 2>&1
  A=""; [ -f $D/adapt_runs/$n/4-traces/red_traces.h5 ] && A="adaptive:adapt_runs/$n"
  /home/charles/anaconda3/envs/wbfm/bin/python -I compare_variants_single.py variants_compare.csv blend2:$B/versions/blend2 $A single2:single2_runs/$n 2>&1 | grep "'single2'" >> $L
  echo "$n maxproj single p10: $(tail -n +2 single2_runs/$n/1-segmentation/reference_segmentation/diagnostics/maxproj_summary.csv | cut -d, -f1-20 | tr '\n' ' ')" >> $L
}
export -f one; export D L
printf '%s\n' "$@" | xargs -P 3 -I{} bash -c 'one {}'
echo "CAND1_DONE $(date)" >> $L
