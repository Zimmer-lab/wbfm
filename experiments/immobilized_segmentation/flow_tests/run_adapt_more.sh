#!/bin/bash
# adaptive (snapshot snap_adaptive) end to end on more recordings, two at a time; then compare with versions/blend2
D=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests; cd $D
export REPO=/home/charles/Current_work/repos/dlc_for_wbfm_flow2_snap_adaptive
L=$D/run_adapt_more.log; echo "start $(date)" >> $L
one() {
  n=$1; B=$(ls -d $D/rep_overlap/$n $D/flow_all/$n 2>/dev/null | head -1)
  $D/run_copy_shared.sh $D/adapt_runs/$n >> $L 2>&1
  /home/charles/anaconda3/envs/wbfm/bin/python -I compare_variants.py variants_compare.csv blend2:$B/versions/blend2 adaptive:adapt_runs/$n 2>&1 | grep "'adaptive'" >> $L
  echo "$n maxproj: $(tail -n +2 adapt_runs/$n/1-segmentation/reference_segmentation/diagnostics/maxproj_summary.csv | cut -d, -f6 | xargs printf '%.2f ')" >> $L
}
export -f one; export D L
printf '%s\n' "$@" | xargs -P 2 -I{} bash -c 'one {}'
echo "ADAPT_MORE_DONE $(date)" >> $L
