#!/bin/bash
# score every available variant of the 8 representative recordings against the StarDist single-volume detections
S=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob; F=$S/flow_tests; cd $F
rm -f placement/scores2.csv
for n in $(ls cand1_runs); do
  src=$(ls -d $S/existing_projects/$n $S/raw_e2e/*/$n 2>/dev/null | head -1)
  B=$(ls -d rep_overlap/$n flow_all/$n 2>/dev/null | head -1)
  V="tiles:$src/4-traces/red_traces.h5 blend2:$B/versions/blend2/red_traces.h5"
  for v in adapt_runs:adaptive adaptzr_runs:adaptzr cand1_runs:cand1; do
    d=${v%%:*}; l=${v##*:}; [ -f $d/$n/4-traces/red_traces.h5 ] && V="$V $l:$d/$n/4-traces/red_traces.h5"
  done
  [ -f placement/${n}_det.npz ] && /home/charles/anaconda3/envs/wbfm/bin/python -I placement_check2.py score cand1_runs/$n $V 2>&1 | grep -v -i warn
done
