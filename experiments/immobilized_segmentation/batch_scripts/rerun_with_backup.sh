#!/bin/bash
# Usage: rerun_with_backup.sh PROJECT_CONFIG LOG   (REPO set). Saves old red/green traces + step-1 npz to before_z_fix/
# (once), then reruns steps 1 and 4.
CFG=$1; P=$(dirname $CFG); mkdir -p $P/before_z_fix
for f in $P/4-traces/red_traces.h5 $P/4-traces/green_traces.h5 $P/1-segmentation/reference_segmentation/mask_shifts.npz $P/1-segmentation/reference_segmentation/motion.npz; do
  [ -f $f ] && [ ! -f $P/before_z_fix/$(basename $f) ] && cp $f $P/before_z_fix/
done
$(dirname $(readlink -f $0))/rerun_steps_1_4.sh $CFG $2
