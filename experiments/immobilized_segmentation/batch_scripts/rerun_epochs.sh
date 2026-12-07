#!/bin/bash
# Usage: rerun_epochs.sh PROJECT_CONFIG LOG   (REPO set: pinned worktree)
# Epoch-template rerun (2026-12-03): saves the current step-1 npz files, traces and final tracks to before_epochs/
# (once), measures mask placement before, reruns steps 1 and 4, measures placement after.
CFG=$1; LOG=$2; P=$(dirname $CFG); BS=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts
PY=/home/charles/anaconda3/envs/wbfm/bin/python; mkdir -p $P/before_epochs
for f in $P/4-traces/red_traces.h5 $P/4-traces/green_traces.h5 $P/1-segmentation/reference_segmentation/mask_shifts.npz \
         $P/1-segmentation/reference_segmentation/motion.npz $P/3-tracking/postprocessing/combined_3d_tracks.h5; do
  [ -f $f ] && [ ! -f $P/before_epochs/$(basename $f) ] && cp $f $P/before_epochs/
done
cd $REPO; export REPO
[ -f $P/before_epochs/PLACEMENT_DONE ] || { $PY -I $BS/placement_check.py $P before $BS/placement_epochs.csv >> $LOG 2>&1 && touch $P/before_epochs/PLACEMENT_DONE; }
$BS/rerun_steps_1_4.sh $CFG $LOG
$PY -I $BS/placement_check.py $P epochs $BS/placement_epochs.csv >> $LOG 2>&1
