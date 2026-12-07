#!/bin/bash
# Usage: run_copy_shared.sh PROJECT_DIR : steps 1 and 4 with the flow-shared-masks worktree (dlc_for_wbfm_flow2).
# Saves the previous traces / tracks / segments.npz to PROJECT_DIR/before_shared/ (once). Cached segment runs
# (segment_XX/tracks.h5) are reused, so only linking, shared mask shapes and stitching are redone.
P=$1; REPO=${REPO:-/home/charles/Current_work/repos/dlc_for_wbfm_flow2}; PY=/home/charles/anaconda3/envs/wbfm/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 NUMBA_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=6 TF_NUM_INTEROP_THREADS=1
B=$P/before_shared; mkdir -p $B
for f in $P/4-traces/red_traces.h5 $P/4-traces/green_traces.h5 $P/1-segmentation/reference_segmentation/segments.npz \
         $P/1-segmentation/reference_segmentation/tracks_stitched.h5; do
  [ -f $f ] && [ ! -f $B/$(basename $f) ] && cp $f $B/
done
mkdir -p $(dirname $P)/logs; LOG=$(dirname $P)/logs/$(basename $P).shared.log; cd $REPO; export PYTHONPATH=$REPO
{ echo "=== $(date) step 1 (code $(git rev-parse --short HEAD) + worktree)"; $PY wbfm/scripts/1-segment_video.py with project_path=$P/project_config.yaml; echo "step1 exit $?"
  echo "=== $(date) step 4"; $PY wbfm/scripts/4-make_final_traces.py with project_path=$P/project_config.yaml; echo "step4 exit $?"
  echo "=== $(date) done"; } > $LOG 2>&1
echo "$(basename $P): $(grep -a -E '^step. exit' $LOG | tr '\n' ' ')"
