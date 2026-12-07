#!/bin/bash
# Usage: rerun_steps_1_4.sh PROJECT_CONFIG LOG   (REPO must be set: pinned worktree)
set -o pipefail
PY=/home/charles/anaconda3/envs/wbfm/bin/python; CFG=$1; LOG=$2
cd $REPO; export PYTHONPATH=$REPO
{ echo "=== $(date) rerun step 1 (code $(git -C $REPO rev-parse --short HEAD))"
  $PY wbfm/scripts/1-segment_video.py with project_path=$CFG; echo "step1 exit $?"
  echo "=== $(date) step 4"; $PY wbfm/scripts/4-make_final_traces.py with project_path=$CFG; echo "step4 exit $?"
  echo "=== $(date) done"; } >> $LOG 2>&1
echo "$(basename $(dirname $CFG)): $(grep -E 'exit' $LOG | tail -2 | tr '\n' ' ')"
