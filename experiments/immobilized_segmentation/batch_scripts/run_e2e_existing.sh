#!/bin/bash
# Usage: run_e2e_existing.sh SRC_PROJECT_DIR TARGET_PARENT SUFFIX [NUM_FRAMES]
# Copy (configs only) -> step 1 with reference_propagation -> step 4. Logs next to the new project.
set -o pipefail
REPO=${REPO:-/home/charles/Current_work/repos/dlc_for_wbfm}; PY=/home/charles/anaconda3/envs/wbfm/bin/python
SRC=$1; PARENT=$2; SUFFIX=$3; NF=${4:-None}
NEW=$PARENT/$(basename $SRC)$SUFFIX; mkdir -p $PARENT/logs; LOG=$PARENT/logs/$(basename $NEW).log
cd $REPO; export PYTHONPATH=$REPO
{ echo "=== $(date) copy"; [ -d $NEW ] || $PY -I $(dirname $0)/copy_with_option.py $SRC $PARENT $SUFFIX $NF
  echo "=== $(date) step 1"; $PY wbfm/scripts/1-segment_video.py with project_path=$NEW/project_config.yaml; echo "step1 exit $?"
  echo "=== $(date) step 4"; $PY wbfm/scripts/4-make_final_traces.py with project_path=$NEW/project_config.yaml; echo "step4 exit $?"
  echo "=== $(date) done"; } > $LOG 2>&1
grep -E "exit|===" $LOG
