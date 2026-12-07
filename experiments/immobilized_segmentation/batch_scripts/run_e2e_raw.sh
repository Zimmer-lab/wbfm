#!/bin/bash
# Usage: run_e2e_raw.sh RAW_WORM_FOLDER TARGET_PARENT red|green
# Full end-to-end with the normal pipeline scripts: 0a create -> 0b preprocess -> 1 (reference_propagation) -> 4.
set -o pipefail
REPO=${REPO:-/home/charles/Current_work/repos/dlc_for_wbfm}; PY=/home/charles/anaconda3/envs/wbfm/bin/python; HERE=$(dirname $(readlink -f $0))
RAW=$1; PARENT=$2; CH=$3; NAME=$(basename $RAW); mkdir -p $PARENT/logs; LOG=$PARENT/logs/$NAME.log
cd $REPO; export PYTHONPATH=$REPO
{ echo "=== $(date) 0a"
  $PY wbfm/scripts/0a-create_new_project.py with parent_data_folder=$RAW project_dir=$PARENT experimenter=$NAME; echo "0a exit $?"
  CFG=$(ls -d $PARENT/${NAME}*/project_config.yaml | head -1); echo "project: $CFG"
  $PY -I $HERE/set_options.py $CFG $CH
  echo "=== $(date) 0b"; $PY wbfm/scripts/0b-preprocess_working_copy_of_data.py with project_path=$CFG; echo "0b exit $?"
  echo "=== $(date) step 1"; $PY wbfm/scripts/1-segment_video.py with project_path=$CFG; echo "step1 exit $?"
  echo "=== $(date) step 4"; $PY wbfm/scripts/4-make_final_traces.py with project_path=$CFG; echo "step4 exit $?"
  echo "=== $(date) done"; } > $LOG 2>&1
echo "$NAME: $(grep -E 'exit' $LOG | tr '\n' ' ')"
