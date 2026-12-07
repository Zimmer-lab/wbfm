#!/bin/bash
# Second batch (code 26dc7bb3): raw jobs failed at 0a with the old commit; worm4 failed with a transient CIFS read error.
export REPO=/home/charles/Current_work/repos/dlc_for_wbfm_e2e2
H=$(dirname $(readlink -f $0)); T=$(dirname $H)
W4=$T/existing_projects/2026-11-27_07-45_oh20916_E40_L27_worm4-2026-11-27_refseg_e2e
{ $H/rerun_steps_1_4.sh $W4/project_config.yaml $T/existing_projects/logs/$(basename $W4).log &
  run_one() { set -- $1; $H/run_e2e_raw.sh $2 $T/raw_e2e/$(basename $(dirname $2)) $3; }
  export -f run_one; export H T
  cat $H/jobs_rerun_raw.txt | xargs -P 3 -I{} bash -c 'run_one "{}"'
  wait; } > $H/batch2_summary.txt 2>&1
date > $H/BATCH2_DONE
