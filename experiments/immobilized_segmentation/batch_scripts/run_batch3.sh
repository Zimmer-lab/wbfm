#!/bin/bash
# Third batch (code in first line): 20261126/emccd raw recordings (raw config inside the channel folder) and worm3
# (20261126/cmos, 50 px stage jump at volume 35). cmos_dual is skipped: no raw data config.yaml at all.
export REPO=/home/charles/Current_work/repos/dlc_for_wbfm_e2e2
H=$(dirname $(readlink -f $0)); T=$(dirname $H)
echo "code $(git -C $REPO rev-parse --short HEAD), started $(date)" > $H/batch3_summary.txt
W3=$T/existing_projects/2026-11-27_07-18_oh20916_E40_L27_worm3-2026-11-27_refseg_e2e
{ $H/rerun_steps_1_4.sh $W3/project_config.yaml $T/existing_projects/logs/$(basename $W3).log &
  run_one() { set -- $1; $H/run_e2e_raw.sh $2 $T/raw_e2e/$(basename $(dirname $2)) $3; }
  export -f run_one; export H T
  cat $H/jobs_raw_emccd.txt | xargs -P 3 -I{} bash -c 'run_one "{}"'
  wait; } >> $H/batch3_summary.txt 2>&1
date > $H/BATCH3_DONE
