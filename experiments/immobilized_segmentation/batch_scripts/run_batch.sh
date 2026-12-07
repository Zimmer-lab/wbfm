#!/bin/bash
# Overnight batch: reference_propagation end-to-end runs. Code pinned via REPO (git worktree at a fixed commit).
export REPO=/home/charles/Current_work/repos/dlc_for_wbfm_e2e
H=$(dirname $(readlink -f $0)); T=$(dirname $H)
run_one() { set -- $1; kind=$1; path=$2; ch=$3
  if [ $kind = existing ]; then $H/run_e2e_existing.sh $path $T/existing_projects _refseg_e2e
  else $H/run_e2e_raw.sh $path $T/raw_e2e/$(basename $(dirname $path)) $ch; fi; }
export -f run_one; export H T
cat $H/jobs.txt | xargs -P 4 -I{} bash -c 'run_one "{}"' > $H/batch_summary.txt 2>&1
date > $H/BATCH_DONE
