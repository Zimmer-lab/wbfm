#!/bin/bash
# 2026-12-03 overnight rerun (steps 1+4) of all 561 reference-propagation projects with the pinned worktree
# dlc_for_wbfm_runs (branch head 098d900b + the working-tree changes of 2026-12-03, copied in; see SNAPSHOT.txt there).
export REPO=/home/charles/Current_work/repos/dlc_for_wbfm_runs
BS=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts
cd $REPO; echo "Code: $(cat $REPO/SNAPSHOT.txt | head -1), started $(date)" > $BS/batch7_summary.txt
xargs -P 3 -I{} bash -c '{}' < $BS/jobs_batch7.txt >> $BS/batch7_summary.txt 2>&1
date > $BS/BATCH7_DONE
