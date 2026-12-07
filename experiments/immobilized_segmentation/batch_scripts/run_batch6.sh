#!/bin/bash
# z-fix rerun (code 58d94182) of all reference-propagation projects (steps 1+4), + beamsplit worm9/10 end to end.
# Identical-channel projects were converted to single-channel first (analysis_scripts/convert_to_single_channel.py).
export REPO=/home/charles/Current_work/repos/dlc_for_wbfm_runs
cd $REPO; echo "Code $(git rev-parse --short HEAD), started $(date)" > /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts/batch6_summary.txt
xargs -P 3 -I{} bash -c '{}' < /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts/jobs_batch6.txt >> /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts/batch6_summary.txt 2>&1
date > /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts/BATCH6_DONE
