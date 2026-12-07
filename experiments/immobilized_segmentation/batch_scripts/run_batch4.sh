#!/bin/bash
# CMOS dual (two cameras, two-channel) and beamsplit (Ch0 only -> single-channel) from the local raw mirrors with config.yaml
export REPO=/home/charles/Current_work/repos/dlc_for_wbfm_e2e2
cd $REPO; echo "Code $(git rev-parse --short HEAD), started $(date)" > /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts/batch4_summary.txt
xargs -P 2 -I{} bash -c '{}' < /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts/jobs_cmos.txt >> /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts/batch4_summary.txt 2>&1
date > /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts/BATCH4_DONE
