#!/bin/bash
# Rerun worm12, worm13 (0b hit transient CIFS EAGAIN under load), sequentially
export REPO=/home/charles/Current_work/repos/dlc_for_wbfm_e2e2
echo "Code $(cd $REPO; git rev-parse --short HEAD), started $(date)" > /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts/batch5_summary.txt
for w in 2026-11-27_05-20_oh20916_L21_E40_worm12 2026-11-27_05-44_oh20916_L21_E40_worm13; do
  /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts/run_e2e_raw.sh /lisc/data/scratch/neurobiology/zimmer/yadav/pinky_first_trial/20261126/emccd/$w /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/raw_e2e/emccd red >> /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts/batch5_summary.txt 2>&1
done; date > /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts/BATCH5_DONE
