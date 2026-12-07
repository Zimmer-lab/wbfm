#!/bin/bash
# 2026-12-04, second try (first: step 1 failed, the pinned worktree lacked utils_reference_segmentation_segments.py):
# cmos_dual worm5 steps 1+4 with the track_tiles fix, wait for the segment-wise copy, placement, then the 561 figures.
export REPO=/home/charles/Current_work/repos/dlc_for_wbfm_runs
P=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/raw_e2e/cmos_dual/2026-11-27_08-11_oh20916_dual_E40_L27_4_9_worm5-2026-11-27; WC=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/segment_wise_tests/2026-11-27_08-11_oh20916_dual_E40_L27_4_9_worm5-2026-11-27; BS=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts; W=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/segment_wise_tests; PY=/home/charles/anaconda3/envs/wbfm/bin/python
$BS/rerun_steps_1_4.sh $P/project_config.yaml $BS/logs_batch7/worm5_fix_2.log > $BS/logs_batch7/worm5_fix_2_summary.txt 2>&1
$PY -I $BS/placement_check.py $P worm5fix $BS/placement_epochs.csv >> $BS/logs_batch7/worm5_fix_2.log 2>&1
while pgrep -f "run_copy.sh $WC" > /dev/null; do sleep 60; done
REPO=/home/charles/Current_work/repos/dlc_for_wbfm $PY -I $BS/placement_check.py $WC segments_worm5fix $W/placement_segments.csv >> $BS/logs_batch7/worm5_fix_2.log 2>&1
cd /home/charles/Current_work/repos/505_laser_wavelength/paper_figure_notebooks
for PR in const_hp100 const; do
  echo "=== $(date) $PR"
  LASER561_PROCESSING=$PR $PY laser_561_fft_comparison.py --reload; echo "fft exit $?"
  LASER561_PROCESSING=$PR $PY laser_561_pc_participation.py; echo "participation exit $?"
  LASER561_PROCESSING=$PR $PY laser_561_pc1_timecourse.py; echo "pc1 exit $?"
  LASER561_PROCESSING=$PR $PY laser_561_stacked_heatmaps.py; echo "heatmaps exit $?"
done > $BS/logs_batch7/figures_after_worm5fix.log 2>&1
date > $BS/WORM5FIX_FIGURES_DONE
