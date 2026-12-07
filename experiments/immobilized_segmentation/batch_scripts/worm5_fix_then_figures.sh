#!/bin/bash
# 2026-12-04: cmos_dual worm5 rerun with the track_tiles fix (global step searched per tile), its segment-wise copy
# (segment 0 again), then the 561 figures again (const_hp100, const). Old figures stay in <out>/before_batch7/.
export REPO=/home/charles/Current_work/repos/dlc_for_wbfm_runs
P=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/raw_e2e/cmos_dual/2026-11-27_08-11_oh20916_dual_E40_L27_4_9_worm5-2026-11-27; WC=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/segment_wise_tests/2026-11-27_08-11_oh20916_dual_E40_L27_4_9_worm5-2026-11-27; BS=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts; W=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/segment_wise_tests
mkdir -p $P/batch7_regressed
for f in $P/4-traces/red_traces.h5 $P/4-traces/green_traces.h5 $P/1-segmentation/reference_segmentation/mask_shifts.npz \
         $P/1-segmentation/reference_segmentation/motion.npz $P/3-tracking/postprocessing/combined_3d_tracks.h5; do cp $f $P/batch7_regressed/; done
mv $WC/1-segmentation/reference_segmentation/segment_00 $WC/1-segmentation/reference_segmentation/segment_00_batch7code
( $BS/rerun_steps_1_4.sh $P/project_config.yaml $BS/logs_batch7/worm5_fix.log > $BS/logs_batch7/worm5_fix_summary.txt 2>&1
  /home/charles/anaconda3/envs/wbfm/bin/python -I $BS/placement_check.py $P worm5fix $BS/placement_epochs.csv >> $BS/logs_batch7/worm5_fix.log 2>&1 ) &
$W/run_copy.sh $WC > $W/summary_worm5fix.txt 2>&1 &
wait
REPO=/home/charles/Current_work/repos/dlc_for_wbfm /home/charles/anaconda3/envs/wbfm/bin/python -I $BS/placement_check.py $WC segments_worm5fix $W/placement_segments.csv >> $BS/logs_batch7/worm5_fix.log 2>&1
until [ -f $BS/OVERNIGHT_20261203_DONE ]; do sleep 60; done
PY=/home/charles/anaconda3/envs/wbfm/bin/python
cd /home/charles/Current_work/repos/505_laser_wavelength/paper_figure_notebooks
for PR in const_hp100 const; do
  echo "=== $(date) $PR"
  LASER561_PROCESSING=$PR $PY laser_561_fft_comparison.py --reload; echo "fft exit $?"
  LASER561_PROCESSING=$PR $PY laser_561_pc_participation.py; echo "participation exit $?"
  LASER561_PROCESSING=$PR $PY laser_561_pc1_timecourse.py; echo "pc1 exit $?"
  LASER561_PROCESSING=$PR $PY laser_561_stacked_heatmaps.py; echo "heatmaps exit $?"
done > $BS/logs_batch7/figures_after_worm5fix.log 2>&1
date > $BS/WORM5FIX_FIGURES_DONE
