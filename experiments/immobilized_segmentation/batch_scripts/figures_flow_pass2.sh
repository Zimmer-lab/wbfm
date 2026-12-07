#!/bin/bash
# Second pass of figures_flow.sh: the activity check needs pc1_drift_scores.csv (laser_561_pc1_timecourse.py), and the
# main figures draw its inactive recordings hollow, so: activity check, then the figures again from the cached traces.
PY=/home/charles/anaconda3/envs/wbfm/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd /home/charles/Current_work/repos/505_laser_wavelength/paper_figure_notebooks
export LASER561_SEGMENTATION=flow
for P in const_hp100 const; do
  echo "=== $(date) $P"
  LASER561_PROCESSING=$P $PY laser_561_activity_check.py; echo "activity exit $?"
  LASER561_PROCESSING=$P $PY laser_561_fft_comparison.py; echo "fft exit $?"
  LASER561_PROCESSING=$P $PY laser_561_pc_participation.py; echo "participation exit $?"
  LASER561_PROCESSING=$P $PY laser_561_pc1_timecourse.py; echo "pc1 exit $?"
  LASER561_PROCESSING=$P $PY laser_561_stacked_heatmaps.py; echo "heatmaps exit $?"
done
echo "=== $(date) pass 2 done"
