#!/bin/bash
# 561 comparison figures from the flow copies (LASER561_SEGMENTATION=flow; outputs in fig_561_comparison-<P>-flow, the
# tiles figures stay where they are). Activity check first: the main figures draw its inactive recordings hollow.
PY=/home/charles/anaconda3/envs/wbfm/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd /home/charles/Current_work/repos/505_laser_wavelength/paper_figure_notebooks
export LASER561_SEGMENTATION=flow
for P in const_hp100 const; do
  echo "=== $(date) $P"; mkdir -p fig_561_comparison-$P-flow
  LASER561_PROCESSING=$P $PY laser_561_activity_check.py; echo "activity exit $?"
  LASER561_PROCESSING=$P $PY laser_561_fft_comparison.py --reload; echo "fft exit $?"
  LASER561_PROCESSING=$P $PY laser_561_pc_participation.py; echo "participation exit $?"
  LASER561_PROCESSING=$P $PY laser_561_pc1_timecourse.py; echo "pc1 exit $?"
  LASER561_PROCESSING=$P $PY laser_561_stacked_heatmaps.py; echo "heatmaps exit $?"
done
echo "=== $(date) figures done"
