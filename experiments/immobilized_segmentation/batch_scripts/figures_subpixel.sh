#!/bin/bash
# 561 vs 488 / 505 comparison figures with the final pipeline for all wavelengths (LASER561_SEGMENTATION=subpixel:
# final1_subpixel and leifer_final1_subpixel; outputs in fig_561_comparison-const_hp100-subpixel).
# Order: traces + FFT, PC1 (drift scores), activity check (needs them), then all figures again from the cached traces so
# the inactive recordings are drawn hollow.
PY=/home/charles/anaconda3/envs/wbfm/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd /home/charles/Current_work/repos/505_laser_wavelength/paper_figure_notebooks
export LASER561_SEGMENTATION=subpixel LASER561_PROCESSING=const_hp100
mkdir -p fig_561_comparison-const_hp100-subpixel
echo "=== $(date) pass 1"
$PY laser_561_fft_comparison.py --reload; echo "fft exit $?"
$PY laser_561_pc1_timecourse.py; echo "pc1 exit $?"
$PY laser_561_activity_check.py; echo "activity exit $?"
echo "=== $(date) pass 2"
$PY laser_561_fft_comparison.py; echo "fft exit $?"
$PY laser_561_pc_participation.py; echo "participation exit $?"
$PY laser_561_pc1_timecourse.py; echo "pc1 exit $?"
$PY laser_561_stacked_heatmaps.py; echo "heatmaps exit $?"
echo "=== $(date) figures done"
