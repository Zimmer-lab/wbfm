#!/bin/bash
# After batch 7: 561 comparison figures with the new traces (exp + const bleach fit; with and without the 100 s high pass).
# The previous figures are kept in <out>/before_batch7/.
PY=/home/charles/anaconda3/envs/wbfm/bin/python
cd /home/charles/Current_work/repos/505_laser_wavelength/paper_figure_notebooks
for P in const_hp100 const; do
  OUT=fig_561_comparison-$P; mkdir -p $OUT/before_batch7
  find $OUT -maxdepth 1 -type f ! -name '*.pkl' -exec cp {} $OUT/before_batch7/ \;
  echo "=== $(date) $P"
  LASER561_PROCESSING=$P $PY laser_561_fft_comparison.py --reload; echo "fft exit $?"
  LASER561_PROCESSING=$P $PY laser_561_pc_participation.py; echo "participation exit $?"
  LASER561_PROCESSING=$P $PY laser_561_pc1_timecourse.py; echo "pc1 exit $?"
  LASER561_PROCESSING=$P $PY laser_561_stacked_heatmaps.py; echo "heatmaps exit $?"
done
echo "=== $(date) figures done"
