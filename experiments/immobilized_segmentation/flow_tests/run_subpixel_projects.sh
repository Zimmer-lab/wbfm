#!/bin/bash
# new projects with sub-pixel step-4 traces for final1 (25) and leifer_final1 (15); then check them
cd /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests
PY=/home/charles/anaconda3/envs/wbfm/bin/python
export PYTHONPATH=/home/charles/Current_work/repos/dlc_for_wbfm_flow2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p final1_subpixel leifer_final1_subpixel
for b in final1 leifer_final1; do ls -d $b/2026-*/ | xargs -n1 basename | sed "s|^|$b |"; done | \
  xargs -P 3 -L 1 bash -c 'S=$PWD/$0/$1; D=$PWD/$0_subpixel/$1; grep -qs "source unchanged" $PWD/$0_subpixel/$1.traces.log && { echo "$1 exists"; exit 0; }; [ -d $D ] && { echo "$1 partial: rebuild by hand"; exit 4; }; m=all; '"$PY"' make_subpixel_project.py $S $D $m > $PWD/$0_subpixel/$1.traces.log 2>&1; echo "$0 $1 exit $?"'
echo BUILD_DONE
