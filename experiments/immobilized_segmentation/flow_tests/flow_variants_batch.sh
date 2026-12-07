#!/bin/bash
# flow variants on the tail runs (L24 worm6 3-5, L21 worm10 1/2/4) and a calm one (worm13 run 2), 3 at a time
cd /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests
V=w5,w5r,w5m,w5mr,w2r,w1r,w1mr
L24=rep_overlap/2026-11-26_00-45_oh20916_L24_E40_worm6-2026-11-26_refseg_e2e
W10=flow_all/2026-11-27_04-37_oh20916_L21_E40_worm10-2026-11-27
W13=rep_overlap/2026-11-27_05-44_oh20916_L21_E40_worm13-2026-11-27
printf "%s\n" "$L24 3" "$L24 4" "$L24 5" "$W10 1" "$W10 2" "$W10 4" "$W13 2" | \
  xargs -P 3 -L 1 bash -c 'OMP_NUM_THREADS=4 /home/charles/anaconda3/envs/wbfm/bin/python -I flow_variants.py $0 $1 '$V' 2>&1 | grep -v -i warn > flow_variants/log_$(basename $0 | cut -c1-30)_$1.txt'
echo VARIANTS_DONE
