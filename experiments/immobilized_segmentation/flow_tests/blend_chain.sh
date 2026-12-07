#!/bin/bash
# blend checks, one core: worm13 (masks exist), then L24 worm6 and E40 L27 worm4 (full-run masks first)
D=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests; cd $D
PY=/home/charles/anaconda3/envs/wbfm/bin/python; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for pair in worm13:2026-11-27_05-44_oh20916_L21_E40_worm13-2026-11-27 L24w6:2026-11-26_00-45_oh20916_L24_E40_worm6-2026-11-26_refseg_e2e w4:2026-11-27_07-45_oh20916_E40_L27_worm4-2026-11-27_refseg_e2e; do
  tag=${pair%%:*}; P=rep_overlap/${pair#*:}; O=blend_scratch/$tag
  [ -d $O/segment_00.zarr ] || $PY -I blend_masks.py $P $O 1 > blend_masks_$tag.log 2>&1
  BLEND_MASKS=$O $PY -I blend_test.py $P blend_test.csv > blend_$tag.log 2>&1
  echo "$tag done $(date +%H:%M)" >> blend_chain.log
done
echo BLEND_CHAIN_DONE >> blend_chain.log
