#!/bin/bash
# 2026-12-04: representative recordings for flow + overlapping middle-anchored segments (session immob_segmentation).
# Config-only copies of the batch-7 projects into flow_tests/rep_overlap/, then steps 1 + 4 with the flow worktree.
S=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob; D=$S/flow_tests/rep_overlap; mkdir -p $D
PARAMS='{"motion_model": "flow", "segment_volumes": 150, "segment_overlap": 150, "anchor": "middle", "n_workers": 4}'
for src in \
  $S/raw_e2e/cmos_dual/2026-11-27_08-11_oh20916_dual_E40_L27_4_9_worm5-2026-11-27 \
  $S/raw_e2e/cmos_dual/2026-11-27_08-33_oh20916_dual_E40_L27_4_9_worm6-2026-11-27 \
  $S/raw_e2e/cmos_beamsplit/2026-11-27_10-41_oh20916_dual_E40_L27_worm10-2026-11-27 \
  $S/raw_e2e/cmos_beamsplit/2026-11-27_10-12_oh20916_dual_E40_L27_worm9-2026-11-27 \
  $S/existing_projects/2026-11-26_00-45_oh20916_L24_E40_worm6-2026-11-26_refseg_e2e \
  $S/existing_projects/2026-11-27_07-18_oh20916_E40_L27_worm3-2026-11-27_refseg_e2e \
  $S/existing_projects/2026-11-27_07-45_oh20916_E40_L27_worm4-2026-11-27_refseg_e2e \
  $S/raw_e2e/emccd/2026-11-27_05-44_oh20916_L21_E40_worm13-2026-11-27 \
  $S/raw_e2e/cmos_dual/2026-11-26_02-45_oh20916_dual_E20_worm9-2026-11-26 ; do
  $S/flow_tests/make_flow_copy.sh $src $D "$PARAMS"
done
