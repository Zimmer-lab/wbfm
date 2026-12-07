#!/bin/bash
# wait for figures_flow.sh (pass 1), then figures pass 2, then carry4 end to end (the figures read the projects' traces)
B=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts; D=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests
while pgrep -f figures_flow.sh > /dev/null; do sleep 60; done
$B/figures_flow_pass2.sh > $B/figures_flow_pass2.log 2>&1
$D/run_carry4.sh $D/rep_overlap/2026-11-27_05-44_oh20916_L21_E40_worm13-2026-11-27 $(ls -d $D/flow_all/2026-11-27_02-23*/ | sed 's:/$::') $(ls -d $D/flow_all/2026-11-26_00-12*/ | sed 's:/$::') $(ls -d $D/flow_all/2026-11-27_04-37*/ | sed 's:/$::')
echo CHAIN_DONE
