#!/bin/bash
# carry5 = carry4 + gap links (run under this name: chain_after_figures.sh calls it) (snapshot dlc_for_wbfm_flow2_snap_carry5: flow-only carried place, landmark gate 60 px / +-3 planes;
# segment_carry_runs 2) end to end, PROJECT paths as arguments, two at a time. Saves the current outputs as
# versions/blend2 first where missing. Config left with carry on (restore: restore_blend2_any.sh).
D=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests; cd $D
export REPO=/home/charles/Current_work/repos/dlc_for_wbfm_flow2_snap_carry5
L=$D/run_carry5.log; echo "start $(date)" >> $L
one() {
  P=$1; n=$(basename $P); C=$P/1-segmentation/segment_config.yaml
  [ -d $P/versions/blend2 ] || $D/save_version.sh $P blend2
  grep -q segment_carry_runs $C || sed -i 's/^  segment_overlap: 150$/  segment_overlap: 150\n  segment_carry_runs: 2/' $C
  sed -i 's/^  n_workers: 4$/  n_workers: 2/' $C
  $D/eval_version3.sh $P carry5 > $P/eval_carry5.log 2>&1
  sed -i 's/^  n_workers: 2$/  n_workers: 4/' $C
  echo "$n done $(date +%H:%M): $(grep -a -E '^step. exit' $(dirname $P)/logs/$n.shared.log | tr '\n' ' ') $(grep -a 'Carried masks\|Linked across' $(dirname $P)/logs/$n.shared.log | cut -c1-160)" >> $L
}
export -f one; export D L
printf '%s\n' "$@" | xargs -P 2 -I{} bash -c 'one {}'
echo "RUN_CARRY4_DONE $(date)" >> $L
