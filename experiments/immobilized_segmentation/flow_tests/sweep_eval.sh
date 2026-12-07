#!/bin/bash
# sweep_eval.sh PROJECT KEY "TAG=VALUE" ... : for each, set KEY: VALUE in the project's segment config (under
# contact_gap), run eval_version2.sh PROJECT TAG; the key is removed at the end.
P=$1; KEY=$2; shift 2; D=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests
C=$P/1-segmentation/segment_config.yaml
for tv in "$@"; do
  tag=${tv%%=*}; val=${tv#*=}
  sed -i "/^  $KEY:/d" $C
  sed -i "s/^  contact_gap: true/  contact_gap: true\n  $KEY: $val/" $C
  echo "== $tag ($KEY: $val)"; $D/eval_version2.sh $P $tag
done
sed -i "/^  $KEY:/d" $C
