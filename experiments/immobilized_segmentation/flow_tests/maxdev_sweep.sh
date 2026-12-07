#!/bin/bash
# maxdev_sweep.sh PROJECT "z,y,x" ... : step 1 (cached segments) with segment_shared_max_dev set to each value, then
# switch_cause.py (VERSION=maxdev_z_y_x) and placement_check.py (same tag). Step 4 is not rerun (traces stay stale).
P=$1; shift
REPO=/home/charles/Current_work/repos/dlc_for_wbfm_flow2; PY=/home/charles/anaconda3/envs/wbfm/bin/python
D=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 NUMBA_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=6 TF_NUM_INTEROP_THREADS=1
C=$P/1-segmentation/segment_config.yaml
for v in "$@"; do
  tag=maxdev_${v//,/_}
  sed -i '/^  segment_shared_max_dev:/d' $C
  sed -i "s/^  contact_gap: true/  contact_gap: true\n  segment_shared_max_dev: [$v]/" $C
  (cd $REPO && PYTHONPATH=$REPO $PY wbfm/scripts/1-segment_video.py with project_path=$P/project_config.yaml > $D/logs_sweep_$tag.log 2>&1; echo "$tag step1 exit $?")
  grep -a "Shared mask shapes: .* placed" $D/logs_sweep_$tag.log
  VERSION=$tag $PY -I $D/switch_cause.py $P 2>&1 | grep -v -i warn
  REPO=$REPO $PY -I /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts/placement_check.py $P $tag $D/placement_sweep.csv 2>&1 | grep -v -i warn | tail -1
done
sed -i '/^  segment_shared_max_dev:/d' $C
