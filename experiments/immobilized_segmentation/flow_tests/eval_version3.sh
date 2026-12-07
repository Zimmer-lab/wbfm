#!/bin/bash
# eval_version3.sh PROJECT TAG (as eval_version2.sh, but REPO from the environment if set: a pinned snapshot) : steps 1 + 4 with the flow2 worktree (run_copy_shared.sh), then keep the outputs in
# PROJECT/versions/TAG and append switch_cause.csv (VERSION=TAG), placement_sweep.csv and rep_summary_versions.csv.
P=$1; TAG=$2; D=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests
PY=/home/charles/anaconda3/envs/wbfm/bin/python; export REPO=${REPO:-/home/charles/Current_work/repos/dlc_for_wbfm_flow2}
$D/run_copy_shared.sh $P
$D/save_version.sh $P $TAG
VERSION=$TAG $PY -I $D/switch_cause.py $P 2>&1 | grep -v -i warn
REPO=$REPO $PY -I /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts/placement_check.py $P $TAG $D/placement_sweep.csv 2>&1 | grep -v -i warn | tail -1
O=$D/rep_summary_${TAG}_$(basename $P).csv; cd $D && OUT=$O $PY -I rep_summary.py $P 2>&1 | grep -v -i warn | tail -1 && $PY -c "
import pandas as pd, os
d = pd.read_csv('$O'); d.insert(1, 'version', '$TAG'); f = 'rep_summary_versions.csv'
d.to_csv(f, mode='a', header=not os.path.exists(f), index=False)"
