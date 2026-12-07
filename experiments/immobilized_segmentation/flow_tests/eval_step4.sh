#!/bin/bash
# eval_step4.sh PROJECT TAG : step 4 only with the flow2 worktree (masks unchanged), then keep the outputs in
# PROJECT/versions/TAG and append rep_summary_versions.csv. PROJECT must be an absolute path.
P=$1; TAG=$2; D=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests
case $P in /*) ;; *) echo "absolute path needed"; exit 2;; esac
PY=/home/charles/anaconda3/envs/wbfm/bin/python; REPO=/home/charles/Current_work/repos/dlc_for_wbfm_flow2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 NUMBA_NUM_THREADS=2
LOG=$(dirname $P)/logs/$(basename $P).step4_$TAG.log
(cd $REPO && PYTHONPATH=$REPO $PY wbfm/scripts/4-make_final_traces.py with project_path=$P/project_config.yaml > $LOG 2>&1; echo "step4 exit $?" >> $LOG)
grep -a -E 'Blended|exit' $LOG
$D/save_version.sh $P $TAG
O=$D/rep_summary_${TAG}_$(basename $P).csv; cd $D && OUT=$O $PY -I rep_summary.py $P 2>&1 | grep -v -i warn | tail -1 && $PY -c "
import pandas as pd, os
d = pd.read_csv('$O'); d.insert(1, 'version', '$TAG'); f = 'rep_summary_versions.csv'
d.to_csv(f, mode='a', header=not os.path.exists(f), index=False)"
