#!/bin/bash
# Usage: run_copy.sh PROJECT_DIR : steps 1 and 4 with the optical-flow worktree
P=$1; REPO=/home/charles/Current_work/repos/dlc_for_wbfm_flow; PY=/home/charles/anaconda3/envs/wbfm/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 NUMBA_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=6 TF_NUM_INTEROP_THREADS=1
mkdir -p $(dirname $P)/logs; LOG=$(dirname $P)/logs/$(basename $P).log; cd $REPO; export PYTHONPATH=$REPO
{ echo "=== $(date) step 1"; $PY wbfm/scripts/1-segment_video.py with project_path=$P/project_config.yaml; echo "step1 exit $?"
  echo "=== $(date) step 4"; $PY wbfm/scripts/4-make_final_traces.py with project_path=$P/project_config.yaml; echo "step4 exit $?"
  echo "=== $(date) done"; } > $LOG 2>&1
echo "$(basename $P): $(grep -a -E '^step. exit' $LOG | tr '\n' ' ')"
