#!/bin/bash
# Usage: run_final_batch.sh OUT_NAME SNAPSHOT_REPO 'PARAMS_JSON' [N_PARALLEL]
# Candidate on all 25 561 recordings: fresh config-only copies (make_flow_copy.sh) into flow_tests/OUT_NAME/, steps 1
# and 4 with SNAPSHOT_REPO (an exported commit), each step retried once on failure (CIFS I/O errors), then per
# recording one summary row (exit codes, attempts, runtime, compare_variants vs blend2, maxproj summary) in
# OUT_NAME/summary.csv. The step logs are OUT_NAME/logs/<recording>.log.
S=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob; F=$S/flow_tests
OUT=$F/$1; export SNAP=$2; export PARAMS=$3; NP=${4:-4}
mkdir -p $OUT/logs; export OUT S F
export WBFM_CODE_VERSION=$(cat $SNAP/SNAPSHOT_INFO.txt | grep -o 'archive of [0-9a-f]*' | awk '{print $3}')
one() {
  n=$1; src=$(ls -d $S/existing_projects/$n $S/raw_e2e/*/$n 2>/dev/null | head -1)
  B=$(ls -d $F/rep_overlap/$n $F/flow_all/$n 2>/dev/null | head -1)
  BB=$B/versions/blend2; [ -f $BB/red_traces.h5 ] || BB=$B
  P=$OUT/$n; LOG=$OUT/logs/$n.log; PY=/home/charles/anaconda3/envs/wbfm/bin/python
  [ -d $P ] || $F/make_flow_copy_v2.sh $src $OUT "$PARAMS" > /dev/null 2>&1
  export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 NUMBA_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=6 TF_NUM_INTEROP_THREADS=1 PYTHONPATH=$SNAP
  t0=$(date +%s); e1=1; e4=1; a1=0; a4=0
  cd $SNAP
  { echo "=== $(date) code $WBFM_CODE_VERSION params $PARAMS"
    while [ $e1 -ne 0 ] && [ $a1 -lt 2 ]; do a1=$((a1+1)); echo "=== $(date) step 1 attempt $a1"; $PY wbfm/scripts/1-segment_video.py with project_path=$P/project_config.yaml; e1=$?; echo "step1 exit $e1"; done
    if [ $e1 -eq 0 ]; then while [ $e4 -ne 0 ] && [ $a4 -lt 2 ]; do a4=$((a4+1)); echo "=== $(date) step 4 attempt $a4"; $PY wbfm/scripts/4-make_final_traces.py with project_path=$P/project_config.yaml; e4=$?; echo "step4 exit $e4"; done; fi
    echo "=== $(date) done"; echo "RESULT $e1 $a1 $e4 $a4"; } > $LOG 2>&1
  read e1 a1 e4 a4 <<< $(grep -a '^RESULT' $LOG | tail -1 | cut -d' ' -f2-)
  cd $F
  cmp=$([ $e4 -eq 0 ] && $PY -I compare_variants.py $OUT/compare.csv blend2:$BB cand:$P 2>/dev/null | grep "'cand'" | tr ',' ';')
  mp=$(tail -n +2 $P/1-segmentation/reference_segmentation/diagnostics/maxproj_summary.csv 2>/dev/null | awk -F, '{printf "%s:%.3f/%.3f ", $1, $(NF-2), $NF}')
  ioerr=$(grep -ac "Input/output error" $LOG)
  echo "$n,$e1,$a1,$e4,$a4,$(( $(date +%s) - t0 )),$ioerr,\"$mp\",\"$cmp\"" >> $OUT/summary.csv
}
export -f one
[ -f $OUT/summary.csv ] || echo "recording,step1_exit,step1_attempts,step4_exit,step4_attempts,seconds,io_errors,maxproj_run:single_p10/floor_p10,compare_vs_blend2" > $OUT/summary.csv
(ls $F/flow_all; ls $F/rep_overlap) | grep '^2026' | sort | xargs -P $NP -I{} bash -c 'one {}'
echo "BATCH_DONE $(date)" >> $OUT/summary.csv
