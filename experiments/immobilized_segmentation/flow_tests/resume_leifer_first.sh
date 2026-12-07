#!/bin/bash
# wait for the 3 final1 builds of the paused queue (xargs 2040154, SIGSTOPped), end that queue, then Leifer first
cd /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests
alive() { s=$(ps -o stat= -p $1 2>/dev/null); [ -n "$s" ] && [ "${s:0:1}" != Z ]; }
while alive 2040226 || alive 2040231 || alive 2040232; do sleep 30; done
echo "final1 worm7/8/9 builds finished $(date)"
[ "$(ps -o args= -p 2040154 2>/dev/null | cut -c1-10)" = "xargs -P 3" ] && kill -KILL 2040154 && echo "paused queue ended"
./run_subpixel_projects_leifer_first.sh
