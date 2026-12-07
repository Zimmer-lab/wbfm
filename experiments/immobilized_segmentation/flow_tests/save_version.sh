#!/bin/bash
# save_version.sh PROJECT TAG : keep the current traces / tracks / segments.npz in PROJECT/versions/TAG/
P=$1; B=$P/versions/$2; mkdir -p $B
for f in $P/4-traces/red_traces.h5 $P/4-traces/green_traces.h5 $P/1-segmentation/reference_segmentation/segments.npz \
         $P/1-segmentation/reference_segmentation/tracks_stitched.h5; do [ -f $f ] && cp $f $B/; done
