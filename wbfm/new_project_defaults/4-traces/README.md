# Trace outputs

`red_traces.h5` and `green_traces.h5` contain the raw fluorescence measurements. `paper_traces*.h5` contain processed traces. `all_matches.pickle` and the reindexed mask store connect segmentation labels to final neuron identities.

Note that for the freely moving pipeline, these files are the raw traces, with no bleach correction or other preprocessing applied.

Ordinary segmentation measures the sum over assigned mask voxels. Segmented reference propagation normally measures fixed shapes at subpixel placements and crossfades the runs. See `reference_traces` in `traces_config.yaml` for measurement options and `qc_blend.csv` for the mode used. Saved tracklet assignments are honored when rebuilding final tracks and rerunning step 4.
