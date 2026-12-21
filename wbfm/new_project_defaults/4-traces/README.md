# Trace outputs

The final fluorescence traces are `red_traces.h5` and `green_traces.h5`. For one channel, both files contain the same signal.

The immobilized reference preset measures the neurons detected in the first run. Each row is a volume and each column is a neuron. Keep `red_mask_traces.h5` and `green_mask_traces.h5` for the trace explorer, manual corrections, paper traces and NWB export. Manual corrections update those mask measurements and leave the seed signals unchanged.

Freely moving projects store the mask measurements directly in the final files. These measurements have no bleach correction. The `paper_traces*.h5` files contain processed mask signals.
