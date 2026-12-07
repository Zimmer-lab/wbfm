# Immobilized segmentation: experiment and batch scripts (history only)

These are the scripts that produced the research runs of the immobilized
reference-segmentation project (flow motion model, overlapping segment runs,
shared mask shapes, crossfaded traces, sub-pixel step-4 traces, CNMF tests).
They were copied as they were from the cluster scratch folder
`segmentation_for_immob/` (`flow_tests/`, `flow_tests/jumps/`, `batch_scripts/`,
`analysis_scripts/`): source files only (`.py`, `.sh`), no logs or data.

They hard-code cluster paths and project folders and are not meant to be run
from the repository. They are committed only so that they are kept in the git
history, and are removed again in the next commit:
"Remove the immobilized segmentation experiment scripts again (kept in the history)".

The reusable parts live in the package: the reference segmentation in
`wbfm/utils/segmentation/util/utils_reference_segmentation*.py`, the step-4
traces in `wbfm/pipeline/traces.py`, and the CNMF demixing (from
`flow_tests/cnmf_run.py`) in `wbfm/utils/traces/cnmf_demixing.py` (added after these commits).
