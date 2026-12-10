# Segmentation outputs

`segment_config.yaml` names the raw mask store (`output_masks`) and per-volume metadata (`output_metadata`). Finished masks normally use `masks.zarr.zip`. Older projects can use a Zarr directory.

Reference propagation also writes `reference_segmentation/qc_runs.csv`, the run manifest, shared shapes and motion. Keep the entire directory for trace extraction.
