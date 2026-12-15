# Raw data

Fundamentally, there should be one folder per recording, and one subfolder for red, green, and behavior (optional):

- Green: `*_worm*`/`*CH0`/`*`.btf
- Red: `*_worm*`/`*CH1`/`*`.btf
- Behavior: `*_worm*`/`*CH0-BH`/`*`.btf

Keep one BigTIFF per red or green channel folder.

For behavior, set either `behavior_fname` (acquisition folder) or `behavior_bigtiff_fname` (file)
in `project_config.yaml` to override discovery beside the red channel. Pose analysis and archiving
use the same source and resolve relative behavior and red channel paths from the project directory.
A folder must contain one raw `*.btf` or one NDTiff acquisition. Discovery
ignores generated `AVG` stacks and `*_mask.btf` files and rejects ambiguous inputs.
Use grayscale frames with a single pixel type. BigTIFFs can use a time axis or unlabeled
pages. NDTiff time coordinates must be consecutive. Only the time or page axis may vary
outside the two image dimensions.

## Keeping the full-resolution behavior video

Before removing the acquisition folder, run `python -m wbfm.scripts.archive_behavior_video /path/to/project`
and verify that `behavior/raw_stack.zarr.zip` opens. The command accepts a project directory or
`project_config.yaml`. Use `--workers N` to limit the worker pool or `--overwrite` to rebuild from raw data.
To recalculate speed or regenerate the summary figure offline, also copy the recording's
`*TablePosRecord.txt` file into `behavior/`. Snakemake looks there first and rejects multiple matches.

The default Snakemake template includes `archive_behavior_video` in `behavior` and `traces_and_behavior`.
These targets validate an existing archive one chunk at a time, even if the filter setting changes.
For unfiltered video they compare the decoded pixels with the stored SHA-256 checksum when present,
even if the acquisition is offline.
When the acquisition is available, they also read it to compare the shape, pixel type and SHA-256
checksum of the original pixels before denoising. A mismatch or missing checksum stops the workflow
and leaves the ZIP intact. Check the configured source before rebuilding with `--overwrite`.
Traces-only runs skip these checks. Analysis cleanup preserves the ZIP. For projects with an
older workflow template, use the command above to archive the recording.

The archive preserves every frame at the original resolution and frame rate. In
`behavior/behavior_config.yaml`, `behavior_video_filter: nlm` (the default) applies OpenCV non-local
means to each uint8 frame before lossless compression. **Set `behavior_video_filter: none` before
archiving if you need the exact camera pixels.** The Zarr array stores the filter settings and
estimated noise in its attributes and uses ten-frame chunks with Blosc Zstd.

`WormFullVideoPosture.raw_behavior_video` and the napari behavior explorer prefer the original BigTIFF
or NDTiff. When the acquisition is absent, they open the project copy lazily. Ambiguous or unreadable
sources raise an error. If neither source exists, the property raises `FileNotFoundError` and the
explorer displays a warning. NWB exports identify the source and filter in the `BrightFieldNIR`
description and store the filter parameters as JSON in the image series comments.

# NWB files

If your raw data is (or will be) an NWB file instead of the folder layout above, see
[NWB file format](nwb_format.md) for the expected axis order, channel naming, and required fields.
