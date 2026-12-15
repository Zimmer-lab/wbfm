# Raw data

Fundamentally, there should be one folder per recording, and one subfolder for red, green, and behavior (optional):

- Green: `*_worm*`/`*CH0`/`*`.btf
- Red: `*_worm*`/`*CH1`/`*`.btf
- Behavior: `*_worm*`/`*CH0-BH`/`*`.btf

If there are other .btf files in these subfolders, the program might not work properly. 

## Keeping the full-resolution behavior video

Before removing the acquisition folder, run `python -m wbfm.scripts.archive_behavior_video /path/to/project`
and verify that `behavior/raw_stack.zarr.zip` opens. The command accepts a project directory or
`project_config.yaml`. Use `--workers N` to limit the worker pool or `--overwrite` to rebuild from raw data.
The default Snakemake template includes `archive_behavior_video` in `behavior` and `traces_and_behavior`.
It reuses an existing archive, even if the filter setting changes. For an older project, a traces-only
run, or a filter change, use the command above.

The archive preserves every frame at the original resolution and frame rate. In
`behavior/behavior_config.yaml`, `behavior_video_filter: nlm` (the default) applies OpenCV non-local
means to each uint8 frame before lossless compression. **Set `behavior_video_filter: none` before
archiving if you need the exact camera pixels.** The Zarr array stores the filter settings and
estimated noise in its attributes and uses ten-frame chunks with Blosc Zstd.

`WormFullVideoPosture.raw_behavior_video` and the napari behavior explorer prefer the original BigTIFF
or NDTiff. When the acquisition is absent, they open the project copy lazily. Ambiguous or unreadable
sources raise an error. If neither source exists, the property raises `FileNotFoundError` and the
explorer displays a warning.

# NWB files

If your raw data is (or will be) an NWB file instead of the folder layout above, see
[NWB file format](nwb_format.md) for the expected axis order, channel naming, and required fields.
