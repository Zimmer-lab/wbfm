# Raw data

Fundamentally, there should be one folder per recording, and one subfolder for red, green, and behavior (optional):

- Green: `*_worm*`/`*CH0`/`*`.btf
- Red: `*_worm*`/`*CH1`/`*`.btf
- Behavior: `*_worm*`/`*CH0-BH`/`*`.btf

If there are other .btf files in these subfolders, the program might not work properly. 

## Keeping the full-resolution behavior video in the project

Before deleting the raw data, copy the behavior video into the project:

```bash
python -m wbfm.scripts.archive_behavior_video /path/to/project            # writes behavior/raw_stack.zarr.zip
python -m wbfm.scripts.archive_behavior_video /path/to/raw_stack.btf --output out.zarr.zip
```

This keeps every frame at full resolution. By default (`--filter nlm`) each frame is denoised with OpenCV
non-local means (`h = 1.5 × sigma`, 5 × 5 template, 11 × 11 search window; sigma is estimated from differences
of adjacent frames), which makes the lossless compression about 3x more effective (about 4.8x total).
Use `--filter none` to keep the exact camera pixels. The result is a zipped Zarr array (time, y, x) in chunks
of 10 frames, compressed with Blosc Zstd; the filter parameters and sigma are stored in its attributes.
There is no Snakemake rule; run the script manually.

`WormFullVideoPosture.raw_behavior_video` (used by the napari behavior explorer and the NWB export) uses the
raw btf or NDTiff if present, otherwise `behavior/raw_stack.zarr.zip`, and otherwise returns `None`.

# NWB files

If your raw data is (or will be) an NWB file instead of the folder layout above, see
[NWB file format](nwb_format.md) for the expected axis order, channel naming, and required fields.
