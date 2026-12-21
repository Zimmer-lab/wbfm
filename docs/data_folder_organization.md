# Raw data

## NDTiff

Pass the recording folder as `parent_data_folder`. Keep one recording per folder, even if several recordings on the same day all use Ch0. This example has two fluorescence channels. For a single-channel recording, either channel folder is enough.

```text
recording_worm1/
  config.yaml
  recording_worm1_Ch0/
    NDTiff.index
    recording_worm1_Ch0_NDTiffStack.tif
  recording_worm1_Ch1/
    NDTiff.index
    recording_worm1_Ch1_NDTiffStack.tif
```

By default Ch0 is red and Ch1 is green. For one channel the project points both names to the same folder, including when green was saved as Ch0. Project creation also looks for `config.yaml` inside the reference channel folder if it is missing from the recording folder.

### If you received only a channel folder

Put a copy of that folder under its own recording folder and add the acquisition `config.yaml` beside it. Use the actual microscope settings for that recording. The [green test recording](integration_test.md) has the following values.

```yaml
exposure_time: 20
num_z_planes: 14
flyback_saved: false
num_flyback_planes_discarded: 1
```

See [planes and timing](immobilized_reference_segmentation.md#ndtiff-planes-and-timing) for how the project checks these values.

## Legacy BigTIFF

Use one `.btf` file per channel folder (`*_Ch0` for red, `*_Ch1` for green). Behavior data is optional and has a separate `*_Ch0-BH` folder.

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
