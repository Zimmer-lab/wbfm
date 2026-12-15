# Single-channel recordings

Status (2026-11-30): implemented on branch `immobilized-reference-segmentation`:
- creation / preprocessing: `pipeline/project_initialization.py` (`_resolve_single_channel`,
  `_alias_green_to_red_preprocessed_data`), `PreprocessingSettings.is_single_channel` and single-channel background /
  alpha / warp-matrix handling; tests `test_single_channel_creation.py`, `test_single_channel_preprocessing.py`
- loading / traces: `ProjectData.is_single_channel` (robust for NWB-loaded projects) and `default_channel_mode`;
  channel-aware defaults and guards in `utils_paper.py` (`default_channel_mode`, `channel_mode_for_project`,
  `raise_if_two_channel_mode_on_single_channel`), `TracePlotter(single_channel=...)`, new mode `df_over_f_50`
  (F0 = median, exponential bleach correction per trace) and `paper_traces_f20`; step 4 reads the video once;
  synthetic project fixture `wbfm/tests/fixtures/synthetic_project.py`; tests `test_single_channel_traces.py`
- NWB: one Signal channel, no Reference (`utils_nwb_export.py`), loader uses `nwb_calcium_data_to_red_green`;
  tests `test_single_channel_nwb.py`
- 59 new tests pass; the existing unit tests fail exactly as before (21 failures + 2 collection errors, all
  pre-existing: missing `pymc` / `parameterized`, cluster paths, `test_triggered_averages`, ...).
- Two-channel step-4 output was verified byte-identical on a synthetic project, and the two-channel NWB structure
  identical, before vs after.

Usage: `0a-create_new_project.py` detects a raw folder with a single `*_Ch0` or `*_Ch1` automatically; to use one
channel of a two-channel folder (e.g. Ch1 a copy of Ch0) pass `dataset_params.single_channel_folder=Ch1` (see
"Choosing the channel" below; the old bool `dataset_params.single_channel` is only read in existing projects).

Since 2026-12, step 0b validates available backgrounds before writing and applies subtraction to every volume
when enabled and a matching recording is available.
Interpolated paper traces still require a fixed `np.random` seed for reproducibility (PPCA).

## Why

The pipeline assumes two fluorescence channels: Ch0 ("red", normally a static reference) and Ch1 ("green", the
activity indicator). Some recordings have only one channel (e.g. the immobilized `pinky_first_trial` data, where Ch0
was copied to Ch1 with `copy_ch0_to_ch1.sh` just to get through the pipeline; ratio traces are then ~1 and
meaningless). Two channels should not be required.

## Design: one channel, aliased to both names

- **Flag**: `dataset_params.single_channel_folder` in `project_config.yaml`: a string contained in the name of the
  one raw channel folder used (null / absent: two channels). Old projects instead have the bool
  `dataset_params.single_channel`, which is still read (and is written for projects created from an NWB file, which
  have no raw channel folder). Read only via `ModularProjectConfig.is_single_channel` (always a bool) and
  `ModularProjectConfig.single_channel_folder`; do not read the keys directly elsewhere
  (`is_single_channel_from_dataset_params` in `utils/general/utils_filenames.py` interprets them). Wrong types raise.
- **Creation (0a)**: a raw folder with only one channel folder (`*_Ch0` or `*_Ch1`) is accepted; both `red_fname`
  and `green_fname` point to that one raw channel and `single_channel_folder` is set to its folder name. With both
  channels, `single_channel_folder` chooses one (below); there is no default channel.
- **Preprocessing (0b)**: the one channel is preprocessed once (rigid alignment as usual, no camera alignment,
  no mirroring) and both `preprocessed_red_fname` and `preprocessed_green_fname` point to the same zarr. Nothing is
  stored twice. Background / alpha lookups only need the one channel.
- **Everything structural** (segmentation, metadata, frames, superglue, tracking, neuron names) keeps reading "red"
  and works unchanged, because red is the one channel.
- **Traces**: `red_traces` and `green_traces` are identical (extracted once). Trace semantics change:
  - default trace mode is single-channel dF/F with bleach correction (no ratio to cancel bleaching), and the paper
    traces / summary plots use it;
  - any two-channel mode (`ratio`, `dr_over_r_*`, `*_over_*`, `linear_model*`, `*ransac`, `tmac`, ...) raises a
    clear `ValueError` on a single-channel project instead of returning ~1.
- **NWB export and import.** Export assumes GFP-GCaMP optics with 488 nm excitation and issues a warning so the
  acquisition metadata can be checked. If both videos exist, single-channel export uses the red video and its
  offset, matching step 4. On import, `SignalFluorescence` supplies the channel intensities.
  `ProjectData.nwb_dff_traces` holds the exported `SignalDFoF` series, including files that only contain
  normalized traces. For a single-channel acquisition the fluorescence is accessible under both channel names.
- **Snakemake**: targets unchanged (both trace files still exist).

## Choosing the channel

Set `dataset_params.single_channel_folder` to a string contained in the name of exactly one raw channel folder, e.g.
on the command line:

    python 0a-create_new_project.py with parent_data_folder=... project_dir=... dataset_params.single_channel_folder=Ch1

| `single_channel_folder` | Result |
|---|---|
| null / absent (default) | two channels; single channel only if the raw folder has just one channel folder |
| a string, e.g. `Ch1` | single channel using the one raw channel folder whose name contains the string |
| anything else (a bool, a number, `''`) | error listing the accepted values |

- **Candidates**: the fluorescence channel folders directly inside `parent_data_folder`: NDTiff folders and folders
  containing `<folder name>bigtiff.btf` / `<folder name>_bigtiff.btf`. Behavior folders (`BH` in the name, e.g.
  `..._Ch0-BH`, or a name ending in `behaviour` / `behavior`; `is_behavior_folder_name`) are never candidates. Any
  distinguishing substring works, not only `Ch0` / `Ch1`.
- **Errors** (listing the folder names): the string matches no candidate, more than one candidate, or there are no
  candidates at all. If raw filenames are passed directly (`red_bigtiff_fname` / `green_bigtiff_fname`, absolute
  paths) instead of `parent_data_folder`, the string must match exactly one of their channel folder names. Passing
  both `parent_data_folder` and raw filenames is an error. The selected folder must contain exactly one recording.
  Two direct BigTIFF inputs need distinct filename stems because step 0b uses them to name the output videos.
  Automatic background discovery follows each BigTIFF's camera index, even when Ch1 is assigned to red.
  The file and folder indices must agree when both are present. A sole direct BigTIFF supplies both channel names.
- **Old key**: `dataset_params.single_channel` is rejected at creation with a message pointing to
  `single_channel_folder` (`True` used to choose Ch0 silently when both channels exist).
- **Recorded**: the string stays in `project_config.yaml`; `red_fname` and `green_fname` both point to the chosen
  folder. Everything downstream reads the chosen channel through `red_fname`: preprocessing, the raw data config and
  laser metadata.
- **Background subtraction** is on by default. Automatic discovery uses the complete `_Ch<i>` suffix of the chosen
  folder or BigTIFF name. For example, `_Ch2` never matches `_Ch20`. Step 0b loads one matching BigTIFF or NDTiff
  recording for both channel names. If the day's background folder or the selected channel's recording is absent,
  step 0b warns, continues without subtraction and records `background_subtraction_applied: false`. Uncorrected
  trace sums still use `reset_background_per_pixel`. A missing raw channel suffix, ambiguous or invalid recording,
  or missing explicitly configured file raises `BackgroundSubtractionError` before step 0b writes output.
  To specify the recording explicitly, set `background_fname_red` and `background_fname_green` to the same path in
  `dat/preprocessing_config.yaml`. To skip subtraction and silence the warning, set `do_background_subtraction: false`.

## Where two channels are assumed (survey, 2026-11-30; file:line at that time)

Choke points:
1. Raw data: `ModularProjectConfig.get_raw_data_fname` (`utils/projects/project_config_classes.py:630`),
   `get_folder_for_all_channels` (:570, red-anchored: raw config, background, alignment and behavior folders).
2. Creation: `get_ndtiff_fnames_from_parent_folder` / `get_both_bigtiff_fnames_from_parent_folder`
   (`utils/general/utils_filenames.py:443-475`), `_check_if_search_succeeded` and
   `build_project_structure_from_config` (`pipeline/project_initialization.py:121-277`; basename from red at :185).
3. Preprocessing: `preprocess_fluorescence_data` (`pipeline/project_initialization.py:487-560`; red first, green
   reuses red's warp matrices; camera alignment always computed at :514; bounding boxes from red at :551;
   `zip_zarr_using_config` :424), `generate_output_data_names` (`utils_filenames.py:379-409`), `PreprocessingSettings`
   (`utils/general/preprocessing/utils_preprocessing.py`: background lookup :195-241 needs both Ch0/Ch1 backgrounds,
   `alpha_is_ready` :269 needs both alphas, `calculate_warp_mat_from_btf_files` :406 opens both raw channels,
   `get_path_to_preprocessed_data` :591 returns the string "None" when unset).
4. Loading: `ProjectData._load_data_from_configs` (`utils/projects/finished_project_data.py:618-705`; :681-683
   crashes if red traces exist but green do not), `check_preprocessed_data()` / `check_traces()` (:2514-2532),
   `utils/projects/utils_project_status.py` `check_preprocessed_data` (:60) / `check_traces` (:145) gate all scripts.
5. Traces: `region_props_all_volumes` (`utils/general/postprocessing/utils_metadata.py:13-85`),
   `extract_traces_using_config` (`pipeline/traces.py:99-127`), `_save_traces_as_hdf_and_update_configs`
   (`utils/traces/traces_pipeline.py:36-52`).
6. Trace modes / defaults: `TracePlotter` (`utils/projects/plotting_classes.py:63-393`; tspan and names from red),
   `calc_default_traces` (default `dr_over_r_50`, `finished_project_data.py:1168-1395`), `calc_paper_traces` /
   `calc_all_paper_traces` (:1400-1418), `paper_trace_settings` / `paper_trace_dispatcher` /
   `list_of_paper_trace_methods` (`utils/general/utils_paper.py:39, 397-571`), summary plots
   (`utils/visualization/plot_traces.py:138-149, ~735, 799-859`), hard-coded `channel_mode='ratio'`
   (`finished_project_data.py:1584, 1766`, `utils/tracklets/postprocess_tracking.py:63-65`).
7. NWB export (`utils/nwb/utils_nwb_export.py`: channel dict :276, :622-706; Reference/Signal :728-830).

Pre-existing bugs found on the way (not channel related): undefined `fields` in `crop_zarr_using_config`
(`project_initialization.py:414`); 2d segmentation and resplit unpack 8 of 9 values (`utils_pipeline.py:152, 586`);
`nwb_only_raw_data` calls `convert_calcium_videos_to_nwb` with a missing argument (`utils_nwb_export.py:545`);
background subtraction is switched off after the first volume by a `finally:` (`utils_preprocessing.py:696-698`).

## Tests

There is no small synthetic project fixture; pipeline tests need a cluster project. New tests should build tiny
synthetic projects in `tmp_path` (small zarr videos, masks, tracks) and must not depend on cluster paths. A real
end-to-end check: a raw folder that contains only a symlink to one `*_Ch0` ndtiff folder.
