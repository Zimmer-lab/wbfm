# Plan: better segmentation for immobilized recordings without a reference channel

Status (2026-11-30): Phase 0 implemented (`wbfm/utils/segmentation/util/utils_segmentation_proxies.py`,
script `wbfm/utils/segmentation/scripts/score_segmentation_proxies.py`); first Phase 1 probe done. See
"Phase 0 results" below. **Important correction:** the recordings are not fully still (see "Motion").

## Problem

In immobilized (or nearly immobilized) recordings the worm barely moves, but the pipeline still segments every
volume independently with StarDist. When the only signal is a time-varying (activity) channel, the set of detected
neurons follows activity: dim or quiet neurons drop in and out, masks change shape, and the tracker then has to
stitch together an unstable segmentation. Since the anatomy is essentially fixed, we can do much better by either
(a) segmenting a temporally pooled image (max / short-time max projection) instead of single volumes, or
(b) building consensus masks from the per-volume masks by agreement across time.

## What the data look like (measured 2026-11-30)

All numbers from sampled volumes. The "motion" column is a *global* phase cross-correlation of xy max projections
vs volume 0, which turned out to be misleading (see "Motion" below).

| Project | Volumes | Motion | Signal over time | Mask stability (foreground IoU, vol 100 -> 101 / 110 / 600) | Objects/volume |
|---|---|---|---|---|---|
| cmos `..._L30_E40_worm8` | 1125 | <= 0.5 px | bleaches ~50% (p99.9 317 -> 163), no loss | 0.86 / 0.75 / **0.23** | 170 -> 137 |
| cmos `..._dual_E20_worm9` | 2375 | <= 1 px in the good part | **signal lost from ~vol 1400-1550 on** | 0.87 / 0.82 / **0.32** | 165 -> 0 |
| emccd `..._L24_E40_worm5` | 1249 | jumps of 10-140 px (unverified, see below) | bleaches ~50% | 0.86 / 0.86 / 0.21 | 170 -> 146 |
| emccd `..._L24_E40_worm6` | 1249 | jumps of 5-100 px | bleaches ~60% | 0.86 / **0.18** / 0.16 | 171 -> 149 |
| emccd `..._L24_E40_worm7` | 1249 | jumps of 5-50 px | bleaches ~50% | 0.89 / 0.88 / 0.19 | 159 -> 165 |

Paths: cmos projects under `/lisc/data/scratch/neurobiology/zimmer/yadav/pinky_first_trial/cmos/project/`,
emccd projects under `/lisc/data/scratch/neurobiology/zimmer/yadav/pinky_first_trial/emccd/project/`.

Observations:
- **Only one real channel.** In worm5-8, Ch0 and Ch1 are identical (pixel correlation 1.0; `copy_ch0_to_ch1.sh`
  duplicated them). In worm9 ("dual") the two files correlate at 0.95 per pixel over time, consistent with the same
  activity image seen through two filters. So there is no static reference channel to fall back on.
- **Masks are unstable.** Foreground IoU after 600 volumes is 0.2-0.3. Part of this is real (non-rigid) motion, see
  below, but the per-volume segmentation also flickers.
- **worm9's "signal loss" is the worm crawling out of the field of view**: from ~volume 1050 on the kymograph shows
  it moving, and by ~1500 it is gone. This also makes step 4 fail ("All neurons were dropped with a threshold of
  0.75"). Use it only truncated to ~1000 volumes.
- **The emccd recordings have real jumps** (worm6: foreground IoU drops to 0.18 within 10 volumes), though some of
  the large phase-correlation shifts may be failures on activity-dominated images. They are the stress test for drift
  handling, not the first target.
- All recordings bleach substantially, so every proxy that uses intensity must be computed on detrended / dF/F traces.

### Motion (corrected after looking at kymographs)

Global registration said "< 1 px" because a large, nearly static bright region dominates the correlation. Kymographs
(max over z and x per row, for every 2nd volume) show:
- **worm8**: slow non-rigid drift, plus step events around volumes ~330 and ~500 where parts of the worm shift by
  ~40-50 px in y while the bright central band barely moves.
- **worm9**: nearly still until ~1000 apart from a step around volume ~330; from ~1050 the worm crawls away.
- Consequently the max-of-window-means image of worm9 (0-1400) is full of streaks, and static masks cannot be used
  without motion correction. **Motion correction (old Phase 3) has to move into Phase 1.** Motion checks must be
  local (patch-wise / kymograph-based), never a single global shift.

**Datasets to use:**
1. Development: **worm8** (cmos, single channel, no signal loss, but non-rigid drift and two step events).
2. Second dataset: **worm9, volumes 0-~1000** only.
3. Drift / stress test: **emccd worm5-7** (worm5 and worm7 also have a `neuropal/` folder, which may later give a
   partial identity check).
4. Raw data without projects also exist in `pinky_first_trial/20261126/{cmos,cmos_beamsplit,cmos_dual,emccd}`.

## Related code to reuse

- **eats-worm short-time max projection (tmip)**, https://github.com/focolab/eats-worm, `eats_worm/Extractor.py`,
  `BlobThreadTracker.calc_blob_threads` with `algorithm` containing `'tmip'`:
  per volume median + gaussian filter, optional phase-correlation registration to the previous volume (accumulated
  offset so all windows are aligned to t=0), then max over `window_size` (default 10) consecutive volumes, peak
  finding (`peak_local_max` with anisotropy, `min_distance` ~9) on each tmip, and linking of peaks across windows by
  distance with `Spool.reel` (`eats_worm/Threads.py`, with infill of missed detections and merging of colliding
  threads). Key idea to borrow: the detection unit is a short window, not a single volume, which makes neurons that
  are only briefly active visible while still tolerating slow drift.
- **BarlowTrack label propagation** (`barlow_track` repo):
  - `barlow_track/utils/utils_label_propagation.py`: `multi_seed_propagation` (kNN graph over all objects in all
    volumes, clamped label propagation from several seed volumes), `align_all`, `fuse_labels_per_time`.
  - `barlow_track/utils/utils_tracking.py`: `WormClusterTracker.track_using_label_propagation_clusterer` (full
    recipe with spectral synchronization into one consensus labeling and per-object confidence).
  - `barlow_track/utils/utils_consistency.py`: `labelprop_consistency` / `tracker_consistency`, GT-free metrics
    (`agree_mean`, `agree_p10`, `conf_mean`, `assigned_frac`, `dup_frac`, `complete_tracks_50/90`) that ranked
    networks by tracking accuracy with Spearman ~0.93 on Samuel recordings.
- This repo: `segment_video_using_config_3d` (`wbfm/utils/segmentation/util/utils_pipeline.py`), StarDist model
  `students_and_lukas_3d_zarr`, `perform_post_processing_3d` (keeps the brightest `max_number_of_objects`), and
  `calc_metadata_full_video` for the downstream metadata.

## Phase 0: GT-free evaluation harness (do first)

One script, `score_masks(project, masks, volumes=None) -> DataFrame`, that scores any per-volume mask array on any
project, so that the baseline and every new method are compared the same way. Restrict to volumes with signal.

Static masks would trivially win on "stability", so the core proxies must not reward that by construction:

1. **Split-half reproducibility.** Build masks from odd vs. even volumes (and from first vs. second half, which also
   tests drift / bleaching). Report matched-IoU distribution and the fraction of neurons found in both halves.
2. **Within-mask voxel coherence.** Correlation of each voxel's (detrended) time series with its mask's mean trace.
   Low median = mask includes background or a neighbour; a bimodal voxel-correlation structure = two merged neurons.
3. **Neighbour correlation.** Fraction of spatially adjacent mask pairs whose traces correlate > 0.9: likely one
   neuron split in two, or crosstalk.
4. **Trace noise.** High-frequency noise from first differences (MAD of diff / std of detrended trace). Flickering
   masks put jumps into traces; this is where per-volume segmentation should look worst.
5. **Coverage.** Number of neurons with >= 90% valid volumes, and fraction of the strongest temporal-std /
   local-correlation-image signal that falls outside every mask (missed neurons).
6. **Label-propagation consistency** (for the per-volume / per-window variants, Phase 2): `agree_mean`, `dup_frac`,
   `complete_tracks_90` from `utils_consistency`.
7. Optional cheap sanity check: hand-annotate a few crops of the reference image in napari (~30 neurons) and report
   IoU; use only if the proxies disagree.

Deliverable: baseline table for worm8 and worm9[0:1000] using the existing `4-traces/reindexed_masks` (the raw
per-volume masks have no identities, so the tracked, re-indexed masks are the honest baseline).

### Phase 0 results (2026-11-30)

Implemented as `compute_segmentation_proxies` in `wbfm/utils/segmentation/util/utils_segmentation_proxies.py`, CLI
`wbfm/utils/segmentation/scripts/score_segmentation_proxies.py` (~5 min per run with 8 workers; two streaming passes
over the video; also writes the mean / max-of-window-means / activity reference images and the raw traces).

First Phase 1 probe: StarDist (`students_and_lukas_3d_zarr`, unchanged thresholds) run once on a pooled image, the
masks then used unchanged for every volume, **without motion correction**.

| | worm8 baseline | worm8 static (mean img) | worm8 static (max of window means) | worm9[0:1000] baseline | worm9 static (mean) | worm9 static (max of window means) |
|---|---|---|---|---|---|---|
| labels | 171 | 198 | 220 (cap) | 163 | 107 | 167 |
| labels present >= 90% | 91 | 198 | 220 | 142 | 107 | 167 |
| centroid wander (um, median) | 1.6 | 0 | 0 | 2.6 | 0 | 0 |
| jump fraction (mean) | 0.012 | 0 | 0 | 0.006 | 0 | 0 |
| relative noise (median) | 0.029 | 0.018 | 0.041 | 0.024 | 0.018 | 0.022 |
| SNR (median) | 2.3 | 6.1 | 21.5 | 1.2 | 16.1 | 18.8 |
| voxel corr (median) | 0.10 | 0.43 | 0.63 | -0.01 | 0.56 | 0.70 |
| adjacent pairs corr > 0.9 | 0% | 3% | 4% | 0% | 0% | 6% |
| coverage, top-100 mean-image peaks | 0.67 | 0.93 | 0.80 | 0.55 | 0.53 | 0.10 |
| coverage, top-100 activity peaks | 0.42 | 0.71 | 0.68 | 0.54 | 0.45 | 0.30 |

Interpretation, including what the proxies get wrong:
- **Baseline identities mostly drift rather than jump.** The wander (1.6-2.6 um, i.e. most labels drift more than
  2 um) is mostly real motion: jumps > 2 um between consecutive volumes are rare (~1%). So the tracker is following
  the motion reasonably well, and the per-volume baseline problem is mainly mask flicker (noisy traces, labels
  missing in ~7% of volumes), not identity swaps.
- **Footprint-based proxies are confounded by motion.** Voxel coherence and split-half IoU need a fixed footprint;
  when a neuron moves by more than its size (worm9 baseline footprint = 0 voxels) they penalize the baseline for
  motion, and they favour static masks because motion artifacts are coherent across a mask's voxels. Likewise SNR:
  motion artifacts in static-mask traces inflate the "signal". These proxies are only fair in motion-corrected
  coordinates. Motion-robust ones: jump fraction, relative noise, presence, coverage.
- **Static masks without motion correction are not usable**, even though most traces agree with the tracked baseline
  (worm8: 100 static masks have a baseline label within 2 um; median trace correlation 0.96). Static traces are
  visibly smoother, but after the step events (~volumes 330 and 500) several decay towards 0 as the neuron drifts out
  of its mask, and one mask picks up a 13x transient from a neighbour drifting in (figure: scratch
  `proxies_v2/worm8_traces.png`).
- The mean image is a better pooled image than max-of-window-means where there is motion: the max smears moving
  neurons into streaks (worm9 coverage 0.10).

**Consequence for the plan:** motion correction is a prerequisite for Phase 1 and 2, not an add-on. Next step options
(cheapest first):
1. **Use the existing tracks as a motion field.** The baseline's tracked centroids rarely jump, so they are good
   control points: interpolate a per-volume displacement field (e.g. thin-plate spline or smoothed nearest-neighbour)
   and warp the static masks (or the volumes) per volume. Cheap, and reuses work the pipeline already did.
2. **Windowed references** (eats-worm style): segment a mean/tmip image per short window, where motion is small, and
   link windows by label propagation (Phase 2), then build consensus masks per window.
3. **Image-based non-rigid registration** of every volume to a reference (piecewise-rigid / optical flow on
   window means), then static masks in the reference frame.

### Phase 1 implemented (2026-11-30): local motion correction + mask propagation, no tracking

Code: `wbfm/utils/segmentation/util/utils_reference_segmentation.py` (`run_reference_segmentation`), CLI
`wbfm/utils/segmentation/scripts/segment_with_reference.py`. About 10-12 min per recording with 16 workers.

1. z max projections of all volumes (kept in memory, ~1.3 GB).
2. **Tile tracking**: overlapping 128 px xy tiles; a tile is "active" if it has >= 2 neuron-like DoG peaks that
   are also bright in the raw image (counting peaks rather than bright area keeps thin structures like the ventral
   cord; the raw-brightness check rejects alignment-padding edges). Each active tile is followed through 5-volume
   window means, searching around its previous position against a slowly updated template. A fixed anchor with
   whole-tile phase correlation failed (shifts up to ~50 px, i.e. half a tile; fixed-pattern noise locks it at 0).
3. **Per-volume refinement** of the tile shifts against the window mean: gives twitch detection.
4. **Motion-corrected reference**: every tile of every volume is read at its shifted position and blended
   (piecewise rigid; since 2026-12-02 also shifted in z per tile, see "State of the algorithm" below). Removes the
   streaks of the unregistered pooled images.
5. **StarDist once** on the registered mean (thresholds unchanged, brightest 220 kept; since 2026-12-03 set by
   `reference_segmentation_params.max_number_of_objects` [220], not the generic postprocessing setting, whose new
   project default of 180 is meant for moving recordings).
6. **Per-mask refinement**, sequential in time: prediction = previous shift + local tile motion; search only
   +-4 px around it with normalized template matching against the fixed reference patch. The small radius stops
   masks hopping to the next neuron in periodic structures (worm9 ventral cord: steps > 4 px dropped from 0.5% to
   0.1% of windows).
7. **Propagation**: masks moved rigidly into every volume; left out where the local match is poor (window quality
   < 0.5) or the nearest tile twitches in that volume (~0.2% of mask-volumes).
8. **Tracks**: labels are identities, exported as a final-tracks table (`tracks_propagated.h5`, columns z, x, y,
   likelihood, raw_segmentation_id, volume; x = image axis 1) so the traces step can match by index.

| | worm8 baseline | worm8 propagated | worm9[0:1000] baseline | worm9 propagated |
|---|---|---|---|---|
| neurons | 171 | 184 | 163 | 177 |
| present in >= 90% of volumes | 91 | 154 | 142 | 176 |
| jumps > 2 um between volumes (mean frac) | 0.012 | 0 | 0.006 | 0 |
| relative noise (median) | 0.029 | 0.013 | 0.024 | 0.008 |
| SNR (median, scale-free) | 2.3 | 3.6 | 1.2 | 2.0 |
| adjacent pairs corr > 0.9 | 0 | 0 | 0 | 0 |
| coverage top-100 mean / activity peaks | 0.67 / 0.42 | 0.70 / 0.42 | 0.55 / 0.54 | 0.57 / 0.55 |
| median mask size (voxels) | 533 | 667 | 619 | 694 |

Trace agreement with the tracked baseline (neurons matched within 2 um): worm8 median correlation 0.98 (118
neurons, same in every SNR tercile). worm9 only ~0.55, but worm9 has little activity in volumes 0-1000 (most traces
within +-10%), so correlation is dominated by slow trends and noise; mask overlays on the images (head and ventral
cord, volumes 50/320/600/950) show the propagated masks on the neurons.

**Through the real pipeline (step 4).** Test projects in
`/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/<project>_refseg` (made with
`create_project_from_reference_segmentation`: config copy via `make_project_like`, preprocessed videos read from the
original project, raw segmentation = propagated masks, final tracks = `tracks_propagated.h5`; worm9 with
`num_frames: 1000`). `4-make_final_traces.py` ran without errors on both, including paper traces.
Neurons with >= 50% valid volumes (`calc_default_traces`): worm8 158 -> 176 (median valid fraction 0.954 -> 0.999);
worm9 137 -> 176 (the original is evaluated over all 2375 volumes, so not a like-for-like comparison).

**Full motion correction (alternative to moving the masks).** `write_motion_corrected_video` warps every volume
into the reference frame with a dense per-pixel shift field interpolated from the tile shifts (not blended rigid
tiles, which would double neurons where neighbouring tiles move differently). worm8: 12 GB zarr in the test
project's `dat/`; its kymograph is flat through the steps at ~330 and ~500. Static reference masks on the corrected
video, scored in the corrected frame (where all proxies are valid):

| worm8 | baseline | propagated masks | corrected video + static masks | corrected + union masks |
|---|---|---|---|---|
| neurons / present >= 90% | 171 / 91 | 184 / 154 | 184 / 184 | 199 / 199 |
| relative noise | 0.029 | 0.013 | 0.014 | 0.015 |
| SNR | 2.3 | 3.6 | 3.4 | 3.3 |
| voxel corr (median / p10) | 0.10 / -0.01 | 0.18 / 0.06* | 0.31 / 0.15 | 0.31 / 0.16 |
| adjacent pairs corr > 0.9 | 0 | 0 | 0 | 3% |
| coverage top-100 / top-200 activity peaks | 0.42 / 0.24* | 0.42 / 0.23* | 0.54 / 0.50 | 0.55 / 0.52 |

\* computed in uncorrected coordinates, so confounded by motion.

Mask propagation and video correction give practically the same trace quality. Correction keeps every mask in
every volume (no twitch gaps), makes all proxies valid and can be inspected in napari, at the cost of ~12 GB per
recording. "Union masks" = mean-image masks plus 15 masks from the registered max-of-window-means image that do
not overlap them (for neurons that are only briefly active): a small coverage gain, but 3% of adjacent pairs then
correlate > 0.9, so some additions are probably duplicates; not adopted yet. Even in the corrected frame only
~54% of the top-100 activity peaks are inside a mask, which still needs a look (missed neurons vs non-neuronal
signal).

### Pipeline option and batch end-to-end runs (2026-11-30)

`segmentation_type: reference_propagation` in `segment_config.yaml` runs all of the above as step 1
(`segment_video_using_reference`): masks to `1-segmentation/masks.zarr` with the usual metadata, intermediates in
`1-segmentation/reference_segmentation/`, and identity tracks written to the tracking config's `final_3d_tracks_df`
(default `3-tracking/postprocessing/combined_3d_tracks.h5` for fresh projects), so step 4 runs directly after
step 1. Optional parameters under `reference_segmentation_params` (window, tile size/stride, quality thresholds,
n_workers, write_identity_tracks).

Batch in `/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/` (`batch_scripts/`, code pinned
in a git worktree): existing projects as config copies reusing their preprocessing (`existing_projects/`, steps 1
and 4), and raw recordings from scratch (`raw_e2e/`, 0a -> 0b -> 1 -> 4). Scores from the step-4 outputs (raw red
integration traces, `calc_default_traces(channel_mode='red', min_nonnan=None)`; script
`score_e2e.py`-style: valid fraction per neuron, relative noise = median |dF| / F):

| recording | neurons orig / refseg | valid >= 50% | valid >= 90% | relative noise |
|---|---|---|---|---|
| emccd worm5 | 164 / 180 | 163 / 179 | 114 / 146 | 0.030 / 0.010 |
| emccd worm6 | 169 / 208 | 165 / 151 | 67 / 88 | 0.032 / 0.011 |
| emccd worm7 | 160 / 158 | 155 / 157 | 114 / 140 | 0.035 / 0.009 |
| 20261126/cmos worm1 | 185 / 191 | 172 / 184 | 118 / 134 | 0.041 / 0.007 |
| 20261126/cmos worm2 | 198 / 209 | 187 / 207 | 129 / 184 | 0.037 / 0.007 |
| 20261126/cmos worm3 (after the jump fix) | 199 / 220 | 192 / 218 | 155 / 181 | 0.039 / 0.008 |
| 20261126/cmos worm4 | 179 / 192 | 174 / 181 | 121 / 126 | 0.037 / 0.007 |

**Single channel, from raw data** (`single_channel_e2e/`, 0a with `dataset_params.single_channel=True`, then 0b, 1,
4): cmos worm8's red integration traces are identical to the two-channel run's (all 176 neurons matched, r = 1.000);
`red_traces == green_traces`, the default mode is `df_over_f_50`, and `ratio` raises. 20261126/emccd worm1 keeps
fewer neurons than its tracked original (107 vs 142 >= 50% valid; relative noise 0.012 vs 0.031): the worm deforms
over the recording (see limitations).

**Is the mask quality gate right?** Replaying the per-mask stage on emccd worm1 and scoring placement by
centre-surround contrast in the window mean (positive = mask on a blob): kept mask-windows 0.27, dropped ones 0.00,
so the gate removes misplaced masks rather than dim or active ones. The per-mask refinement places masks much better
than the tiles alone (median contrast 0.125 vs 0.029), and neither a stricter refinement threshold nor leaking
towards the tile prediction helps. A gate relative to each mask's own typical quality would keep 174 instead of 109
masks but also many misplaced windows; not adopted.

Problems found and fixed on the way:
- **Stage jumps** (20261126/cmos worm3): a 50 px rigid jump at volume 35 moved every tile beyond the quarter-tile
  search range at once, and tile tracking never re-locked (tile quality ~0 for the rest of the recording; masks
  survived only through the per-mask search; 149 masks >= 50% valid, 218 after the fix). `track_tiles` now registers consecutive window means rigidly first
  and adds a large jump that clearly improves the match to every tile's prediction (`_global_step`); unit test
  `test_reference_segmentation_tracking.py`. Since 2026-12-03 whole-field jumps are first removed per volume
  (`global_offsets_per_volume`, before the window tracking), so jumps inside a 5-volume window are followed too; the
  window-level step still runs on the jump-corrected projections.
- **Transient CIFS read errors** (`OSError: [Errno 5]` reading the zipped zarr under parallel load; the file was
  fine when re-read): volume reads now retry with a reopened store.
- **Raw data config only inside the channel folders** (20261126/emccd): 0a now falls back to `*_Ch0/config.yaml`
  for two-channel data too.
- `20261126/cmos_dual` has no raw data `config.yaml` anywhere (exposure only in the folder name), so 0a refuses to
  create projects; skipped, as is `cmos_beamsplit` (different raw layout).

Known limitations / next steps:
- **Posture changes beyond the reference** (emccd worm6): from about volume 650 the masks' match against the single
  reference drops (window quality < 0.5 for 35-53% of masks vs ~9% before), so many masks are left out in the second
  half; the tracked original keeps more neurons >= 50% valid (165 vs 151). Same in 20261126/emccd worm1 (placement
  contrast halves in the second half; 107 vs 142). Needs several references (per epoch), linked e.g. by label
  propagation (Phase 2/3), or tile motion that follows the deformation better.
- **Local motion artifacts** (emccd worm5): ~10% of neurons have dips coupled to frame-to-frame motion (correlation
  with motion magnitude at the 10th percentile -0.22 vs -0.09 for the original; median ~0 for both, and none in
  20261126/cmos worm2). These show up as touching neighbour pairs with correlated high-passed traces (19 of 78 close
  pairs > 0.7). Possible fix: NaN volumes where a mask's local speed is high (extend `twitch_flags`).
- Masks are ~25% larger than the per-volume baseline (StarDist on a smoother image); check whether eroding them
  improves noise without losing signal.
- ~~z motion is not corrected~~ Corrected since 2026-12-02 (per-tile z path, masks moved in z); neurons leaving the
  imaged volume still fade instead of being flagged.
- `refine_per_volume` is single-threaded and takes 5-8 min; easy to parallelize over windows.

### State of the algorithm (2026-12-03, checked against the code)

`run_reference_segmentation`, in order (a full diagram with parameters and line numbers was made from the code on
2026-12-03):
1. z max projections (and per-plane 16 px block maxima for z) of every volume.
2. 128 px tiles at a 64 px stride; active = >= 2 DoG peaks in the mean of the first 20 projections.
3. **Whole-field jumps per volume** (`global_offsets_per_volume`): a consecutive-volume step counts if it is >= 8 px,
   improves the NCC by > 0.2, is better in >= 80% of the signal blocks, and the next 2 volumes agree (2 px); a single
   odd volume is skipped once. Result G[t], removed from the projections before step 4.
4. **Window tile tracking** (`track_tiles`, 5-volume windows, from window 0 as the frame): window-level
   `_global_step`, residual search capped at 32 px, neighbour regularization (> 8 px off and q < 0.3 -> neighbour
   median), template update (alpha 0.1, q >= 0.5).
5. **Per-volume refinement** (`refine_per_volume`): residual against the window mean (capped at 12 px); per-volume
   tile shifts = interpolated window shift + residual + G[t]; gives the per-volume quality and residual.
6. Inactive tiles filled from the 4 nearest active ones.
7. **z per tile**: z profiles of the window means against a template from the first 2 windows, correlations over
   +-4 planes, one continuous path over all windows (Viterbi, 0.15 per plane of change), neighbour check.
8. **Registered reference** from all volumes at the rounded (z, y, x) tile shifts (tiles with quality < 0.7 skipped),
   **StarDist once**, brightest 220 kept.
9. **Per-mask window shifts** (`mask_shifts_per_window`, jump-corrected frame): prediction from the tiles and the
   previous shift, +-4 px search against the reference patch, keeps the prediction below a match of 0.3.
10. **Per volume**: mask xy = window shifts interpolated in time + G[t]; z = the tile z path at the mask's reference
    centroid; left out where the window match < 0.5 or the nearest tile twitches (quality < 0.9 or residual > 1.5 px).
11. **Propagation with an overlap check** (since 2026-12-03, `place_masks_without_overlap`): voxels claimed by two
    moved masks belong to neither; a mask losing > 50% of its voxels to overlaps is left out of that volume (and the
    overlaps recomputed without it). A mask that keeps < 50% of its voxels in the end (e.g. moved mostly out of
    the volume) is left out as well (`min_kept_fraction`). The tracks' `volume` is the number of voxels kept.
12. Final tracks (likelihood = mask quality, raw_segmentation_id = label); tracklets split where a mask is left out.

Differences from the earlier description above, and open issues:
- There is **no second pass** (re-estimating the shifts against the corrected reference); the module docstring said
  so and has been corrected. The reference is only used as the template of the per-mask search.
- **Per-volume refinement does not move the masks**: mask xy comes only from interpolated window shifts plus G[t]. The
  per-volume tile shifts feed the reference, the z profiles and the twitch gate. So motion inside a window is followed
  for whole-field jumps only.
- **Quality gate half a window late (fixed 2026-12-03)**: the per-volume gate used `searchsorted(window centres, t)`,
  i.e. the first window centre at or after t, so the last two volumes of each window were gated by the next window's
  match; it now uses the window whose centre is nearest.
- Twitch and z lookups use the reference centroid, not the moved position; a tile with NaN quality never twitches.
- No volume is ever marked invalid as a whole; all gates are per mask and volume.
- Not on the pipeline path: `ref_wmax` (saved, not segmented), `write_motion_corrected_video`, `dense_shift_field`,
  `active_tiles_from_reference`.

### Reference diagnostics and epoch templates (2026-12-03)

`reference_segmentation_diagnostics.save_reference_diagnostics_of_project(project_dir)` builds references of 4 epochs
from the saved motion model and writes, to `<refseg>/diagnostics/`: epoch MIPs + RGB overlay (first/middle/last),
uncorrected mean, x-z / y-z views, per-tile residual shift of each epoch vs the full reference (tiles with structure;
tiles whose content does not match, DoG NCC < 0.5, are counted as "no match" instead of shifted), and the placement of
the propagated masks over time (mask / 2 px shell intensity, background-subtracted). Results:

| recording | epoch vs full residual (matched tiles) | tiles not matching, first vs last epoch | placement median (on reference) |
|---|---|---|---|
| emccd 2026-11-27 worm12 | 0-0.5 px | 5% | 2.63 -> 2.52 (2.62) |
| cmos_dual worm5 | 0-0.6 px | 50% | 1.96 -> 1.87 (1.70) |
| cmos_dual worm6 | 0.3-0.65 px | 50% | 1.94 -> 1.75 (2.06) |
| emccd 2026-11-26 worm1 | 0.3-1.1 px | 100% | 1.70 -> 1.49 (1.85) |

The correction is sub-pixel where the tissue keeps its shape, but over 15-20 min three of four worms slowly deform.

**Epoch templates** (`epoch_volumes`, off by default): the per-mask window search against references of overlapping
200-volume epochs (same corrected frame, one reference pass), each mask's place per epoch chained from its neighbour
(`mask_offsets_per_epoch`), tracklets split at uncertain epoch links (`epoch_split_volumes`). Compared with the full
reference on the same masks and motion (2D placement on the window MIPs, worm1 and worm6): where the two differ by
>= 1 px, the full reference places the mask better in 57-59% of the mask-windows (median ratio 1.55 vs 1.43; 2.25 vs
2.15), with or without chaining. The epoch templates mostly loosen the quality gate (more masks pass, good and bad).
So slow deformation is not what limits the placement. Instead, the poorly placed masks are mostly the same masks:
in worm1 39 of 173 masks are well placed (ratio >= 1.2) in < 20% of the windows, 61 in > 80% (worm6: 16 / 145 of
220); they look like neurons on the reference (ratio 1.69 vs 2.52) and the gate (64 px neighbourhood NCC) barely
separates them (pass rate 0.56 vs 0.62).

### Tracklets, GUI and manual correction (2026-12-01)

Steps 2 and 3 are skipped, so step 1 now also writes what the tracklet machinery (trace explorer with tracklets,
manual correction, `3b+update_after_manual_annotation.py`) needs. Code: `write_reference_tracklets_using_config`
(`utils_reference_segmentation.py`) and `wbfm/utils/tracklets/utils_identity_tracklets.py`.

Files written at the end of step 1 (when `write_identity_tracks` is on, the default):
- **Tracklets**: training config `df_3d_tracklets` (default `2-training_data/all_tracklets.pickle`), sparse, same
  format as step 2 (z, x, y, likelihood, raw_neuron_ind_in_list, raw_segmentation_id, brightness_red, volume). One
  tracklet per neuron and run of volumes where its mask is present: a neuron is split wherever its mask is left out
  (`ok == False` in `mask_shifts.npz`: twitches and poorly matched windows). z, x, y, likelihood,
  raw_segmentation_id and volume are copied from the final tracks; raw_neuron_ind_in_list / brightness_red come from
  the segmentation metadata and are NaN where a propagated mask is completely covered by a neighbour or outside the
  image (~0.5% of present mask-volumes in 20261126/cmos worm2).
- **Matches**: tracking config `global2tracklet_matches_fname` (default `3-tracking/global2tracklet.pickle`),
  neuron -> its tracklets (every neuron is a key). Final tracks rebuilt from tracklets + matches equal the step-1
  final tracks exactly.
- `mask_shifts.npz` additionally stores `twitch` (already included in `ok`), the per-volume `quality` (the tracks'
  likelihood) and `window`.

Finished projects (step 1 not rerun): `python wbfm/scripts/postprocessing/1+tracklets_from_reference_segmentation.py
with project_path=<project_config.yaml>` rebuilds the step-1 identity tracks from `1-segmentation/reference_segmentation`
(masks_ref.npy, mask_shifts.npz, motion.npz; older files without `quality` work too), checks them against the current
final tracks (a warning if they differ, e.g. after correction) and writes tracklets + matches. Manual-correction
files are never touched; if they exist they keep precedence.

Correcting a project, same as for tracked projects:
1. `python wbfm/gui/trace_explorer.py -p <project_config.yaml> --load_tracklets --force_tracklets_to_be_sparse`;
   correct in "tracklets" mode (split a tracklet, remove it from a neuron, attach it to another neuron, ...) and
   save. This writes the manual-correction tracklets and matches (`manual_correction_tracklets_df_fname`,
   `manual_correction_global2tracklet_fname`), which take precedence when loading.
2. `python wbfm/scripts/postprocessing/3b+update_after_manual_annotation.py with project_path=...`: tracklets ->
   new final tracks (`combined_3d_tracks-1.h5`, `final_3d_tracks_df` updated; the step-1 file is kept), consolidated
   tracklets, then step 4. Without global tracks (no step 3a) 3b now uses the project's number of volumes; the full
   3b matching (without `only_use_previous_matches`) raises a clear error instead, since there is nothing to match
   against.

Checked on a copy of 20261126/cmos worm2 (`segmentation_for_immob/tracklet_tests/`): 582 tracklets for 211 neurons
written from the saved step-1 outputs (38 s); rebuilt identity tracks and tracks from tracklets + matches equal the
step-1 final tracks; step 4 rerun gives identical red / green traces, matches and paper traces. A GUI-backend
correction there (neuron_010 cut from volume 400 on), saved and propagated with the 3b update, changes only that
neuron's final tracks; the update drops the 2 neurons that are never present (no tracklets), as for tracked projects.

Notes: the ground-truth mismatch view of the GUI needs frame-pair matches from step 2 and is skipped. A tracklet
split alone does not mark the annotator as changed (pre-existing); the GUI's split buttons attach the new half to the
neuron, which does. Single-channel
projects now get single-channel trace modes in the GUI's channel dropdown (the default `ratio` raised).
Segmentation edits in the GUI (split / merge masks) use the usual mechanism and were not specifically tested here.

## Phase 1: Segment pooled images, then reuse the masks for every volume

Build reference volumes and run the existing StarDist model on them (tune `prob_thresh` / `nms_thresh`, since pooled
images are smoother and brighter than the training data):

- **A. Global max projection** over all good volumes. Simplest. Caveats: max is noise-biased (it grows with the
  number of volumes) and bleaching means early volumes dominate; mitigate with a high percentile (e.g. 99th) instead
  of the max, and by bleach-correcting first.
- **B. Max of short-window means:** average non-overlapping windows of ~5-10 volumes (denoise), then max over the
  window means. Keeps briefly active neurons, suppresses shot noise.
- **C. Temporal std / local correlation image** (CaImAn style), alone or stacked with A/B. Highlights active neurons
  that are dim at baseline.

Then copy the single mask volume into every volume of `masks.zarr` (same format, so metadata, tracking and traces run
unchanged). Because identity is now fixed, add a **"track by identity"** shortcut that writes the final tracks
directly from the mask centroids and skips tracklets / BarlowTrack entirely for still recordings.

Score A/B/C (and combinations) against the baseline with Phase 0.

## Phase 2: Consensus masks from agreement across time

Use either the existing per-volume masks (~1125 x 165 = 185k objects for worm8) or, cheaper and less noisy,
StarDist masks of **eats-worm-style tmip windows** (~110 windows x ~170 objects).

1. Nodes = objects; features = physical-unit centroid (x, y, z in um), plus optionally log-volume and intensity, or
   Barlow embeddings if a model is available. For still recordings the centroid alone may already be enough.
2. Run `multi_seed_propagation` + spectral synchronization (`track_using_label_propagation_clusterer`) to get one
   consensus label and a confidence per object.
3. For each consensus label, vote over its member masks voxel-wise and keep voxels present in >= q of the volumes
   where the label is present (q ~ 0.5, tune with Phase 0). Resolve overlaps between labels by the higher vote.
4. Report the consistency metrics; `dup_frac` directly flags over-segmentation (two objects with the same label in
   the same volume).
5. Sanity baseline: plain HDBSCAN on centroids. If it matches label propagation on worm8, keep the simpler method for
   still data and reserve label propagation for drifting data.

Also try the union of Phase 1 and Phase 2 masks: the consensus catches neurons that never stand out in a pooled image,
and the pooled image catches neurons StarDist misses in noisy single volumes.

## Phase 3: Drift handling (emccd worm5-7)

1. First get a per-volume motion trace (registration on all volumes, plus patch-wise shifts for non-rigid motion) and
   confirm which of the large phase-correlation shifts are real.
2. Options, in order of complexity:
   - per-window references (as in tmip, registered to t=0 with accumulated offsets) linked by label propagation
     (Phase 2) instead of a single global reference;
   - apply the per-volume rigid (or piecewise-rigid) shift to the fixed masks;
   - per-neuron local refinement: allow each fixed mask to shift by up to ~2 px per volume via local template
     matching.
3. Use the split-half and first-vs-second-half proxies to decide whether drift handling is needed at all.

## Phase 4: Pipeline integration

- New option in `segment_config.yaml`, e.g. `segmentation_type: static_reference` / `temporal_consensus`, with
  parameters (reference type, window size, vote threshold), dispatched from `segment_video_using_config_3d`.
- Output stays a per-volume `masks.zarr` plus metadata so all downstream steps work; plus the optional
  track-by-identity shortcut that writes `3-tracking` outputs directly.
- A project-level "valid volumes" range, so that signal loss (worm9) does not break step 4.
- Run on worm8, worm9 (truncated), then emccd worm5-7, and record the Phase 0 tables before/after.

## Open questions

- Recording duration / volume rate for worm8 and the emccd data (worm9 is ~2.1 volumes/s); sets the tmip window size.
- Are the large shifts in the emccd recordings real motion? (Phase 3, step 1.)
- ~~What caused the signal loss in worm9?~~ The worm crawls out of the field of view from ~volume 1050.
