# Which side is the worm lying on? (left / right)

The pipeline finds out which side of the worm, left or right, is at the higher z planes. It doesn't need neuron IDs.
Use it to:

- **Tell left from right when you ID neurons.** If the result is `left`, then AVAL is at a higher z plane than AVAR.
- **Find mistakes.** It warns if the left / right labels of your IDs look mirrored, or if `ventral` is wrong in the
  config file of the raw data.

## Where to find the result

After the traces, the pipeline writes `1-segmentation/lying_side.yaml` in the project:

| Entry | Meaning |
|---|---|
| `higher_side` | `left` or `right`: the side of the worm at the higher z planes. Empty: cannot tell |
| `score` | From -1 (right) to 1 (left). Check scores between -0.5 and 0.5 by eye |
| `warnings` | What to check in this recording. Empty: no problems found |
| `disagreeing_id_pairs` | Left / right pairs in your IDs that are on the wrong side, e.g. `AVA` |
| `ids_look_mirrored` | `true` if at least 80% of the pairs are on the wrong side. Empty: fewer than three pairs, or cannot tell |
| `ventral_setting` | `ventral` in the config file of the raw data. Empty: not found |

The IDs and settings are never changed.

Projects made before December 2026 don't have this step in their pipeline. Run the command below, or
[refresh the snakemake folder](updating_existing_projects.md#refreshing-the-snakemake-folder-of-an-old-project).

## Check your IDs

The pipeline usually runs before you ID the neurons, so run the check again afterwards. It takes less than a minute:

```bash
cd /path/to/this/repo/wbfm
python scripts/postprocessing/1+find_lying_side.py with project_path=/path/to/your/project/project_config.yaml
```

## If there is a warning

- **The manual IDs look mirrored:** check a few neurons in the GUI before you swap L and R. In the recordings we
  checked, the labels were mirrored and not the images.
- **Some pairs are on the wrong side:** check these IDs. In the correctly labeled recordings we looked at, only
  about 2 of 100 pairs were on the wrong side.
- **`ventral` should be the other side:** `ventral` has to be the same as `higher_side`. If it is wrong, dorsal and ventral
  are swapped in the behavior analysis (e.g. in the signed curvature and the turns). Note that `left` is the default, so it may
  never have been set. Correct it in `config.yaml` in the raw data folder (or in `behavior/raw_data_config.yaml` in the
  project, if it is there), and run the behavior pipeline again. Then repeat the
  check (command above) to update the warnings.
- **The check failed:** the rest of the pipeline is not affected. The error is in `log/step_1_lying_side.log` in the project.

## When not to trust it

- **Other microscopes, or a changed light path.** The method assumes that the image is not mirrored compared to the Zimmer lab
  recordings from 2022 to 2025. If a camera, a mirror or the direction of the z steps changes, all results are wrong in the
  same way. Compare a few recordings to reliable IDs. If they are all opposite, change the sign of `IMAGE_HANDEDNESS` in
  `wbfm/utils/segmentation/util/utils_lying_side.py`.
- **Coiled or folded worms**, and recordings in which the ventral cord is outside the image.

## How it works

The ventral nerve cord is a line of nuclei along the ventral side of the body. The script finds the head (the densest group of
nuclei) and the line of nuclei that leaves it, in 20 volumes. Nearly all other nuclei near this line are on its dorsal side.
If you know where posterior and dorsal are in the image, you know which side of the worm faces you.

We tested the final method on 62 recordings that were not used to develop it:

- **Manual IDs:** of the 28 recordings with IDs that clearly show the side, the result was the same in 27, and "cannot tell"
  in one. This leaves out one set of recordings (GFP control worms) with mirrored IDs: there the result
  agrees with `ventral`, and not with the IDs.
- **`ventral`:** the same in 15 of 18 recordings. In the other three, the manual IDs show that `ventral` was wrong.
