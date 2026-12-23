# Suggested neuron IDs from the red channel

Suggests an ID (e.g. AVAL) for each tracked neuron, and tells which side the worm is lying on. Use it as a starting point for manual IDing, not as a replacement: about 1 in 4 suggested names is wrong.

## Quick start

**New projects:** nothing to do. The pipeline suggests IDs at the end of step 4 (traces), if it runs on a GPU. Open the project in the [trace explorer](#see-the-suggestions-in-the-gui) to see them.

**Finished projects, or after you corrected the tracking:** run the script. The project must be segmented and tracked. It takes about 1 minute per project with a GPU, and about 6 minutes without (on 16 CPU cores).

```bash
cd /path/to/this/repo/wbfm/scripts/postprocessing
python 4+suggest_neuron_ids.py with project_path=/path/to/your/project/project_config.yaml
```

Both write `3-tracking/suggested_neuron_ids.xlsx`, or `suggested_neuron_ids-1.xlsx` etc. if there is one already. **Your manual annotation file is never changed.** They also write the side to the log (`log/step_4*.log` in the project), for example:

```
The left side of the worm is at the higher z planes (21 left / right pairs, agreement 1.00)
WARNING: the manual IDs say right instead (12 pairs). Left and right may be swapped in the manual IDs
```

**No suggestions?** Look for `suggest neuron IDs` in the newest `log/step_4*.log` in the project. It tells you the reason. The traces are not affected.

**Outside the Zimmer lab:** the networks are not part of this repository. Set the path of the file as `red_channel_networks` in the section `neuron_id_paths` of your wbfm config file (`~/.wbfm/config.yaml`), or pass it to the script with `networks_path=`. Without it, the pipeline does not suggest IDs. The same goes for the file for the activity (`activity_patterns`, or `activity_patterns_path=`).

## See the suggestions in the GUI

Open the project as usual, from the main folder of the repository (restart the GUI if it was open while you ran the script):

```bash
python wbfm/gui/trace_explorer.py --project_path /path/to/your/project/project_config.yaml
```

- **Table of neuron names:** the gray columns `Suggested ID`, `Confidence` and `Most likely IDs` are next to `ID1`. They are read-only.
- **Layer `Suggested IDs`:** the names on the neurons, in yellow, below the manual IDs. Click the eye icon in the layer list to show it. A `?` after the name means less than 75% confident, or a name that we could hardly test (see [Limits](#limits)).
- **Slider `Suggested IDs`,** at the bottom of the panel on the right: shows the layer, and hides the less confident names in it. The further right, the fewer names, but the more of them are right (see [How good is it?](#how-good-is-it)). It does not change the table, and Ctrl+click also accepts a hidden name.

**To go through all suggestions,** press **N** in the napari window for the next neuron that has a suggested ID but no name yet (white ring), and **Y** to accept the ID that the title of the plot shows. It starts with the most confident name. **Shift+N** goes back.

**To accept a single suggestion,** Ctrl+click the neuron (the layer `Colored segmentation` must be selected, as it is when you open the GUI), or type the name in `ID1`. Ctrl+click never replaces another ID. To undo it, delete the name in `ID1`.

Suggestions that you did not accept are never saved as manual IDs. If you ran the script several times, the GUI shows the file with the highest number. If you change the tracking, run the script again: the old suggestions no longer fit.

## The output file

| Column | Meaning |
|---|---|
| `ID1` | Suggested name; each name is given to one neuron at most. Empty if no name fits well |
| `Certainty` | 1: at least 75% confident. 0: less. Never 2, which is for IDs checked by a person |
| `Confidence` | Of the suggested name, 0 to 1. At most 0.5 for the 47 names that we could hardly test (see [Limits](#limits)) |
| `Most likely` | The best three names (at least 5% likely). The right name is usually here, also if `ID1` is wrong |
| `Manual ID` | The name in your manual annotation file, to compare |
| `ID1 without activity` | Only if the [activity was used](#optional-also-use-the-activity): the name without it |

`Neuron ID`, `Finished?`, `ID1`, `ID2` and `Certainty` are the same columns as in the manual annotation file.

## How good is it?

Tested on 70 recordings with manual IDs, always with networks that were not trained on the same recording:

| | Freely moving (36) | Immobilized (24) | NeuroPAL (10) |
|---|---|---|---|
| Most likely name is the manual ID | 84% | 77% | 60% |
| `ID1` is right | 81% | 73% | 67% |
| `ID1` is right, at least 75% confident | 87% | 81% | 75% |
| `ID1` is right, at least 90% confident | 93% | 88% | 83% |
| Suggested names per worm | 70 | 65 | 48 |
| ... at least 75% confident | 40 | 39 | 11 |
| ... at least 90% confident | 26 | 24 | 5 |
| Side the worm is lying on | 36 of 36 | 24 of 24 | 10 of 10 |

For the freely moving and immobilized worms, the networks were also not trained on other recordings from the same day. For NeuroPAL (strain SWF1088) they were, because 8 of the 10 are from one day: expect fewer right names in other NeuroPAL recordings.

The rows for `ID1` also count a name as wrong if it was given to a neuron without a manual ID, although another neuron has that name.

The manual IDs of five of the immobilized recordings were used with left and right exchanged: they have the opposite handedness of all other recordings.

## Optional: also use the activity

**Don't use this if you want to analyze the activity of these neurons by name.** A neuron that gets the name DB01 because it behaves like DB01 will always look like DB01 in your analysis. That is why this is off by default, and why the pipeline never does it.

It helps to find candidates that you then check by other means (position, NeuroPAL colors), above all for DB01, VB03, RIB, RIM and AUA. To use it, run the script with `use_activity=True`. The project needs traces (step 4):

```bash
cd /path/to/this/repo/wbfm/scripts/postprocessing
python 4+suggest_neuron_ids.py with project_path=/path/to/your/project/project_config.yaml use_activity=True
```

This writes a new `suggested_neuron_ids-1.xlsx` etc., which the GUI then shows. **You can see in the file that the activity was used:** it has the additional column `ID1 without activity`. In the GUI, the title of the column is `Suggested ID (uses activity)`. Where `ID1` is different from `ID1 without activity`, the name comes from the activity. To go back, delete the file or run the script again without `use_activity`.

**Accepted names are not marked:** once you accept a suggestion, it is a manual ID like any other. Write it in **Notes** if a name comes from the activity.

Change compared to the tables above, tested in the same way (95% confidence interval over worms):

| | Freely moving (36) | Immobilized (24) | NeuroPAL (10) |
|---|---|---|---|
| Most likely name is the manual ID | +2.5 points (1.8 to 3.2) | +3.2 points (1.8 to 4.5) | +2.2 points (1.1 to 3.2) |
| ... only DB01, VB03, RIB, RIM and AUA | 75 → 113 of 147 | 57 → 83 of 113 | 10 → 13 of 21 |
| ... all other names | +0.5 points (-0.1 to 1.0) | +1.2 points (-0.1 to 2.4) | +1.7 points (0.3 to 3.1) |
| `ID1` is right | +2.0 points (0.8 to 3.2) | +1.8 points (0.0 to 3.6) | +2.7 points (0.4 to 5.6) |
| Names per worm, at least 75% confident | 40 → 44 | 38 → 43 | 11 → 13 |
| ... of these right | 87% → 88% | 81% → 80% | 75% → 80% |

- **Most of the gain is in five names.** Without NeuroPAL: DB01 (2 → 21 of 29 right), VB03 (9 → 19 of 26), RIB (23 → 37 of 56), RIM (62 → 76 of 88) and AUA (36 → 43 of 61). DB01 is rarely confused with DA01 anymore (19 → 2 times), nor VB03 with VA02 (12 → 0): one is active in forward, the other in reverse movement. For all other names, there is no clear gain in worms without NeuroPAL.
- **These numbers may be too good:** people also look at the activity when they ID neurons, above all for names like DB01 and VB03. NeuroPAL IDs come from the colors, so that column is the fairer test. But it is small (13 more right names of 593, and 8 of the 10 worms are from one day), and it has hardly any DB01, VB03 or AUA. With typical correlations from the other 60 recordings only, its gain was +1.5 points (0.3 to 2.7).
- **It needs typical activity.** It was tested in worms with normal activity, some with oxygen stimuli. In mutants or with silenced neurons, the names can get worse.

It compares the correlations of each neuron with all other neurons to the typical correlations of each name, for example with AVA. It starts with the names from the networks, not with your manual IDs.

## Limits

- **Often confused:** neighboring or similar neurons, e.g. IL1 / IL2, DB01 / DA01, VB03 / VA02, RMDD / SMDD, AUAR / RIMR. DB01 and VB03 are almost never right (better if the [activity is used](#optional-also-use-the-activity)).
- **47 of the 123 names could hardly be tested in worms without NeuroPAL**, because people rarely ID these neurons there: ADA, ADE, AIML, AIN, AIZR, ASER, AVDR, AVJ, CEP, FLP, I1 to I6, IL1 and IL2 dorsal and ventral, the M neurons, MC, MI, NSM, OLL, RIC, RMGL and URAVL. They are always shown as uncertain. In the NeuroPAL worms, the most likely name was right for 180 of 282 of these neurons.
- **Only names that were in the training data**, mostly in the head. The tail has only PQR.
- **Strains with labeled muscles:** the side is right, but only about half of the names were (52 neurons in 5 recordings).
- **Recordings segmented on the green channel** work, but were hardly tested: the networks were trained on the red channel.
- **Hardly any suggestions?** Check `physical_units` in `project_config.yaml`. The networks need the right size of the worm: with a wrong voxel size, one recording from an NWB file had 1 suggested name instead of 27.
- **Mirrored images:** left and right, and the side, are exchanged if a microscope or export mirrors the image compared to our recordings.

## How it works

Eight volumes are used by default (`num_volumes`); more do not help. Names with less than 50% confidence are left out (`min_confidence`). In each volume, the head is found as the densest group of neurons. Two networks then give each neuron a probability for each name, and these are averaged:

1. The red-channel AutoCellLabeler of [Atanas et al.](https://doi.org/10.7554/eLife.108159), retrained on our manual IDs. It sees the image of the head.
2. A classifier that only sees the positions of all neurons.

The names come from the manual IDs of 60 recordings without and 10 with NeuroPAL.

The side is the mean depth difference between the left and right neurons of all pairs.
