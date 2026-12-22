# Suggested neuron IDs from the red channel

Suggests an ID (e.g. AVAL) for each tracked neuron, and tells which side the worm is lying on. Use it as a starting point for manual IDing, not as a replacement: about 1 in 5 suggested names is wrong.

## Quick start

The project must be segmented and tracked. A GPU is recommended: it takes about 1 minute per project, and several minutes without.

```bash
cd wbfm/scripts/postprocessing
python 4+suggest_neuron_ids.py with project_path=/path/to/project_config.yaml networks_path=/path/to/red_channel_neuron_ids.pt
```

`networks_path` can be left out if `red_channel_networks` is set in the section `neuron_id_paths` of your wbfm config file (`~/.wbfm/config.yaml`).

This writes `3-tracking/suggested_neuron_ids.xlsx`, or `suggested_neuron_ids-1.xlsx` etc. if you run it again. **Your manual annotation file is never changed.** The script also prints the side, for example:

```
The left side of the worm is at the higher z planes (21 left / right pairs, agreement 1.00)
WARNING: the manual IDs say right instead (12 pairs). Left and right may be swapped in the manual IDs
```

## The output file

| Column | Meaning |
|---|---|
| `ID1` | Suggested name; each name is given to one neuron at most. Empty if no name fits well |
| `Certainty` | 1: at least 75% confident. 0: less. Never 2, which is for IDs checked by a person |
| `Confidence` | Of the suggested name, 0 to 1 |
| `Most likely` | The best three names (at least 5% likely). The right name is usually here, also if `ID1` is wrong |
| `Manual ID` | The name in your manual annotation file, to compare |

`Neuron ID`, `Finished?`, `ID1`, `ID2` and `Certainty` are the same columns as in the manual annotation file.

## How good is it?

Tested on 60 recordings with manual IDs, always with networks that were not trained on recordings from the same day:

| | Freely moving (36) | Immobilized (24) |
|---|---|---|
| Most likely name is the manual ID | 84% | 78% |
| `ID1` is right | 80% | 75% |
| `ID1` is right, `Certainty` 1 | 88% | 84% |
| Side the worm is lying on | 36 of 36 | 24 of 24 |

The rows for `ID1` also count a name as wrong if it was given to a neuron without a manual ID, although another neuron has that name.

The manual IDs of the five recordings in `brenner/analyze/immobilized_wt` were used with left and right exchanged: they have the opposite handedness of all other recordings.

## Limits

- **Often confused:** neighboring or similar neurons, e.g. IL1 / IL2, DB01 / DA01, VB03 / VA02, RMDD / SMDD, AUAR / RIMR. DB01 and VB03 are almost never right.
- **Only names that were in the training data** (76 names, mostly in the head). The tail has only PQR.
- **NeuroPAL worms:** the side is right, but only about half of the names were (12 recordings, strain SWF1088). The networks were not trained on this strain.
- **Strains with labeled muscles:** the side is right, but only about half of the names were (52 neurons in 5 recordings).
- **Recordings segmented on the green channel** work, but were hardly tested: the networks were trained on the red channel.
- **Mirrored images:** left and right, and the side, are exchanged if a microscope or export mirrors the image compared to our recordings.

## How it works

Eight volumes are used by default (`num_volumes`); more do not help. Names with less than 50% confidence are left out (`min_confidence`). In each volume, the head is found as the densest group of neurons. Two networks then give each neuron a probability for each name, and these are averaged:

1. The red-channel AutoCellLabeler of [Atanas et al.](https://doi.org/10.7554/eLife.108159), retrained on our manual IDs. It sees the image of the head.
2. A classifier that only sees the positions of all neurons.

The side is the mean depth difference between the left and right neurons of all pairs.
