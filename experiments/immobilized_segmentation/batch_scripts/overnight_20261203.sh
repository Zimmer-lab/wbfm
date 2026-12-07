#!/bin/bash
BS=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts
$BS/run_batch7.sh
$BS/figures_after_batch7.sh > $BS/logs_batch7/figures.log 2>&1
date > $BS/OVERNIGHT_20261203_DONE
