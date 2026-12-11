"""
Names and units shared by the NWB writers (exporter and converters) and readers.

Kept free of heavy imports, so that finished_project_data can import it at module level.
"""

# Raw (pre-tracking) segmentation; NeuronSegmentationID holds its label IDs
UNTRACKED_SEGMENTATION_NAME = "CalciumSeriesSegmentationUntracked"
# Unit of segmentation series: each voxel holds the integer ID of its mask (0 = background)
SEGMENTATION_UNIT = "label ID"
