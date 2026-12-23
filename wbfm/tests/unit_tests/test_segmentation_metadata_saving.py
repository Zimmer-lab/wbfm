import pickle

import numpy as np

from wbfm.utils.segmentation.util.utils_metadata import DetectedNeurons, get_metadata_dictionary


def test_metadata_is_only_written_if_modified(tmp_path):
    masks = np.zeros((3, 8, 8), dtype=int)
    masks[:, 1:3, 1:3] = 1
    video = np.full(masks.shape, 10)
    fname = tmp_path / 'metadata.pickle'
    fname.write_bytes(pickle.dumps({t: get_metadata_dictionary(masks, video) for t in range(2)}))
    original = fname.read_bytes()

    metadata = DetectedNeurons(str(fname))
    metadata.overwrite_original_detection_file()  # Not even loaded yet
    assert metadata.num_frames == 2
    metadata.overwrite_original_detection_file()
    assert [f.name for f in tmp_path.iterdir()] == ['metadata.pickle']
    assert fname.read_bytes() == original

    masks[:, 5:7, 5:7] = 2
    metadata.modify_segmentation_metadata(1, masks, video)
    assert metadata.overwrite_original_detection_file()
    assert (tmp_path / 'backup_metadata.pickle').read_bytes() == original
    assert [len(DetectedNeurons(str(fname)).segmentation_metadata[t]) for t in range(2)] == [1, 2]
