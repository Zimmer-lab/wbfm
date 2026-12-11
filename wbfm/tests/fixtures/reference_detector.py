"""Use the synthetic reference detector in the test process and in isolated first passes."""
import runpy
import subprocess
import sys

import numpy as np


WORKER = 'wbfm.utils.segmentation.util.reference_run_scheduler'


def _patch_detector(patch, keep_postprocessing):
    from scipy import ndimage
    from wbfm.utils.segmentation.util import utils_model, utils_pipeline
    patch.setattr(utils_pipeline, 'initialize_stardist_model', lambda *args, **kwargs: None)
    patch.setattr(utils_model, 'segment_with_stardist_3d',
                  lambda vol, model, **kwargs: ndimage.label(vol > np.percentile(vol, 99.3))[0])
    if not keep_postprocessing:
        patch.setattr(utils_pipeline, 'perform_post_processing_3d', lambda masks, *args, **kwargs: masks)


def install_synthetic_detector(patch, keep_postprocessing=False):
    _patch_detector(patch, keep_postprocessing)
    popen = subprocess.Popen

    def spawn(args, *extra, **kwargs):
        if isinstance(args, list) and args[-2:] == ['-m', WORKER]:
            args = [*args[:-1], __name__]
            if keep_postprocessing:
                args.append('--keep-postprocessing')
        return popen(args, *extra, **kwargs)

    patch.setattr(subprocess, 'Popen', spawn)


if __name__ == '__main__':
    from pytest import MonkeyPatch
    _patch_detector(MonkeyPatch(), '--keep-postprocessing' in sys.argv)
    runpy.run_module(WORKER, run_name='__main__')
