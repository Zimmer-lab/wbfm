"""
The top level functions for segmenting a full (WBFM) recording.

To be used with Niklas' Stardist-based segmentation package
"""

import os
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.projects.utils_project import safe_cd
# Experiment tracking
import sacred
from sacred import Experiment
from sacred import SETTINGS
from sacred.observers import TinyDbObserver
from wbfm.utils.external.monkeypatch_json import using_monkeypatch
from wbfm.utils.segmentation.util.utils_pipeline import segment_video_using_config_2d, segment_video_using_config_3d

from wbfm.utils.projects.utils_project_status import check_all_needed_data_for_step
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
import cgitb
cgitb.enable(format='text')

SETTINGS.CONFIG.READ_ONLY_CONFIG = False
# Initialize sacred experiment
ex = Experiment(save_git_info=False)
# session_start_time (ISO 8601 with a time zone, e.g. '2022-11-27T15:14:00+01:00') and subject_id are needed only
# when the recording names do not start with 'YYYY-MM-DD_HH-MM_' (see zimmer_recording_identity)
# experimenter: who recorded the data ('Last, First', or a list of them); None (default) writes no experimenter
ex.add_config(project_path=None, output_folder=None, include_image_data=True, session_start_time=None,
              subject_id=None, experimenter=None, DEBUG=False)

from wbfm.utils.nwb.utils_nwb_export import nwb_using_project_data, parse_session_start_time


@ex.config
def cfg(project_path, DEBUG):
    pass


@ex.automain
def main(_config, _run):
    sacred.commands.print_config(_run)

    session_start_time = _config['session_start_time']
    if session_start_time is not None:
        session_start_time = parse_session_start_time(session_start_time)

    project = ProjectData.load_final_project_data(_config['project_path'], allow_hybrid_loading=True)
    nwb_using_project_data(project, include_image_data=_config['include_image_data'], output_folder=_config['output_folder'],
                           session_start_time=session_start_time, subject_id=_config['subject_id'],
                           experimenter=_config['experimenter'])
