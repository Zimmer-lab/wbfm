"""
(Re)generate tracklets and tracklet matches for a project segmented with `segmentation_type: reference_propagation`,
from its saved step-1 outputs (1-segmentation/reference_segmentation/ and the segmentation metadata). Step 1 is not
rerun. Afterwards the project can be opened in the trace explorer with tracklets and corrected like a tracked project
(see utils_reference_segmentation.write_reference_tracklets_using_config).

Usage:
    python 1+tracklets_from_reference_segmentation.py with project_path=/path/to/project_config.yaml
"""
import sacred
from sacred import Experiment
from sacred import SETTINGS

from wbfm.utils.external.monkeypatch_json import using_monkeypatch
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.utils.segmentation.util.utils_reference_segmentation import write_reference_tracklets_using_config

SETTINGS.CONFIG.READ_ONLY_CONFIG = False

ex = Experiment(save_git_info=False)
ex.add_config(project_path=None, DEBUG=False)


@ex.config
def cfg(project_path, DEBUG):
    cfg = ModularProjectConfig(project_path)
    cfg.setup_logger('tracklets_from_reference_segmentation.log')
    if not DEBUG:
        using_monkeypatch()


@ex.automain
def main(_config, _run):
    sacred.commands.print_config(_run)
    write_reference_tracklets_using_config(_config['cfg'])
