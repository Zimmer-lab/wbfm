"""Plan the real traces workflow from a clean reference-propagation project."""
from pathlib import Path
import shutil

import pytest
from ruamel.yaml import YAML

from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
from wbfm.utils.projects.project_config_classes import ModularProjectConfig


@pytest.mark.parametrize('identity_tracks,single_reference', [(True, False), (False, False), (True, True)])
@pytest.mark.parametrize('custom_masks', [True, False])
def test_reference_traces_dag(tmp_path, monkeypatch, identity_tracks, single_reference, custom_masks):
    snakemake = pytest.importorskip('snakemake')
    from wbfm.utils.general import utils_hardcoded

    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=3)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    seg = cfg.get_segmentation_config()
    seg.config.update(segmentation_type='reference_propagation',
                      reference_segmentation_params={'write_identity_tracks': identity_tracks})
    if single_reference:
        seg.config['reference_segmentation_params']['segment_volumes'] = None
    tracking = cfg.get_tracking_config()
    automatic = Path(tracking.resolve_relative_path_from_config('final_3d_tracks_df'))
    selected = None
    if custom_masks and identity_tracks:
        # The GUI/step 4 can select an imputed table even while final_3d_tracks_df names the automatic table.
        selected = automatic.with_name('imputed.h5')
        automatic.rename(selected)
        tracking.config.update(missing_data_imputed_df=str(selected), precedence_tracks=['imputed', 'automatic'])
        tracking.update_self_on_disk()
    else:
        automatic.unlink()
    shutil.rmtree(seg.resolve_relative_path_from_config('output_masks'))
    Path(seg.resolve_relative_path_from_config('output_metadata')).unlink()
    if custom_masks:
        seg.config.update(output_masks='1-segmentation/custom_masks.zarr',
                          output_metadata='1-segmentation/custom_metadata.pickle')
    seg.update_self_on_disk()
    snake_dir = sp.project_dir / 'snakemake'
    monkeypatch.chdir(snake_dir)
    defaults = Path(utils_hardcoded.__file__).parents[1] / 'projects' / 'wbfm_config.yaml'
    monkeypatch.setattr(utils_hardcoded, 'load_hardcoded_neural_network_paths', lambda: YAML().load(defaults))
    jobs = []
    manifest = str(sp.project_dir / '1-segmentation/reference_segmentation/segments.npz')

    def record(msg):
        if msg['level'] == 'job_info':
            jobs.append(msg['name'])
            if msg['name'] == 'extract_full_traces':
                assert (manifest in msg['input']) == (not single_reference)
                if selected is not None:
                    assert str(selected) in msg['input']
            if msg['name'] in ('segmentation', 'alt_segmentation'):
                assert (manifest in msg['output']) == (not single_reference)
                assert seg.resolve_relative_path_from_config('output_masks') + '.zip' in msg['output']
                assert seg.resolve_relative_path_from_config('output_metadata') in msg['output']
    assert snakemake.snakemake(str(snake_dir / 'pipeline.smk'), targets=['traces'], cores=1,
                               dryrun=True, log_handler=[record])
    assert 'extract_full_traces' in jobs
    assert {'segmentation', 'alt_segmentation'}.intersection(jobs)
    legacy = {'match_frame_pairs', 'postprocess_matches_to_tracklets', 'combine_tracking_and_tracklets', 'tracking'}
    assert legacy.intersection(jobs) == (set() if identity_tracks else legacy)
