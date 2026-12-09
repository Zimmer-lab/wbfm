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


@pytest.mark.parametrize('storage,shared_training', [('zip', False), ('directory', False), ('missing', False),
                                                   ('zip', True)])
def test_borrowed_segmentation_is_only_an_input(tmp_path, monkeypatch, storage, shared_training):
    import numpy as np
    import pandas as pd
    from wbfm.utils.external.utils_zarr import zip_raw_data_zarr
    from wbfm.utils.general import utils_hardcoded
    snakemake = pytest.importorskip('snakemake')
    borrower = make_synthetic_project(tmp_path, project_name='project', num_frames=3)
    owner = make_synthetic_project(tmp_path, project_name='project_owner', num_frames=3)
    cfg = ModularProjectConfig(str(borrower.project_config_fname))
    source = ModularProjectConfig(str(owner.project_config_fname))
    seg = source.get_segmentation_config()
    seg.config.update(segmentation_type='reference_propagation')
    seg.update_self_on_disk()
    cfg.config['subfolder_configs']['segmentation'] = str(seg.absolute_self_path)
    if shared_training:
        train = source.get_training_config()
        cfg.config['subfolder_configs']['training_data'] = train.absolute_self_path
        tracklets = owner.project_dir / '2-training_data/all_tracklets.pickle'
        pd.DataFrame({'owner': [1]}).to_pickle(tracklets)
        original_tracklets = tracklets.read_bytes()
    cfg.update_self_on_disk()
    masks = Path(seg.resolve_relative_path_from_config('output_masks'))
    if storage != 'directory':
        masks = zip_raw_data_zarr(masks)
    if storage == 'missing':
        masks.unlink()
    metadata = Path(seg.resolve_relative_path_from_config('output_metadata'))
    refdir = masks.parent / 'reference_segmentation'
    refdir.mkdir()
    manifest = refdir / 'segments.npz'
    np.savez(manifest, bounds=[[0, 3, 0, 3]], ranges=[[0, 3]], n_global=6)
    stitched = refdir / 'tracks_stitched.h5'
    automatic = Path(cfg.get_tracking_config().resolve_relative_path_from_config('final_3d_tracks_df'))
    automatic.rename(stitched)
    # A borrower must be able to use a finished project even with an older Snakefile.
    (owner.project_dir / 'snakemake/pipeline.smk').write_text('masks=directory("1-segmentation/masks.zarr")')
    snake_dir = borrower.project_dir / 'snakemake'
    monkeypatch.chdir(snake_dir)
    defaults = Path(utils_hardcoded.__file__).parents[1] / 'projects' / 'wbfm_config.yaml'
    monkeypatch.setattr(utils_hardcoded, 'load_hardcoded_neural_network_paths', lambda: YAML().load(defaults))
    jobs = {}

    def record(msg):
        if msg['level'] == 'job_info':
            jobs[msg['name']] = msg
            assert not any(owner.project_dir in Path(f).parents for f in msg['output'])

    success = snakemake.snakemake(str(snake_dir / 'pipeline.smk'), targets=['traces'], cores=1,
                                  dryrun=True, log_handler=[record])
    assert success == (storage != 'missing')
    assert not {'segmentation', 'alt_segmentation'}.intersection(jobs)
    if success:
        inputs = set(jobs['restore_reference_tracks']['input'])
        assert {str(masks), str(metadata), str(manifest), str(stitched)} <= inputs
        assert {str(masks), str(metadata), str(manifest)} <= set(jobs['extract_full_traces']['input'])
        assert snakemake.snakemake(str(snake_dir / 'pipeline.smk'), targets=['restore_reference_tracks'],
                                   cores=1, force_use_threads=True)
        if shared_training:
            assert str(tracklets) in inputs
            assert tracklets.read_bytes() == original_tracklets
        pd.testing.assert_frame_equal(pd.read_hdf(automatic), pd.read_hdf(stitched))
        assert all(Path(path).is_file() for path in jobs['restore_reference_tracks']['output'])
