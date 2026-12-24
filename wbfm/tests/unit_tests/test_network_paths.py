"""The paths of the neural networks in the wbfm config file, above all for users outside the Zimmer lab"""
from pathlib import Path

import pytest

from wbfm.utils.external.custom_errors import IncompleteConfigFileError
from wbfm.utils.external.utils_yaml import load_config
from wbfm.utils.general import utils_hardcoded
from wbfm.utils.general.utils_hardcoded import find_wbfm_config_file, get_tracking_network_path, \
    load_hardcoded_neural_network_paths

PACKAGE_CONFIG = Path(utils_hardcoded.__file__).parents[1] / 'projects/wbfm_config.yaml'


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A new user in another lab"""
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: home)
    monkeypatch.setattr(utils_hardcoded, 'is_zimmer_lab', lambda: False)
    monkeypatch.delenv('WBFM_CONFIG_PATH', raising=False)
    return home


def _write_config(path, **tracking_paths):
    path.parent.mkdir(exist_ok=True)
    path.write_text(f'tracking_paths: {tracking_paths}\nsegmentation_paths: {tracking_paths}\n')
    return path


def test_new_user_gets_an_example(home):
    assert find_wbfm_config_file() is None
    with pytest.raises(IncompleteConfigFileError, match='Please change the paths'):
        load_hardcoded_neural_network_paths()
    created = home / '.wbfm/config.yaml'
    assert load_config(created) == load_config(PACKAGE_CONFIG)
    # From now on this file is used, but the error says what is missing and where to change it
    assert find_wbfm_config_file() == created
    config = load_config(created)
    config['tracking_paths']['model_parent_folder'] = '/does/not/exist'
    from ruamel.yaml import YAML
    YAML().dump(config, created)
    with pytest.raises(FileNotFoundError) as error:
        get_tracking_network_path('tracklet_model_name')
    for text in ('/does/not/exist/superglue_neurons_5_datasets_adjacent', str(created), 'tracklet_model_name'):
        assert text in str(error.value)


def test_no_permission_in_the_home_folder(home):
    (home / '.wbfm').touch()  # Not a folder
    with pytest.raises(IncompleteConfigFileError, match='WBFM_CONFIG_PATH'):
        load_hardcoded_neural_network_paths()


def test_environment_variable_is_used_first(home, tmp_path, monkeypatch):
    """Before, the example in the home folder was always used, once it had been created"""
    in_home = _write_config(home / '.wbfm/config.yaml', model_parent_folder='home')
    assert find_wbfm_config_file() == in_home
    shared = _write_config(tmp_path / 'shared/config.yaml', model_parent_folder='shared')
    monkeypatch.setenv('WBFM_CONFIG_PATH', str(shared))
    assert load_hardcoded_neural_network_paths()['tracking_paths']['model_parent_folder'] == 'shared'
    # A typo is an error, and does not silently use another file
    monkeypatch.setenv('WBFM_CONFIG_PATH', str(shared) + '.typo')
    with pytest.raises(IncompleteConfigFileError, match='typo'):
        load_hardcoded_neural_network_paths()
    monkeypatch.setenv('WBFM_CONFIG_PATH', '')
    assert find_wbfm_config_file() == in_home


def test_zimmer_lab_uses_the_package(home, monkeypatch):
    monkeypatch.setattr(utils_hardcoded, 'is_zimmer_lab', lambda: True)
    assert find_wbfm_config_file().samefile(PACKAGE_CONFIG)
    assert load_hardcoded_neural_network_paths() == load_config(PACKAGE_CONFIG)
    assert not (home / '.wbfm').exists()


def test_existing_tracking_networks(home, tmp_path):
    names = dict(global_tracking_model_name='a.ckpt', tracklet_model_name='b.ckpt')
    _write_config(home / '.wbfm/config.yaml', model_parent_folder=str(tmp_path), **names)
    for key, name in names.items():
        (tmp_path / name).touch()
        with pytest.raises(FileNotFoundError, match='empty'):  # E.g. if copying was interrupted
            get_tracking_network_path(key)
        (tmp_path / name).write_text('network')
        assert get_tracking_network_path(key) == str(tmp_path / name)
    assert get_tracking_network_path() == str(tmp_path / 'a.ckpt')


def test_missing_segmentation_network(home, tmp_path):
    get_stardist_model = pytest.importorskip('wbfm.utils.segmentation.util.utils_model').get_stardist_model
    # No config file yet
    with pytest.raises(IncompleteConfigFileError):
        get_stardist_model()
    config = _write_config(home / '.wbfm/config.yaml', model_parent_folder=str(tmp_path),
                           model_name='students_and_lukas_3d_zarr')
    with pytest.raises(FileNotFoundError) as error:
        get_stardist_model()
    # The folder name has capital letters, unlike the name of the model
    folder = tmp_path / 'Students_and_Lukas_3d_zarr'
    assert str(folder) in str(error.value) and str(config) in str(error.value)
    folder.mkdir()
    with pytest.raises(FileNotFoundError, match='empty'):
        get_stardist_model()
    (folder / 'weights_best.h5').write_text('weights')
    with pytest.raises(FileNotFoundError, match='config.json'):
        get_stardist_model()
