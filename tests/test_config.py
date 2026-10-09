import os
from pathlib import Path

from hwmimic import config


def test_paths_live_under_project_root():
    assert config.PROJECT_ROOT == Path(__file__).resolve().parents[1]
    assert config.data_dir() == config.PROJECT_ROOT / "data"
    assert config.models_dir() == config.PROJECT_ROOT / ".models"


def test_configure_hf_sets_cache_on_project_drive():
    config.configure_hf()
    assert os.environ["HF_HOME"] == str(config.models_dir() / "hf")
