"""Unit tests for project configuration."""

from mobility_demand import __version__
from mobility_demand.config import DEFAULT_CONFIG, ProjectConfig


def test_version_present() -> None:
    assert __version__ == "0.1.0"


def test_default_config_paths() -> None:
    cfg = ProjectConfig()
    assert cfg.project_root.exists()
    assert cfg.test_days == 28
    assert cfg.random_seed == 42
    assert DEFAULT_CONFIG.data_raw_dir.name == "raw"
    assert DEFAULT_CONFIG.data_processed_dir.name == "processed"
