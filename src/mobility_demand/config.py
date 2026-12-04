"""Centralized project configuration and filesystem paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectConfig:
    """Immutable runtime settings for the Mobility Demand Modeling System."""

    project_root: Path = _default_project_root()
    random_seed: int = int(os.getenv("MOBILITY_RANDOM_SEED", "42"))
    test_days: int = int(os.getenv("MOBILITY_TEST_DAYS", "28"))
    log_level: str = os.getenv("MOBILITY_LOG_LEVEL", "INFO")

    @property
    def data_raw_dir(self) -> Path:
        return self.project_root / os.getenv("MOBILITY_DATA_RAW_DIR", "data/raw")

    @property
    def data_processed_dir(self) -> Path:
        return self.project_root / os.getenv("MOBILITY_DATA_PROCESSED_DIR", "data/processed")

    @property
    def data_sample_dir(self) -> Path:
        return self.project_root / "data/sample"

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / os.getenv("MOBILITY_ARTIFACTS_DIR", "artifacts")

    @property
    def reports_dir(self) -> Path:
        return self.project_root / os.getenv("MOBILITY_REPORTS_DIR", "reports")

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def experiments_results_dir(self) -> Path:
        return self.project_root / "experiments/results"


DEFAULT_CONFIG = ProjectConfig()
