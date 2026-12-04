"""Reproducible acquisition and immutable loading of the UCI Bike Sharing dataset."""

from __future__ import annotations

import hashlib
import logging
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from mobility_demand.config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)

UCI_BIKE_SHARING_PAGE_URL = "https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset"
UCI_BIKE_SHARING_ZIP_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"


class DataAcquisitionError(RuntimeError):
    """Raised when downloading or extracting the UCI dataset fails."""


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_uci_bike_sharing(
    raw_dir: Path | None = None,
    *,
    force: bool = False,
    timeout_seconds: int = 60,
) -> dict[str, str]:
    """Download and extract the UCI Bike Sharing dataset into ``raw_dir``.

    Raw extracted files are never overwritten once present unless ``force=True``.
    """
    target_dir = raw_dir or DEFAULT_CONFIG.data_raw_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / "bike+sharing+dataset.zip"
    hour_csv = target_dir / "hour.csv"

    if hour_csv.exists() and not force:
        logger.info("Raw dataset already present at %s; skipping download.", hour_csv)
        return {
            "status": "already_present",
            "hour_csv": str(hour_csv),
            "hour_csv_sha256": compute_sha256(hour_csv),
        }

    logger.info("Downloading UCI Bike Sharing dataset from %s", UCI_BIKE_SHARING_ZIP_URL)
    request = urllib.request.Request(
        UCI_BIKE_SHARING_ZIP_URL,
        headers={"User-Agent": "mobility-demand-modeling-system/0.1"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            status_code = getattr(response, "status", 200)
            if status_code != 200:
                raise DataAcquisitionError(f"Unexpected HTTP status {status_code}")
            payload = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DataAcquisitionError(
            f"Failed to download UCI Bike Sharing dataset from {UCI_BIKE_SHARING_ZIP_URL}: {exc}"
        ) from exc

    if len(payload) < 10_000:
        raise DataAcquisitionError(
            f"Downloaded payload too small ({len(payload)} bytes); aborting."
        )

    zip_path.write_bytes(payload)

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            if "hour.csv" not in names:
                raise DataAcquisitionError(
                    f"Archive missing expected 'hour.csv'. Found entries: {names}"
                )
            zf.extractall(target_dir)
    except zipfile.BadZipFile as exc:
        raise DataAcquisitionError(f"Corrupted ZIP archive at {zip_path}: {exc}") from exc

    if not hour_csv.exists():
        raise DataAcquisitionError(f"Extraction did not produce {hour_csv}")

    return {
        "status": "downloaded",
        "source_url": UCI_BIKE_SHARING_ZIP_URL,
        "zip_path": str(zip_path),
        "zip_sha256": compute_sha256(zip_path),
        "hour_csv": str(hour_csv),
        "hour_csv_sha256": compute_sha256(hour_csv),
    }


def load_hourly_data(csv_path: Path | None = None) -> pd.DataFrame:
    """Load the raw UCI ``hour.csv`` file without mutating the source file.

    Parses ``dteday`` + ``hr`` into an explicit ``timestamp`` column (`datetime64[ns]`)
    and verifies chronological ordering without modifying or fabricating counts.
    """
    path = csv_path or (DEFAULT_CONFIG.data_raw_dir / "hour.csv")
    if not path.exists():
        raise FileNotFoundError(
            f"Hourly dataset not found at {path}. Run scripts/download_data.py first."
        )

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Hourly dataset at {path} is empty.")

    if "dteday" not in df.columns or "hr" not in df.columns:
        raise ValueError("Dataset must contain 'dteday' and 'hr' columns to parse timestamps.")

    parsed_date = pd.to_datetime(df["dteday"], format="%Y-%m-%d", errors="raise")
    hours = pd.to_numeric(df["hr"], errors="raise")
    df = df.copy()
    df["timestamp"] = parsed_date + pd.to_timedelta(hours, unit="h")
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df
