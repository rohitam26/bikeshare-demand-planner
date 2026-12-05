"""CLI script to validate the UCI Bike Sharing hourly dataset and emit reports."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.data.loader import load_hourly_data
from mobility_demand.data.validation import validate_hourly_dataframe

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate hourly bike-sharing dataset.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional CSV path override (defaults to data/raw/hour.csv).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Run schema & data checks without rewriting reports or processed artifacts.",
    )
    args = parser.parse_args()

    df = load_hourly_data(csv_path=args.csv)
    report = validate_hourly_dataframe(df)

    if not args.check_only:
        DEFAULT_CONFIG.reports_dir.mkdir(parents=True, exist_ok=True)
        report_path = DEFAULT_CONFIG.reports_dir / "data_validation.json"
        report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

        DEFAULT_CONFIG.data_processed_dir.mkdir(parents=True, exist_ok=True)
        processed_path = DEFAULT_CONFIG.data_processed_dir / "hour_validated.parquet"
        df.to_parquet(processed_path, index=False)

        DEFAULT_CONFIG.data_sample_dir.mkdir(parents=True, exist_ok=True)
        sample_path = DEFAULT_CONFIG.data_sample_dir / "hour_sample.csv"
        df.head(336).to_csv(sample_path, index=False)

    print(json.dumps(report.model_dump(), indent=2))
    if not report.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
