"""CLI script to download the UCI Bike Sharing dataset into data/raw/."""

from __future__ import annotations

import json
import logging

from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.data.loader import download_uci_bike_sharing

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def main() -> None:
    result = download_uci_bike_sharing(DEFAULT_CONFIG.data_raw_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
