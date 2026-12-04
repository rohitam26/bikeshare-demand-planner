"""Known-in-advance calendar feature derivation matching UCI Bike Sharing encoding."""

from __future__ import annotations

import numpy as np
import pandas as pd

# US federal / DC public holidays observed in the 2011-2012 UCI dataset,
# derived purely from calendar schedule (known in advance).
KNOWN_US_HOLIDAYS_2011_2012: frozenset[str] = frozenset(
    {
        "2011-01-17",
        "2011-02-21",
        "2011-04-15",
        "2011-05-30",
        "2011-07-04",
        "2011-09-05",
        "2011-10-10",
        "2011-11-11",
        "2011-11-24",
        "2011-12-26",
        "2012-01-02",
        "2012-01-16",
        "2012-02-20",
        "2012-04-16",
        "2012-05-28",
        "2012-07-04",
        "2012-09-03",
        "2012-10-08",
        "2012-11-12",
        "2012-11-22",
        "2012-12-25",
    }
)


def _uci_season(ts: pd.Timestamp) -> int:
    """Return UCI astronomical season (1=Winter, 2=Spring, 3=Summer, 4=Fall)."""
    md = (ts.month, ts.day)
    if (3, 21) <= md <= (6, 20):
        return 2
    if (6, 21) <= md <= (9, 22):
        return 3
    if (9, 23) <= md <= (12, 20):
        return 4
    return 1


def build_known_calendar_frame(
    target_timestamps: pd.DatetimeIndex,
    holiday_dates: frozenset[str] | None = None,
) -> pd.DataFrame:
    """Construct known-in-advance calendar attributes for ``target_timestamps``.

    Matches UCI Bike Sharing encodings:
    - ``weekday``: 0=Sunday .. 6=Saturday
    - ``yr``: years since 2011 (`0` for 2011, `1` for 2012, etc.)
    - ``workingday``: 1 if weekday in Mon-Fri and not a holiday
    """
    if len(target_timestamps) == 0:
        raise ValueError("target_timestamps cannot be empty.")

    holidays = holiday_dates if holiday_dates is not None else KNOWN_US_HOLIDAYS_2011_2012
    ts_index = pd.DatetimeIndex(pd.to_datetime(target_timestamps))
    date_strs = ts_index.strftime("%Y-%m-%d")

    hr = ts_index.hour.to_numpy(dtype=int)
    weekday = ((ts_index.day_of_week + 1) % 7).to_numpy(dtype=int)
    mnth = ts_index.month.to_numpy(dtype=int)
    yr = (ts_index.year - 2011).to_numpy(dtype=int)
    season = np.array([_uci_season(t) for t in ts_index], dtype=int)
    day_of_year = ts_index.day_of_year.to_numpy(dtype=int)
    is_weekend = np.isin(weekday, [0, 6]).astype(int)
    holiday = np.array([1 if d in holidays else 0 for d in date_strs], dtype=int)
    workingday = ((is_weekend == 0) & (holiday == 0)).astype(int)

    return pd.DataFrame(
        {
            "timestamp": ts_index,
            "hr": hr,
            "weekday": weekday,
            "mnth": mnth,
            "season": season,
            "yr": yr,
            "day_of_year": day_of_year,
            "is_weekend": is_weekend,
            "holiday": holiday,
            "workingday": workingday,
            "hr_sin": np.sin(2.0 * np.pi * hr / 24.0),
            "hr_cos": np.cos(2.0 * np.pi * hr / 24.0),
            "weekday_sin": np.sin(2.0 * np.pi * weekday / 7.0),
            "weekday_cos": np.cos(2.0 * np.pi * weekday / 7.0),
            "doy_sin": np.sin(2.0 * np.pi * day_of_year / 366.0),
            "doy_cos": np.cos(2.0 * np.pi * day_of_year / 366.0),
        }
    )
