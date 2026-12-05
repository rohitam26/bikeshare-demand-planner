# Data Dictionary — UCI Bike Sharing Hourly Dataset

**Source:** Fanaee-T, Hadi (2013). *Bike Sharing Dataset*, UCI Machine Learning Repository (`https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset`).  
**Raw File:** `data/raw/hour.csv` (`17,379` rows, `2011-01-01 00:00:00` to `2012-12-31 23:00:00`).  
**SHA-256 (`hour.csv`):** `e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f`

## Column Schema & Forecast-Time Availability

| Column | Type | Description | Forecast-Time Classification |
|---|---|---|---|
| `instant` | int | Sequential record index | Identifier / excluded from model features |
| `dteday` | date (`YYYY-MM-DD`) | Calendar date | Known in advance (parsed into `timestamp`) |
| `season` | int (`1..4`) | 1: Winter, 2: Spring, 3: Summer, 4: Fall | Known in advance (calendar-derived) |
| `yr` | int (`0..1`) | 0: 2011, 1: 2012 | Known in advance (calendar year) |
| `mnth` | int (`1..12`) | Month of year | Known in advance |
| `hr` | int (`0..23`) | Hour of day | Known in advance |
| `holiday` | int (`0..1`) | Public holiday indicator | Known in advance (calendar) |
| `weekday` | int (`0..6`) | Day of week (`0=Sun..6=Sat` in UCI encoding) | Known in advance |
| `workingday` | int (`0..1`) | 1 if neither weekend nor holiday, else 0 | Known in advance |
| `weathersit` | int (`1..4`) | Observed weather category | **Unavailable at forecast origin** (excluded) |
| `temp` | float (`0..1`) | Normalized observed temperature | **Unavailable at forecast origin** (excluded) |
| `atemp` | float (`0..1`) | Normalized observed feeling temperature | **Unavailable at forecast origin** (excluded) |
| `hum` | float (`0..1`) | Normalized observed humidity | **Unavailable at forecast origin** (excluded) |
| `windspeed` | float (`0..1`) | Normalized observed wind speed | **Unavailable at forecast origin** (excluded) |
| `casual` | int | Non-registered user rentals | Target component / **unavailable at forecast origin** |
| `registered` | int | Registered user rentals | Target component / **unavailable at forecast origin** |
| `cnt` | int | Total hourly bike rentals (`casual + registered`) | **Prediction target** (available only up to forecast origin) |

## Observed Data Quality Findings (`reports/data_validation.json`)

- **Missing values:** `0` across all columns.
- **Duplicates:** `0` duplicate rows; `0` duplicate timestamps.
- **Chronological order:** Verified strictly increasing.
- **Missing hourly timestamps:** `165` gaps out of `17,544` hourly grid steps (`2011-01-01` to `2012-12-31`), including `2` missing hours inside the final 28-day test window (`2012-12-24` and `2012-12-25` each have `23` observed rows -> `670` observed test hours out of `672` hourly slots). Missing rental counts are **never fabricated**; evaluation matches predictions on observed test timestamps.
- **Target (`cnt`) distribution:** Min `1.0`, Q25 `40.0`, Median `142.0`, Mean `189.46`, Q75 `281.0`, Max `977.0`, Std `181.39`.
