# System Limitations & Operational Boundaries

1. **Exclusion of Target-Day Weather Forecasts:**
   - The UCI Bike Sharing dataset contains *observed* meteorological measurements (`temp`, `hum`, `windspeed`, `weathersit`), not archived 24-hour-ahead weather forecasts.
   - Excluding observed target-day weather prevents future leakage, but means unpredicted rainstorms, snow, or sudden temperature swings on day $D$ remain unmodeled variance.

2. **Aggregate City-Wide Demand Granularity:**
   - The target variable (`cnt`) reflects total hourly rentals across the entire bike-share network.
   - Operational recommendations identify peak demand windows and network-wide staging periods; they do **not** identify which specific docking stations will empty or fill, nor do they compute truck routing or station-level bike transfers.

3. **Sparse Public Holiday Sample Size:**
   - Only `21` public holidays exist across the two-year 2011–2012 dataset (`500` hourly rows out of `17,379`), covering diverse seasons and days of week (e.g., Thanksgiving vs. Christmas Day vs. Independence Day).
   - Holiday forecasts carry structurally higher variance and are explicitly flagged as *High Uncertainty*.

4. **Non-Causal Explainability:**
   - TreeSHAP feature attributions and perturbation checks verify model fidelity and sensitivity within the trained regressor; they do not establish real-world causal interventions.

5. **Historical Timestamp Gaps:**
   - `165` hourly slots are absent in the raw UCI dataset (`2` inside the final 28-day test period on Dec 24 and Dec 25). Missing counts are never fabricated; lag lookups apply deterministic pre-origin fallbacks and evaluation is computed strictly over observed timestamps.
