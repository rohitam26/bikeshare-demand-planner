# Final Known Limitations & Environment Boundaries

This document consolidates every technical, data, modeling, explainability, operational-scope, and environment boundary verified across Phase 0 and Phase 2.

---

## 1. Data & Weather Availability Limitations

1. **No Day-Ahead Weather Forecasts:** The UCI Bike Sharing dataset contains *realized* target-day weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`), not archived weather forecasts issued before `(D-1) 23:00`. All five weather columns are structurally blocked (`FORBIDDEN_TARGET_OBSERVED_COLUMNS`). Unannounced storms (`weathersit=3`) therefore degrade holdout accuracy (`95.30` MAE, `+90.50` bias on storm slices).
2. **165 Documented Missing Historical Hours:** Out of `17,544` hourly timestamps across 2011–2012, `165` hours are absent (`2` in pre-test calibration `2012-11-08 03:00`, `2012-11-29 03:00`; `2` in 28-day holdout `2012-12-24 04:00`, `2012-12-25 03:00`). Missing actual counts are never fabricated; `ClassicalMSTLArimaForecaster` forward/backward-fills gaps strictly inside pre-origin history for regular 1h STL decomposition.
3. **Sparse Public Holiday Support & Edge Calendars:** Only `21` US/DC holidays exist across 2011–2012. Working-day calendar flags treat Christmas Eve (`2012-12-24`) as a normal weekday (`workingday=1, holiday=0`), yielding the three largest hourly holdout errors (`369.32–405.42` rides).
4. **No Demographic / Individual Rider Data:** The 18-column aggregate schema contains zero user demographics, preventing demographic fairness audits.

---

## 2. Explainability & Sensitivity Validation Limitations

1. **Attribution $\neq$ Causality:** `TreeSHAP` values quantify how the fitted tree ensemble weights pre-origin features relative to `explainer.expected_value`; they do not measure real-world causal demand elasticities.
2. **Genuine Perturbation Failures Preserved Honestly (`14 / 22` Conclusive Valid = `63.6%`):** In `reports/explanation_validation.json` (`27` checks across `Dec 04, 14, 25, 31`), **`8` valid checks fail** (notably trailing 7-day regime uplifts fail on all 4 dates with deltas `-2.1` to `-82.7`) and **`1` check is `INCONCLUSIVE`** (`Dec 25 lag_24h` drop hits a piecewise-constant tree plateau, `delta = 0.0`). Failures are caused by non-monotonic splits across correlated lag/trend features and are intentionally never suppressed or coerced into passes.
3. **Univariate Model Holiday Insensitivity:** `SeasonalNaiveBaseline` and `ClassicalMSTLArimaForecaster` lack holiday features; counterfactual holiday perturbations on those models return `INCONCLUSIVE` (`no_change`) honestly.

---

## 3. Operational Planning & Deployment Environment Boundaries

1. **Aggregate Network-Wide Scope Only:** UCI `cnt` measures system-wide total rentals. The system does **not** contain or claim station-level dock counts, station-to-station OD flows, vehicle GPS telemetry, EV battery state-of-charge, battery swap records, or maintenance logs. All `POST /scenarios` records are strictly labelled `is_hypothetical = TRUE` aggregate stress tests.
2. **External Verification Boundaries:**
   - **Live Supabase Cloud PostgreSQL:** `BLOCKED BY CREDENTIALS` (`SUPABASE_DB_URL` unset and `psql`/`supabase` CLI not installed locally). Migrations (`0001..0004.sql`) and repository/upgrade logic are locally verified via SQLite fallback; cloud push awaits credentials.
   - **Docker Engine:** `Dockerfile` and `docker-compose.yml` are validated structurally, while live `docker build` / `docker compose up` could not execute locally because Docker is not installed on the host (`docker : NOT_FOUND`).
   - **Live Chrome DevTools Screenshots (`04..06`):** `reports/screenshots/01..03*.png` exist from earlier verified captures; fresh `04..06` browser captures failed during this run because Google Chrome remote debugging (`DevToolsActivePort`) was inactive on the host (`PENDING USER ACTION`).
   - **Demo Video & DOCX Archive:** `docs/assignment/Bike Share Demand Planner.docx` is absent locally, and the 3–5 minute live demo video (`demo/video_link.md`) awaits user recording.
