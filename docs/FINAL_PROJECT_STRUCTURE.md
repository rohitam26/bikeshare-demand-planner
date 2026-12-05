# Final Frozen Project Structure & Module Registry

This inventory reflects every directory and file inspected during the Phase 0 audit and locks the final canonical repository structure (no unrequested `warehouse/`, `infrastructure/`, or duplicate scripts).

**Action Status Legend:**
- **`RETAIN`** — Audited, verified, keep as-is.
- **`MODIFY`** — Needs targeted fix/cleanup in Phase 1B / Documentation Reconciliation.
- **`CREATE` (Minimal)** — Missing artifact strictly scoped to Phase 0 audit remediation.
- **`ARCHIVE NOTE`** — Legacy historical status doc superseded by Phase 0 baseline (keep intact for audit trail, mark superseded header where needed).

---

## 1. Root Files & Configuration

| Path | Responsibility | Dependencies | Inputs -> Outputs | Status | Planned Action |
| --- | --- | --- | --- | --- | --- |
| `pyproject.toml` | Project packaging, dependencies, pytest & ruff config | Python `>=3.12,<3.13`, `hatchling` | Declares deps -> wheel build / `uv.lock` | Present & clean | `RETAIN` |
| `uv.lock` | Deterministic dependency lockfile (`77` packages checked) | `uv` | `pyproject.toml` -> exact env | Present & verified | `RETAIN` |
| `.python-version` | Pins Python `3.12` | `uv` / pyenv | Env selection | Present | `RETAIN` |
| `.env.example` | Non-secret env variable template | None | Template -> local `.env` | Present (Phase 1 updated) | `RETAIN` |
| `.gitignore` | Excludes secrets, raw/processed caches, `.joblib`, `.parquet`, `*.db` | Git | Untracked file rules | Present (Phase 1 updated) | `RETAIN` |
| `.github/workflows/ci.yml` | GitHub Actions lint, format, import, and `pytest` CI | `astral-sh/setup-uv@v4` | Push/PR -> pass/fail check | Present & green on `main` | `RETAIN` (add `branches: [main, rap-assignment, "feat/**"]` optionally later) |
| `.streamlit/config.toml` | Streamlit theme palette tokens | Streamlit `>=1.40` | UI colors/typography | Present | `RETAIN` |
| `README.md` | Project overview, metrics, visuals, quickstart, demo link placeholder | Verified artifacts | Docs -> GitHub showcase | Present (has demo video TBD) | `MODIFY` (reconcile API + video link when recorded) |

---

## 2. Core Domain Package (`src/mobility_demand/`)

| Path | Responsibility | Dependencies | Inputs -> Outputs | Status | Planned Action |
| --- | --- | --- | --- | --- | --- |
| `config.py` | Immutable `ProjectConfig` (`DEFAULT_CONFIG`) paths & `random_seed=42`, `test_days=28` | `pathlib`, `os` | Env vars -> paths/settings | Present | `RETAIN` |
| `data/loader.py` | UCI archive download, SHA-256 hashing, read-only CSV -> sorted `timestamp` load | `pandas`, `hashlib`, `zipfile` | UCI ZIP / `hour.csv` -> `DataFrame` | Present & tested | `RETAIN` |
| `data/validation.py` | Schema, types, nulls, duplicates, continuity (`165` missing hrs), range checks | `pandas`, `pydantic` | `DataFrame` -> `DataValidationReport` | Present (`4` tests) | `RETAIN` |
| `features/contract.py` | `(D-1) 23:00` origin math, `FORBIDDEN_TARGET_OBSERVED_COLUMNS`, `LeakageError` guard | `pandas`, `dataclasses` | History + target ts -> `ForecastOriginProvenance` | Present (`6` leakage tests) | `RETAIN` (FROZEN) |
| `features/calendar.py` | Deterministic US holiday & cyclic calendar encoding (`hr`, `weekday`, `season`, `doy`) | `numpy`, `pandas` | Target `DatetimeIndex` -> calendar `DataFrame` | Present | `RETAIN` (FROZEN) |
| `features/builder.py` | Leakage-safe `build_features` & `O(N)` `build_training_dataset` (`lags >= 24h` + rolling) | `features/{contract,calendar}` | History `<= origin` -> `FeatureBuildResult` / `(X, y, meta)` | Present (`4` tests) | `RETAIN` (FROZEN) |
| `models/base.py` | `BaseForecaster` ABC & `ForecastOutput` container | `pandas`, `numpy` | Uniform fit/predict interface | Present | `RETAIN` |
| `models/baseline.py` | Model A: `SeasonalNaiveBaseline` (`t - 168h` + pre-origin fallbacks) | `features/contract`, `models/base` | History -> 24h predictions + lookup trace | Present | `RETAIN` (FROZEN) |
| `models/gradient_boosting.py` | Model B: `HistGBRForecaster` (`HistGradientBoostingRegressor` + background sample) | `sklearn`, `features/builder` | History `<= origin` -> 24h predictions + feature metadata | Present | `RETAIN` (FROZEN) |
| `models/classical_forecaster.py` | Model C: `ClassicalMSTLArimaForecaster` (`MSTL(24,168) + ARIMA(2,0,1)`) | `statsmodels`, `features/contract` | 56d pre-origin series -> deseasonalized + seasonal components | Present | `RETAIN` (FROZEN) |
| `models/registry.py` | `create_default_models` helper | All 3 model classes | Config -> default model instances | Present | `RETAIN` |
| `forecasting/splits.py` | Chronological pre-test vs final `28`-day holdout splitter | `features/contract` | Full `DataFrame` -> `ChronologicalSplit` | Present | `RETAIN` (FROZEN) |
| `forecasting/rolling_origin.py` | Daily rolling `run_rolling_day_ahead_evaluation` engine | `models/base`, `metrics`, `splits` | `df` + `target_dates` -> `RollingBacktestResult` | Present (`2` tests) | `RETAIN` (FROZEN) |
| `forecasting/prediction_service.py` | Loads `tuning_summary.json` (`build_tuned_histgbr_from_summary`), orchestrates `DayForecastPackage` | All domain layers | `(df, target_date, model, calibrator)` -> `DayForecastPackage` | Present | `RETAIN` |
| `evaluation/metrics.py` | `compute_mae_rmse` & `compute_segmented_evaluation` (overall, daily, peak, weekday, holiday) | `numpy`, `pandas` | Predictions + actuals -> metric dict | Present | `RETAIN` |
| `explainability/schema.py` | Pydantic models (`ExplanationEvidence`, `PeakHourExplanation`, `DailyForecastExplanation`) | `pydantic` | Structured explanation payloads | Present | `RETAIN` |
| `explainability/feature_attribution.py` | Exact `TreeSHAP` + 5-group `FACTOR_GROUP_MAP` + 56d comparable-day baseline | `shap`, `features/calendar` | Fitted `HistGBR` + `ForecastOutput` -> `DailyForecastExplanation` | Present | `RETAIN` |
| `explainability/baseline_explanation.py` | Rule lookup explanation (`SeasonalNaive`) & `MSTL` additive component explanation | `feature_attribution.compute_comparable_day_reference` | `ForecastOutput` -> `DailyForecastExplanation` | Present | `RETAIN` |
| `explainability/natural_language.py` | Model dispatcher, plain-language templates, `assert_no_technical_jargon` guard | `re`, explainers | Structured evidence -> jargon-free text | Present (`4` tests) | `RETAIN` |
| `explainability/validation.py` | 4-way (`PASS/FAIL/INCONCLUSIVE/INVALID_TEST`) perturbation audit (`validate_histgbr_perturbations`) | `shap`, `features/builder` | Fitted `HistGBR` + history -> `ExplanationValidationReport` | Present | `RETAIN` |
| `uncertainty/calibrator.py` | Pre-test `[q10, q90]` hourly empirical intervals + forecast-time unusual-day alerts | `numpy`, `pandas`, `pydantic` | Pre-test predictions -> intervals & `DayReliabilityAssessment` | Present | `RETAIN` |
| `recommendations/operator_advisor.py` | Network-wide prep & redistribution window advisor with strict scope limitation | `explainability`, `uncertainty` | Forecast + explanation + reliability -> `OperationalRecommendation` | Present | `RETAIN` |

---

## 3. Operational Backend & Database Layer (`src/mobility_demand/{db,api}/`, `supabase/`)

| Path | Responsibility | Dependencies | Inputs -> Outputs | Status | Planned Action |
| --- | --- | --- | --- | --- | --- |
| `supabase/migrations/202612050001..0003.sql` | Additive PostgreSQL schema (7 tables + RLS + reference seeds) | PostgreSQL / Supabase | SQL -> relational operational store | Present (`LOCALLY TESTED` SQL structure; live Supabase `BLOCKED`) | `MODIFY` (additive `0004` adding `model_expected_daily_baseline` & `comparable_reference_demand` columns cleanly) |
| `src/mobility_demand/db/session.py` | Resolves `SUPABASE_DB_URL` / `MOBILITY_DATABASE_URL` or SQLite fallback engine | `sqlalchemy`, `psycopg` | Env URL -> SQLAlchemy `Engine` | Present | `RETAIN` |
| `src/mobility_demand/db/models.py` | SQLAlchemy 2.0 ORM tables matching SQL schema | `sqlalchemy.orm` | ORM mapping | Present | `MODIFY` (align `0004` reference baseline cols) |
| `src/mobility_demand/db/migrate.py` | Applies Postgres `.sql` migrations or SQLite `create_all` + seed | `psycopg`, `db/repository` | DB URL -> migrated `Engine` | Present | `RETAIN` |
| `src/mobility_demand/db/repository.py` | `ForecastRepository` isolating SQL from routes; atomic save & hypothetical check | `sqlalchemy`, `prediction_service` | Domain package -> persisted ORM rows | Present (`3` tests) | `MODIFY` (persist exact reference baselines) |
| `src/mobility_demand/api/schemas.py` | Pydantic v2 REST request/response contracts (incl. `Hypothetical` guardrails) | `pydantic` | HTTP JSON validation | Present | `MODIFY` (add perturbation validation schema) |
| `src/mobility_demand/api/service.py` | `MobilityForecastService` (SHA-256 calibrator check, idempotency, domain dispatch) | `db/repository`, `prediction_service` | API payloads -> DB + domain execution | Present | `MODIFY` (fix `EX-01` hydration baseline; add live perturbation method `EX-02`) |
| `src/mobility_demand/api/routes.py` | Thin FastAPI routes (`/health`, `/models`, `/forecasts`, `/explanations`, `/scenarios`) | `fastapi`, `api/service` | HTTP -> JSON / `200,201,404,422,503` | Present (`5` tests) | `MODIFY` (add `POST /forecasts/{id}/perturbations`) |
| `src/mobility_demand/api/app.py` | FastAPI factory & lifespan migration hook | `fastapi`, `db/migrate` | ASGI `app` | Present | `RETAIN` |

---

## 4. Streamlit Dashboard (`app/`), CLI (`scripts/`), Artifacts & Tests (`tests/`)

| Path | Responsibility | Status | Planned Action |
| --- | --- | --- | --- |
| `app/components/api_client.py` | `MobilityAPIClient` (HTTP or ASGI `TestClient`) + `package_from_api_detail` hydration | Present (`EX-02` note) | `MODIFY` (wire perturbation endpoint cleanly) |
| `app/components/state.py` | Cached UI state loaders delegating forecasts/scenarios to `MobilityAPIClient` | Present | `RETAIN` |
| `app/components/{charts,theme}.py` | Plotly forecast bands & centralized CSS/token system | Present | `RETAIN` |
| `app/Home.py` | Forecast Explorer page (date/model switch, KPIs, bands, peaks, explanations, advice, scenario planner) | Present (`AppTest` passing) | `RETAIN` |
| `app/pages/01_Model_Laboratory.py` | Pre-test vs 28d holdout benchmark charts, tuning logs & live `/models` catalog | Present | `RETAIN` |
| `app/pages/02_Explanation_and_Trust.py` | Attribution evidence, persisted perturbation audit, interactive slider & leakage catalog | Present (`EX-02` direct fit bug) | `MODIFY` (route interactive slider through FastAPI `/forecasts/{id}/perturbations`) |
| `scripts/*.py` (`11` scripts) | `download_data`, `validate_data`, `run_eda`, `run_tuning`, `run_evaluation`, `run_explanation_validation`, `run_advanced_experiments`, `run_adversarial_and_residual_analysis`, `generate_comparison_visuals`, `security_audit`, `run_api` | Present & verified | `RETAIN` |
| `data/raw/hour.csv` & `data/sample/hour_sample.csv` | Immutable raw UCI dataset (`17,379` rows) & CI sample | Present | `RETAIN` (IMMUTABLE) |
| `artifacts/evaluation/*` & `experiments/results/*` | Frozen `test_predictions_28d.parquet`, `pretest_residual_calibrator.joblib`, `tuning_*` | Present & hash-verified | `RETAIN` (FROZEN) |
| `reports/*` | `model_comparison.csv`, `evaluation_summary.json`, `explanation_validation.json`, `figures/01..08`, `screenshots/01..03` | Present & verified | `RETAIN` (FROZEN) |
| `tests/{unit,leakage,explainability,app}/` | `38` automated tests covering data, splits, features, models, rolling eval, leakage, explainability, DB, API, UI | All `38` passing | `RETAIN` + extend tests for `EX-01`/`EX-02` |
