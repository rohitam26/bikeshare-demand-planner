# System Architecture — Bike-Share Demand Planner with Explainable Forecasts

## 1. Architectural Principles

1. **Strict separation of concerns:** Data ingestion, forecast-origin feature engineering, forecasting models, evaluation, explainability, uncertainty calibration, and recommendations live in `src/mobility_demand/`. The Streamlit UI (`app/`) consumes these services without duplicating forecasting or explanation logic.
2. **Single Forecast-Origin Contract:** Every forecasting model receives only historical data strictly up to `forecast_origin` (`<= target_date - 1h`) and known-in-advance target calendar timestamps. Target-day actual demand and observed target-day weather are structurally inaccessible during feature construction.
3. **Reproducibility & Artifact-Backed UI:** Tuning runs, 28-day rolling backtests, model comparison tables, and perturbation validation results are saved under `experiments/results/`, `reports/`, and `artifacts/` so the Streamlit dashboard reads verified artifacts and runs consistent live inference.

## 2. System Data Flow

```mermaid
flowchart LR
    Raw["Raw UCI Dataset<br/>data/raw/hour.csv"] --> Val["Data Validation & Ingestion<br/>data/loader.py & validation.py"]
    Val --> Split["Chronological Splitter<br/>Pre-test vs Final 28-day Holdout"]
    Split --> Origin["Forecast Origin Contract<br/>cutoff = D - 1 day 23:00"]
    Origin --> Feat["Leakage-Safe Feature Builder<br/>features/builder.py"]
    Feat --> Models["Forecasting Models<br/>Baseline | HistGBR | Classical"]
    Models --> Eval["Rolling 24h Evaluator<br/>MAE, RMSE, Runtime"]
    Models --> Exp["Explainability Engine<br/>TreeSHAP / Rule Attribution"]
    Split --> Unc["Uncertainty Calibrator<br/>Pre-test Residuals + Calendar Support"]
    Exp --> ValExp["Perturbation Validator<br/>Direction & Magnitude Checks"]
    Models --> Rec["Operator Advisor<br/>Aggregate Peak & Prep Windows"]
    Eval --> UI["Streamlit Dashboard<br/>app/Home.py & pages/"]
    Exp --> UI
    Unc --> UI
    ValExp --> UI
    Rec --> UI
```

## 3. Module Responsibilities

| Package / Directory | Responsibility |
|---|---|
| `src/mobility_demand/data/` | Raw data acquisition, immutable loading, schema & timestamp continuity validation |
| `src/mobility_demand/features/` | Forecast-origin cutoff enforcement, calendar indicators, lag & rolling demand features |
| `src/mobility_demand/models/` | Common forecaster interface; Seasonal Naive, HistGradientBoosting, Classical time-series |
| `src/mobility_demand/forecasting/` | Chronological splits, rolling 24-hour daily backtest runner, prediction service |
| `src/mobility_demand/evaluation/` | MAE/RMSE metrics, segmented error analysis, runtime & comparison reporting |
| `src/mobility_demand/explainability/` | TreeSHAP attribution, baseline explanation, factor grouping, NL rendering, perturbation validation |
| `src/mobility_demand/uncertainty/` | Pre-test residual calibration, empirical intervals, holiday/rare-calendar flagging |
| `src/mobility_demand/recommendations/` | Aggregate peak-hour preparation and redistribution window guidance |
| `app/` | Streamlit multi-view operator dashboard (`Home.py`, `pages/`, `components/`) |
| `scripts/` | Reproducible CLI entry points for download, validation, EDA, tuning, evaluation |
| `tests/` | Unit, integration, leakage-prevention, explainability, and app smoke tests |
