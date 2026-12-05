# Explanation Methodology Write-Up

**System:** Mobility Demand Modeling System — Explainable Bike-Share Operations  
**Scope:** Model-faithful, leakage-free day-ahead demand explanations for non-technical operations staff.

## 1. Design Principle: Model Fidelity Over Generic Prose

Operator explanations must reflect how the **currently selected model** actually computes its forecast. Generic rule-based blurbs that stay static when the user switches models violate trust. Accordingly, the explainability engine (`src/mobility_demand/explainability/`) dispatches strictly by model family:

1. **Gradient Boosting Forecaster (`HistGradientBoostingRegressor`):** Uses exact **TreeSHAP** (`shap.TreeExplainer`) over the exact feature vector built at `forecast_origin`.
2. **Seasonal Naive Baseline (`SeasonalNaiveBaseline`):** Uses direct rule attribution citing the exact observed timestamp seven days earlier ($t - 168\text{h}$) or its documented pre-origin fallback.
3. **Classical Benchmark (`ClassicalMSTLArimaForecaster`):** Uses the exact additive decomposition components returned by `MSTL(24, 168) + ARIMA(2,0,1)` (deseasonalized trend level + 24-hour daily cycle + 168-hour weekly cycle).

## 2. Grouping & Plain-Language Translation

Raw internal feature names (`hum`, `cnt`, `lag_168h`, `max_leaf_nodes`) never appear in operator-facing text. Individual TreeSHAP values are summed without overlap into five domain concepts:

- **Time of day** (`hr`, cyclic hour encodings)
- **Day of week and holiday schedule** (`weekday`, `workingday`, `holiday`, weekend indicator)
- **Seasonal calendar and year-over-year level** (`mnth`, `season`, `yr`, day of year)
- **Demand at this hour during previous weeks** (`lag_168h`, `lag_336h`, 4-week same-hour rolling average/volatility)
- **Demand observed during recent days** (`lag_24h`, recent 24-hour / 7-day / 28-day levels and trend)

Additive reconciliation is verified programmatically on every forecast:

$$\hat{y}_{\text{raw}}(x) = \phi_0 + \sum_{g \in \text{groups}} \phi_g(x)$$

Day-level contributions sum the 24 hourly group attributions without double-counting, reconciling with $24\phi_0$ within floating-point tolerance (`< 1e-2`).

## 3. Comparable-Day Reference & Top-3 Peak Hours

Operators judge demand relative to a familiar baseline, not an abstract global mean. We define the **comparable typical day** mathematically as the pre-origin 56-day mean hourly profile across matching day types (typical working days vs. non-working/holiday days). For each day, the system reports:
- Projected daily total vs. comparable typical day total (`+X` / `-X` rentals)
- Top three predicted peak hours with expected rentals, reference values, and leading model-derived drivers.

## 4. Uncertainty & Forecast-Time Reliability

Empirical 80% error bands are calibrated strictly on **pre-test chronological validation residuals** (`q10`, `q90` per hour of day). Unusual-day warnings (*Normal*, *Elevated Uncertainty*, *High Uncertainty*) use **only forecast-time signals**: scheduled public holidays, sparse seasonal/weekday historical support, elevated 7-day pre-origin volatility, or extreme prior-day demand. Target-day observed weather and actual target-day demand never trigger warnings.

## 5. Counterfactual Validation & Limitations

To verify that explanations reflect true model sensitivity, `validate_histgbr_perturbations` perturbs legitimate forecast-time inputs (e.g., increasing/decreasing previous-week same-hour demand or recent 7-day demand, and synthetically toggling holiday status on a commute peak) and confirms the prediction shifts in the stated direction.

**Key Limitations:**
1. *Attribution $\neq$ Causation:* TreeSHAP measures how the trained model weights historical patterns, not real-world causal demand elasticities.
2. *No Day-Ahead Weather Input:* Because UCI records observed weather rather than archived forecasts, target-day weather shocks cannot be explained or anticipated in advance.
3. *Aggregate Network Scope:* Explanations apply to system-wide hourly rentals and cannot identify station-level dock imbalances.
