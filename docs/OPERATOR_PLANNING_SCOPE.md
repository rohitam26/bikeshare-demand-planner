# Operational Planning Scope & Domain Boundaries (Phase 0 Freeze)

**Domain Context:** Urban bike-share operators rely on next-day hourly demand visibility to plan field crew shifts, rebalancing staging, and fleet readiness prior to `08:00` morning and `17:00–18:00` evening peaks. Public operator patterns (e.g., SmartBike, Yulu) are used solely as conceptual **operational design references**; this system claims **zero live integration, partnership, or proprietary data access** with any commercial operator.

---

## 1. Strict Dataset Capabilities vs. Unsupported Operational Claims

**Official Data Asset:** UCI Bike Sharing hourly dataset (`data/raw/hour.csv`, `17,379` aggregate city-wide hourly rental observations, Capital Bikeshare Washington D.C. 2011–2012).

| Operational Dimension | Supported by UCI Dataset? | Audited System Behavior (`operator_advisor.py` & API `/scenarios`) | Strict Prohibition |
| --- | :---: | --- | --- |
| **City-wide aggregate hourly demand (`cnt`)** | **YES** | Forecasted across `24` hours (`00:00`–`23:00`) from `(D-1) 23:00` with 80% empirical bands. | Never extrapolate missing hours (`165` historical gaps) into synthetic actuals. |
| **Daily prep & rebalancing windows** | **YES (Aggregate)** | `operator_advisor.py` identifies top-3 peak hours, 1h pre-peak prep windows, overnight staging (`00:00–05:00`), and midday lull windows. | Recommendations must always render `scope_limitation`. |
| **Station-level inventory / dock shortages** | **NO** | Explicitly excluded in `OperationalRecommendation.scope_limitation`. | **FORBIDDEN** to fabricate station IDs, dock emptiness, or kiosk queues. |
| **Origin–Destination (OD) station trips** | **NO** | Not collected or simulated. | **FORBIDDEN** to claim route-level rebalancing paths or corridor OD matrices. |
| **Vehicle GPS telemetry** | **NO** | Not collected or simulated. | **FORBIDDEN** to claim live bike tracking or geofence alerts. |
| **EV Battery State-of-Charge (SoC) / swapping / maintenance history** | **NO** | Mechanical classic bike dataset (`2011–2012`); zero e-bike SoC or repair logs exist. | **FORBIDDEN** to invent battery swap counts, charger utilization, or repair tickets. |

---

## 2. Hypothetical Capacity Planning Scenarios (`POST /scenarios`)

To give operations coordinators interactive decision support within supported data bounds, the system allows **system-wide aggregate capacity stress testing** anchored to a persisted 24-hour forecast (`forecast_runs`):

1. **Inputs:** Operator supplies hypothetical `fleet_capacity` (assumed active city-wide bicycles available) and `demand_multiplier` (`(0.0, 5.0]`, simulating e.g. `+20%` city event surge).
2. **Outputs:** `adjusted_daily_total`, `adjusted_peak_demand`, and `capacity_utilization_pct = (adjusted_peak_demand / fleet_capacity) * 100`.
3. **Mandatory Simulation Guardrails:**
   - Every scenario persists `is_hypothetical = TRUE` enforced by both Pydantic (`Literal[True]`) and SQL `CHECK (is_hypothetical = TRUE)`.
   - Must always display explicit disclaimer: *"Hypothetical capacity stress test only; does not alter official forecasts or actual data."*
   - Must never present simulated `fleet_capacity` as real observed fleet telemetry.
