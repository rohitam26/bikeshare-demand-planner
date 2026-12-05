# Risk Register

| Risk ID | Risk Description | Likelihood | Impact | Mitigation Strategy | Status |
|---|---|---|---|---|---|
| RSK-01 | Target-day leakage via lag `< 24h`, rolling windows, or target-day weather | Medium | Critical | Enforce `build_features(..., forecast_origin)` cutoff checks + automated adversarial leakage test suite | Planned |
| RSK-02 | Classical SARIMA with `s=168` exceeds 10-minute CPU budget or fails to converge | High | High | Benchmark SARIMA explicitly; if `s=168` state-space is infeasible, document benchmark and use justified seasonal classical alternative (e.g., SARIMAX with Fourier weekly terms or MSTL/ExponentialSmoothing) | Planned |
| RSK-03 | `shap` / `numba` incompatibility with `numpy >= 2.0` on Python 3.12 | Medium | Medium | Verify `shap.TreeExplainer` compatibility during `uv sync` and pin compatible versions if needed | Monitoring |
| RSK-04 | Missing hours / DST gaps in UCI Bike Sharing dataset breaking `t - 168h` positional shifts | High | High | Index/lookup by exact `datetime` timestamp (`t - timedelta(hours=168)`), never positional `.shift(168)`, with documented fallback | Planned |
| RSK-05 | Previous GitHub URL `rohitam26/applied-ml-engineering` returned `Repository not found`; migrated to private `rohitam26/mobility-demand-modeling-system`, which advertises `object-format=sha256` and rejects local `sha1` push | Medium | High | Preserve local `sha1` commit history intact; push cleanly once remote is recreated with default `sha1` object format | Blocked |
| RSK-06 | Explanations drift out of sync with model selector in Streamlit UI | Medium | High | Route all UI views through a single prediction & explanation service keyed by model ID; verify with automated model-switch tests | Planned |
