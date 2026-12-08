# Dashboard Design System Guide

This document describes the **actual implemented design tokens, shared components, responsive layout conventions, and screenshot standards** used across the **Bike-Share Demand Planner with Explainable Forecasts** UI (`app/Home.py`, `app/pages/`, and `app/components/`), part of the **Mobility Demand Modeling System**.

---

## 1. Design Principles

1. **Clarity Over Decoration:** Every surface, border, and color serves analytical readability. Excessive gradients, drop-shadow glow, and unnecessary animation are intentionally omitted.
2. **Honest Status & Separation:** Point forecasts, statistical attributions, empirical uncertainty bands, and non-causal scope boundaries are visually separated rather than blended into ambiguous summaries.
3. **Color-Independent Communication:** Reliability banners and perturbation outcomes always pair semantic surface colors with explicit text tags (`[Normal]`, `[Elevated Uncertainty]`, `[High Uncertainty]`, `[PASS]`, `[FAIL]`, `[INCONCLUSIVE]`, `[INVALID_TEST]`).
4. **Centralized Restraint:** Tokens live in `.streamlit/config.toml` and `app/components/theme.py` so pages never duplicate ad-hoc CSS blocks.

---

## 2. Color Tokens & Semantic Roles

Defined in [`.streamlit/config.toml`](../.streamlit/config.toml) and `DESIGN_TOKENS` inside [`app/components/theme.py`](../app/components/theme.py):

| Token Key | Hex Value | Semantic Role |
|---|---|---|
| `primary` | `#1D4ED8` | Primary analytical series (predicted demand), HistGBR highlight, keyboard `:focus-visible` ring |
| `primary_dark` | `#1E3A8A` | Peak annotation labels and high-contrast blue accents |
| `primary_soft` | `#EFF6FF` | Subtle peak annotation badge background (`rgba(239, 246, 255, 0.94)`) |
| `accent_teal` | `#0F766E` | Secondary analytical comparison series (observed actuals during historical evaluation) |
| `bg` | `#FFFFFF` | Main application canvas and Plotly paper background |
| `surface` | `#F8FAFC` | Metric card background, sidebar surface, and Plotly plot area |
| `text` | `#0F172A` | Primary headings, metric values, and body copy |
| `muted_text` | `#475569` | High-contrast secondary captions, subtitles, and metric labels |
| `border` | `#CBD5E1` | Zero-line axis dividers and peak badge borders |
| `border_subtle` | `#E2E8F0` | Metric card borders, native `st.container(border=True)` borders, and Plotly grid lines |
| `success` | `#15803D` | Normal forecast reliability indicator |
| `warning` | `#B45309` | Holiday / elevated-uncertainty alert emphasis |
| `error` | `#B91C1C` | 10-minute CPU budget threshold line (`600s` vertical dashed line in Model Laboratory) |
| `neutral` | `#64748B` | Comparative baseline/classical bars and non-selected model markers |

---

## 3. Typography Hierarchy

Configured via sans-serif system/Streamlit stack and `app/components/theme.py`:
- **Page Title (`h1`):** `1.85rem` desktop (`1.45rem` below `768px`), line-height `1.22`, tight tracking (`-0.02em`), color `#0F172A`. Rendered via `render_page_header(title, subtitle)`.
- **Page Subtitle (`.md-subtitle`):** `0.95rem`, line-height `1.45`, color `#475569`.
- **Section Headings (`subheader` / `h2` / `h3`):** `#0F172A`, clear chronological/functional numbering where multi-stage separation matters (e.g., `1. Untouched 28-Day Holdout Benchmark` vs. `2. Pre-Test Validation & Model Selection` in Model Laboratory).
- **Metric Labels & Values:** Labels `0.84rem` (`white-space: normal` so long labels wrap instead of truncating); values `1.55rem` desktop (`1.3rem` mobile).

---

## 4. Spacing, Card & Layout Conventions

- **Main Content Width:** `max-width: 1280px`, `padding-top: 1.5rem`, `padding-bottom: 2.25rem` (`1rem` top and `0.9rem` horizontal padding at `<= 768px`).
- **Metric Grid Discipline:** Maximum `3` metrics per horizontal row (`st.columns(3)`) rather than `5` columns, eliminating mid-word label clipping on `1440px`, `1280px`, and `768px` viewports.
- **Bordered Content Cards:** Built with Streamlit's native `st.container(border=True)` (rendering Markdown natively inside consistent rounded borders without brittle inline HTML).
- **Full-Width Evidence Tables:** Multi-column tables with long driver names or interpretations render full width rather than compressed into half-width side-by-side splits.

---

## 5. Shared UI Components & Their Responsibilities

- `app/components/theme.py`:
  - `DESIGN_TOKENS` & `CHART_LAYOUT_DEFAULTS`: Single source of color, typography, and Plotly canvas defaults.
  - `apply_dashboard_theme()`: Injects centralized CSS cleanly once per page render.
  - `render_page_header(title, subtitle)`: Standardizes page title + muted subtitle across all three pages.
  - `render_reliability_banner(level, message)`: Standardizes forecast-time reliability banners (`[Normal]`, `[Elevated Uncertainty]`, `[High Uncertainty]`) mapped to `st.success`, `st.info`, and `st.warning`.
- `app/components/charts.py`:
  - `DISPLAY_MODEL_NAMES`: Maps internal model identifiers to concise human-readable display labels (`HistGBR (TUNE-C4)`, `Seasonal Naive (t-168h)`, `MSTL + ARIMA`).
  - `build_24h_forecast_chart()`, `build_model_comparison_bar()`, `build_runtime_vs_accuracy_chart()`: Interactive Plotly visualizations inheriting `CHART_LAYOUT_DEFAULTS`.
- `app/components/state.py`:
  - `MODEL_LABELS`: Sidebar selectbox labels sized to avoid ellipsis truncation while keeping `"Baseline"` cleanly searchable by integration tests.
  - Cached loaders (`@st.cache_data`, `@st.cache_resource`) over immutable artifacts and `prediction_service.create_forecast_package_for_day()`.

---

## 6. Chart Presentation Conventions

- **Consistent Layout:** All Plotly charts apply `CHART_LAYOUT_DEFAULTS` (`plotly_white`, `#FFFFFF` outer paper, `#F8FAFC` plot canvas, `#E2E8F0` gridlines, `#0F172A` axis text).
- **24-Hour Profile Chart (`build_24h_forecast_chart`):** Shaded `80% Pre-Test Uncertainty Band` (`rgba(29, 78, 216, 0.13)`), solid primary prediction line (`#1D4ED8`), dotted teal evaluation actuals (`#0F766E`, omitted automatically on future dates), top-aligned horizontal legend, and staggered peak annotations (`Peak HH:00`) when adjacent peaks occur within `2` hours.
- **Benchmark Charts:** Left-aligned titles, explicit axis units (`Rentals / Hour`, `Seconds`), exterior value labels on bar charts, and headroom (`1.18x` max value) to prevent label clipping.

---

## 7. Responsive Behavior & Known Streamlit Boundaries

Verified via headless Chrome DevTools across all three pages at `1440x900`, `1280x800`, `768x1024`, and `390x844`:
- **Horizontal Overflow (`scrollWidth - innerWidth`):** `0 px` across all `12` page × viewport combinations, with `0` clipped headings.
- **Mobile Stacking (`390px`):** Streamlit automatically stacks multi-column metric rows and side-by-side chart/card grids vertically (`361px` full-width metric cards). Wide data tables (`st.dataframe`) scroll horizontally inside their own container rather than overflowing the document viewport.
- **Known Streamlit Boundary:** At `768px` tablet width, `st.columns(4)` on Page 3 (`PASS / FAIL / INCONCLUSIVE / INVALID_TEST`) narrows individual metric boxes to `~170px` before collapsing at Streamlit's `<= 640px` breakpoint. Expanding the sidebar on `<= 768px` overlays or narrows the main area temporarily until collapsed via Streamlit's sidebar toggle.

---

## 8. Accessibility Considerations

- **Contrast:** Dark slate foreground text (`#0F172A`) on light `#FFFFFF` / `#F8FAFC` surfaces and `#475569` muted captions preserve strong legibility.
- **Keyboard Focus & Reduced Motion:** `:focus-visible` applies a `2px solid #1D4ED8` outline on buttons, comboboxes, inputs, and summary elements; `@media (prefers-reduced-motion: reduce)` disables transitions/animations.
- **Color Independence:** Alert banners prefix explicit text levels (`[Normal]`, `[High Uncertainty]`) and counterfactual validation tables include explicit `[PASS]` / `[FAIL]` / `[INCONCLUSIVE]` / `[INVALID_TEST]` labels.
- **Boundary:** While practical contrast, focus, label clarity, and reduced-motion checks were verified, no formal full WCAG compliance audit claim is made.

---

## 9. Screenshot Capture Standards

Dashboard screenshots stored in `reports/screenshots/` follow these capture rules:
1. Captured directly from the running local application (`uv run streamlit run app/Home.py --server.headless true`) after UI changes settle cleanly (all spinners finished, Plotly SVGs rendered).
2. Consistent desktop viewport (`1440px` width, `100%` browser zoom), zero DevTools panes, terminal windows, or desktop chrome visible.
3. Three canonical screenshots curated:
   - `app/pages/01_Operator_Planning.py`, `app/pages/02_Model_Laboratory.py`, `app/pages/03_Explanation_and_Trust.py`, and `app/Home.py` share `DESIGN_TOKENS`, `apply_dashboard_theme()`, and `render_page_header()`.
- `reports/screenshots/01_forecast_explorer.png` (`2012-12-14` or primary dashboard view, `HistGradientBoosting (Selected Best)`)
   - `reports/screenshots/02_model_laboratory.png` (Holdout table, Tuning & 4-Regime Weather Realism Audit)
   - `reports/screenshots/03_explanation_and_trust.png` (28-day Trust Audit + Live What-If Counterfactual Tool)

---

## 10. Adding Future UI Changes Safely

When adding or modifying dashboard views:
1. Reuse `DESIGN_TOKENS`, `CHART_LAYOUT_DEFAULTS`, `apply_dashboard_theme()`, `render_page_header()`, and `render_reliability_banner()` from `app/components/theme.py` rather than adding inline `<style>` blocks.
2. Keep `st.columns(...)` at `<= 3` columns per KPI row and format dataframes with `st.column_config` instead of raw column names.
3. Verify zero regressions using `uv run pytest tests/app/` (confirming `MODEL_LABELS` keeps `"Baseline"`, holiday warning triggers `st.warning`, and future date `2013-01-01` shows `Future / Unavailable`) and re-inspect live `1440px` + `390px` captures before committing.
