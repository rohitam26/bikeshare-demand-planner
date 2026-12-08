"""Restrained, high-contrast Plotly visualizations driven by shared design tokens."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go

from components.theme import CHART_LAYOUT_DEFAULTS, DESIGN_TOKENS
from mobility_demand.forecasting.prediction_service import DayForecastPackage

DISPLAY_MODEL_NAMES: dict[str, str] = {
    "hist_gradient_boosting": "HistGBR (TUNE-R5)",
    "seasonal_naive_weekly": "Seasonal Naive (t-168h)",
    "classical_mstl_arima": "MSTL + ARIMA",
}


def build_24h_forecast_chart(pkg: DayForecastPackage) -> go.Figure:
    """Build a 24-hour predicted vs. observed actual chart with 80% uncertainty band."""
    hours = [int(ts.hour) for ts in pkg.forecast.timestamps]
    hour_labels = [f"{h:02d}:00" for h in hours]
    preds = [float(x) for x in pkg.forecast.predictions]
    lower = [iv.lower_80 for iv in pkg.reliability.hourly_intervals]
    upper = [iv.upper_80 for iv in pkg.reliability.hourly_intervals]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=hour_labels + hour_labels[::-1],
            y=upper + lower[::-1],
            fill="toself",
            fillcolor="rgba(29, 78, 216, 0.13)",
            line={"color": "rgba(255,255,255,0)"},
            hoverinfo="skip",
            name="80% Pre-Test Uncertainty Band",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=hour_labels,
            y=preds,
            mode="lines+markers",
            name="Predicted Rentals",
            line={"color": DESIGN_TOKENS["primary"], "width": 3},
            marker={"size": 6.5},
            hovertemplate="Hour %{x}<br>Predicted: %{y:.0f} rentals<extra></extra>",
        )
    )

    if pkg.actual_hourly:
        actual_x = [f"{h:02d}:00" for h in hours if h in pkg.actual_hourly]
        actual_y = [pkg.actual_hourly[h] for h in hours if h in pkg.actual_hourly]
        fig.add_trace(
            go.Scatter(
                x=actual_x,
                y=actual_y,
                mode="lines+markers",
                name="Observed Actuals (Eval)",
                line={"color": DESIGN_TOKENS["accent_teal"], "width": 2.2, "dash": "dot"},
                marker={"size": 6, "symbol": "diamond"},
                hovertemplate="Hour %{x}<br>Observed: %{y:.0f} rentals<extra></extra>",
            )
        )

    # Stagger adjacent peak annotations so consecutive peaks (e.g. 17:00 and 18:00) do not overlap
    sorted_peaks = sorted(pkg.explanation.peak_hours, key=lambda p: p.hour)
    prev_hr: int | None = None
    for rank_idx, peak in enumerate(sorted_peaks):
        hr_str = f"{peak.hour:02d}:00"
        is_adjacent = prev_hr is not None and abs(peak.hour - prev_hr) <= 2
        ay_val = -52 if is_adjacent and rank_idx % 2 == 1 else -28
        ax_val = 22 if is_adjacent else 0
        fig.add_annotation(
            x=hr_str,
            y=peak.predicted_demand,
            text=f"Peak {hr_str}",
            showarrow=True,
            arrowhead=2,
            ax=ax_val,
            ay=ay_val,
            font={"size": 11, "color": DESIGN_TOKENS["primary_dark"]},
            bgcolor="rgba(239, 246, 255, 0.94)",
            bordercolor=DESIGN_TOKENS["border"],
            borderwidth=1,
        )
        prev_hr = peak.hour

    fig.update_layout(
        **CHART_LAYOUT_DEFAULTS,
        title={
            "text": (
                f"24-Hour Demand Profile — {pkg.explanation.forecast_date} "
                f"(Origin: {pkg.explanation.forecast_origin})"
            ),
            "x": 0.0,
        },
        xaxis_title="Target Day Hour",
        yaxis_title="Hourly Bike Rentals",
        hovermode="x unified",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.03,
            "xanchor": "left",
            "x": 0.0,
        },
        margin={"l": 48, "r": 24, "t": 84, "b": 48},
        height=440,
    )
    return fig


def build_model_comparison_bar(comp_df: pd.DataFrame) -> go.Figure:
    """Create a grouped bar chart comparing test MAE and RMSE across models."""
    labels = [DISPLAY_MODEL_NAMES.get(str(m), str(m)) for m in comp_df["model_name"]]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=comp_df["mae"],
            name="MAE (Rentals/Hr)",
            marker_color=DESIGN_TOKENS["primary"],
            text=comp_df["mae"].round(2),
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=comp_df["rmse"],
            name="RMSE (Rentals/Hr)",
            marker_color=DESIGN_TOKENS["neutral"],
            text=comp_df["rmse"].round(2),
            textposition="outside",
        )
    )
    max_val = float(max(comp_df["rmse"].max(), comp_df["mae"].max()))
    fig.update_layout(
        **CHART_LAYOUT_DEFAULTS,
        title={"text": "28-Day Holdout Error Comparison (Lower Is Better)", "x": 0.0},
        barmode="group",
        xaxis_title="Forecasting Approach",
        yaxis_title="Error (Rentals / Hour)",
        yaxis_range=[0, max_val * 1.18],
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
        height=390,
        margin={"l": 48, "r": 20, "t": 78, "b": 48},
    )
    return fig


def build_runtime_vs_accuracy_chart(comp_df: pd.DataFrame) -> go.Figure:
    """Plot 28-day CPU wall runtime against test MAE to illustrate operational trade-offs."""
    labels = [DISPLAY_MODEL_NAMES.get(str(m), str(m)) for m in comp_df["model_name"]]
    colors = [
        DESIGN_TOKENS["primary"] if bool(sel) else DESIGN_TOKENS["neutral"]
        for sel in comp_df["selected_for_app"]
    ]
    text_positions = [
        "middle right" if float(rt) < 40.0 else "top center"
        for rt in comp_df["total_evaluation_runtime_sec"]
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=comp_df["total_evaluation_runtime_sec"],
            y=comp_df["mae"],
            mode="markers+text",
            text=labels,
            textposition=text_positions,
            marker={
                "size": 15,
                "color": colors,
                "line": {"width": 1.5, "color": DESIGN_TOKENS["text"]},
            },
            hovertemplate=(
                "<b>%{text}</b><br>28-Day Runtime: %{x:.2f}s<br>"
                "Test MAE: %{y:.2f} rentals/hr<extra></extra>"
            ),
        )
    )
    fig.add_vline(
        x=600,
        line_dash="dash",
        line_color=DESIGN_TOKENS["error"],
        annotation_text="10-min CPU Budget (600s)",
        annotation_position="top left",
    )
    fig.update_layout(
        **CHART_LAYOUT_DEFAULTS,
        title={"text": "Operational Trade-Off: 28-Day CPU Runtime vs. Test MAE", "x": 0.0},
        xaxis_title="28-Day Rolling Evaluation Runtime (Seconds)",
        yaxis_title="28-Day Test MAE (Rentals / Hour)",
        xaxis_range=[-40, 640],
        yaxis_range=[35, 74],
        height=390,
        margin={"l": 48, "r": 20, "t": 78, "b": 48},
    )
    return fig


def build_daily_driver_bar_chart(evidences: list[Any], title: str | None = None) -> go.Figure:
    """Plot horizontal (+/- rentals) driver attributions for the Day-Level explanation panel."""
    if not evidences:
        return go.Figure()
    ordered = sorted(evidences, key=lambda e: abs(float(e.contribution_estimate)))
    labels = [str(e.human_label) for e in ordered]
    vals = [float(e.contribution_estimate) for e in ordered]
    colors = [DESIGN_TOKENS["primary"] if v >= 0 else DESIGN_TOKENS["accent_amber"] for v in vals]
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+,.0f}" for v in vals],
            textposition="outside",
            hovertemplate="%{y}: %{x:+.1f} rentals<extra></extra>",
        )
    )
    max_abs = max((abs(v) for v in vals), default=10.0) * 1.28
    fig.add_vline(x=0.0, line_color=DESIGN_TOKENS["text"], line_width=1)
    fig.update_layout(
        **CHART_LAYOUT_DEFAULTS,
        title={
            "text": title or "Daily Driver Contributions (+/- Rentals vs. Model Baseline)",
            "x": 0.0,
        },
        xaxis_title="Contribution (Rentals)",
        yaxis_title="",
        xaxis_range=[-max_abs, max_abs],
        height=max(230, 52 * len(labels) + 95),
        margin={"l": 16, "r": 36, "t": 48, "b": 40},
    )
    return fig


def build_whatif_comparison_chart(
    orig_24h: list[float],
    pert_24h: list[float],
    model_label: str,
    whatif_label: str = "Modified What-If 24h Forecast",
) -> go.Figure:
    """Overlay original vs. perturbed 24-hour forecasts for counterfactual trust inspection."""
    hour_labels = [f"{h:02d}:00" for h in range(24)]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hour_labels,
            y=orig_24h,
            mode="lines+markers",
            name="Original 24h Forecast",
            line={"color": DESIGN_TOKENS["primary"], "width": 2.8},
            marker={"size": 6},
            hovertemplate="Hour %{x}<br>Original: %{y:.1f} bikes<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hour_labels,
            y=pert_24h,
            mode="lines+markers",
            name=whatif_label,
            line={"color": DESIGN_TOKENS["accent_amber"], "width": 2.5, "dash": "dash"},
            marker={"size": 6, "symbol": "diamond"},
            hovertemplate="Hour %{x}<br>What-If: %{y:.1f} bikes<extra></extra>",
        )
    )
    fig.update_layout(
        **CHART_LAYOUT_DEFAULTS,
        title={"text": f"What-If 24-Hour Shift — {model_label}", "x": 0.0},
        xaxis_title="Target Day Hour",
        yaxis_title="Predicted Hourly Rentals",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
        height=370,
        margin={"l": 48, "r": 24, "t": 72, "b": 44},
    )
    return fig
