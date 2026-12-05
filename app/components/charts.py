"""Restrained, high-contrast Plotly visualizations for the operations dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from mobility_demand.forecasting.prediction_service import DayForecastPackage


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
            fillcolor="rgba(37, 99, 235, 0.14)",
            line={"color": "rgba(255,255,255,0)"},
            hoverinfo="skip",
            name="Pre-Test Calibrated 80% Interval",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=hour_labels,
            y=preds,
            mode="lines+markers",
            name="Predicted Hourly Rentals",
            line={"color": "#1d4ed8", "width": 3},
            marker={"size": 7},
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
                name="Observed Actuals (Evaluation Only)",
                line={"color": "#0f766e", "width": 2.2, "dash": "dot"},
                marker={"size": 6, "symbol": "diamond"},
                hovertemplate="Hour %{x}<br>Observed: %{y:.0f} rentals<extra></extra>",
            )
        )

    for peak in pkg.explanation.peak_hours:
        hr_str = f"{peak.hour:02d}:00"
        fig.add_annotation(
            x=hr_str,
            y=peak.predicted_demand,
            text=f"Peak {hr_str}",
            showarrow=True,
            arrowhead=2,
            ay=-28,
            font={"size": 11, "color": "#1e3a8a"},
            bgcolor="rgba(239, 246, 255, 0.9)",
        )

    fig.update_layout(
        title=(
            f"24-Hour Demand Forecast — {pkg.explanation.forecast_date} "
            f"(Origin: {pkg.explanation.forecast_origin})"
        ),
        xaxis_title="Hour of Target Day",
        yaxis_title="Hourly Bike Rentals",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        margin={"l": 45, "r": 25, "t": 75, "b": 45},
        height=430,
        template="plotly_white",
    )
    return fig


def build_model_comparison_bar(comp_df: pd.DataFrame) -> go.Figure:
    """Create a grouped bar chart comparing test MAE and RMSE across models."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=comp_df["model_name"],
            y=comp_df["mae"],
            name="MAE (Hourly Rentals)",
            marker_color="#1d4ed8",
            text=comp_df["mae"].round(2),
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=comp_df["model_name"],
            y=comp_df["rmse"],
            name="RMSE (Hourly Rentals)",
            marker_color="#64748b",
            text=comp_df["rmse"].round(2),
            textposition="outside",
        )
    )
    fig.update_layout(
        title="28-Day Rolling Evaluation: Accuracy Comparison (Lower Is Better)",
        barmode="group",
        xaxis_title="Forecasting Approach",
        yaxis_title="Error (Rentals / Hour)",
        template="plotly_white",
        height=380,
        margin={"l": 45, "r": 25, "t": 65, "b": 45},
    )
    return fig


def build_runtime_vs_accuracy_chart(comp_df: pd.DataFrame) -> go.Figure:
    """Plot 28-day CPU wall runtime against test MAE to illustrate operational trade-offs."""
    colors = ["#1d4ed8" if bool(sel) else "#64748b" for sel in comp_df["selected_for_app"]]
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
            text=comp_df["model_name"],
            textposition=text_positions,
            marker={
                "size": 16,
                "color": colors,
                "line": {"width": 1.5, "color": "#0f172a"},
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
        line_color="#dc2626",
        annotation_text="10-min CPU Budget (600s)",
        annotation_position="top left",
    )
    fig.update_layout(
        title="Operational Trade-Off: 28-Day CPU Runtime vs. Forecast MAE",
        xaxis_title="Total 28-Day Rolling Evaluation Runtime (Seconds)",
        yaxis_title="28-Day Test MAE (Rentals / Hour)",
        xaxis={"range": [-90, 640]},
        yaxis={"range": [35, 73]},
        template="plotly_white",
        height=380,
        margin={"l": 45, "r": 25, "t": 65, "b": 45},
    )
    return fig
