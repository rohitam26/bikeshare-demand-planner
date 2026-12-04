"""Streamlit AppTest smoke and interaction tests across all dashboard pages."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_AVAILABLE = (PROJECT_ROOT / "data" / "raw" / "hour.csv").exists() and (
    PROJECT_ROOT / "artifacts" / "evaluation" / "pretest_residual_calibrator.joblib"
).exists()


def test_home_forecast_explorer_renders_and_switches_model() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "Home.py"), default_timeout=30)
    at.run()
    assert not at.exception

    if not DATA_AVAILABLE:
        # In clean CI without raw data downloaded, verify graceful empty-state error handling
        assert len(at.error) >= 1
        return

    assert len(at.metric) >= 5
    assert len(at.dataframe) >= 1

    # Switch date to Christmas Day (2012-12-25) and switch model to Baseline
    date_box = at.sidebar.selectbox[0]
    model_box = at.sidebar.selectbox[1]
    holiday_option = next(opt for opt in date_box.options if "2012-12-25" in opt)
    date_box.set_value(holiday_option).run()
    assert not at.exception
    assert len(at.warning) >= 1  # High Uncertainty warning on Christmas Day

    baseline_option = next(opt for opt in model_box.options if "Baseline" in opt)
    model_box.set_value(baseline_option).run()
    assert not at.exception


def test_secondary_streamlit_pages_render_without_error() -> None:
    for rel_path in (
        "app/pages/1_Model_Comparison.py",
        "app/pages/2_Explanation_Validation.py",
        "app/pages/3_Methodology_and_Reliability.py",
    ):
        at = AppTest.from_file(str(PROJECT_ROOT / rel_path), default_timeout=30)
        at.run()
        assert not at.exception, f"Exception on {rel_path}: {at.exception}"
