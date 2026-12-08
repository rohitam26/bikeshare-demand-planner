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
        assert len(at.error) >= 1
        return

    assert len(at.metric) >= 5
    assert len(at.dataframe) >= 2
    assert len(at.sidebar.button) >= 3
    assert any("Holdout" in m.value for m in at.metric)
    assert any(
        "AUTO-DISPATCH READY" in m.value or "HUMAN DISPATCH REVIEW REQUIRED" in m.value
        for m in at.markdown
    )
    assert any("28-Day Test Error Summary" in m.value for m in at.sidebar.markdown)

    date_box = at.sidebar.selectbox[0]
    model_box = at.sidebar.selectbox[1]

    # Switch to Christmas Eve (Dec 24) & Dec 26 -> exactly one consolidated warning banner each
    for u_date in ("2012-12-24", "2012-12-26"):
        u_opt = next(opt for opt in date_box.options if u_date in opt)
        date_box.set_value(u_opt).run()
        assert not at.exception
        assert len(at.warning) == 1
        assert len(at.info) == 0

    # Switch to Christmas Day -> High Uncertainty warning + HUMAN DISPATCH REVIEW REQUIRED
    holiday_option = next(opt for opt in date_box.options if "2012-12-25" in opt)
    date_box.set_value(holiday_option).run()
    assert not at.exception
    assert len(at.warning) >= 1
    assert any("HUMAN DISPATCH REVIEW REQUIRED" in m.value for m in at.markdown)

    # Verify Tab 2 What-If cites schedule when shift=0 and schedule_override != 'keep'
    at.slider(key="home_whatif_shift").set_value(0).run()
    at.selectbox(key="home_whatif_schedule").set_value("simulate_holiday").run()
    assert not at.exception
    assert any("Day of week and holiday schedule" in m.value for m in at.markdown)

    # Switch model to Baseline -> updates cleanly
    baseline_option = next(opt for opt in model_box.options if "Baseline" in opt)
    model_box.set_value(baseline_option).run()
    assert not at.exception

    # Switch back to HistGradientBoosting & verify date & model reactivity on Day Coverage and Test Error metrics
    hist_option = next(opt for opt in model_box.options if "HistGradientBoosting" in opt)
    model_box.set_value(hist_option).run()
    assert not at.exception
    dec14_opt = next(opt for opt in date_box.options if "2012-12-14" in opt)
    date_box.set_value(dec14_opt).run()
    assert not at.exception
    cov_dec14 = next(f"{m.value} | {m.delta}" for m in at.metric if "Holdout" in m.value)
    mae_dec14 = next(m.value for m in at.metric if "/ hr" in m.value)

    dec25_opt = next(opt for opt in date_box.options if "2012-12-25" in opt)
    date_box.set_value(dec25_opt).run()
    assert not at.exception
    cov_dec25 = next(f"{m.value} | {m.delta}" for m in at.metric if "Holdout" in m.value)
    assert cov_dec14 != cov_dec25

    baseline_opt_cov = next(opt for opt in model_box.options if "Baseline" in opt)
    model_box.set_value(baseline_opt_cov).run()
    assert not at.exception
    cov_base_dec25 = next(f"{m.value} | {m.delta}" for m in at.metric if "Holdout" in m.value)
    mae_base_dec25 = next(m.value for m in at.metric if "/ hr" in m.value)
    assert mae_base_dec25 != mae_dec14
    assert cov_base_dec25 != cov_dec25

    # Switch to Future Date (2013-01-01) -> shows Future / Unavailable without fabricated actuals
    future_option = next(opt for opt in date_box.options if "2013-01-01" in opt)
    date_box.set_value(future_option).run()
    assert not at.exception
    assert any(m.value == "Future / Unavailable" for m in at.metric)


def test_operator_planning_model_lab_and_trust_pages_render() -> None:
    for rel_path in (
        "app/pages/01_Operator_Planning.py",
        "app/pages/02_Model_Laboratory.py",
        "app/pages/03_Explanation_and_Trust.py",
    ):
        at = AppTest.from_file(str(PROJECT_ROOT / rel_path), default_timeout=30)
        at.run()
        assert not at.exception, f"Exception on {rel_path}: {at.exception}"
        if rel_path.endswith("02_Model_Laboratory.py") and DATA_AVAILABLE:
            assert any("EXP-33-HISTWX" in m.value for m in at.markdown)

    if DATA_AVAILABLE:
        planning = AppTest.from_file(
            str(PROJECT_ROOT / "app" / "pages" / "01_Operator_Planning.py"),
            default_timeout=30,
        ).run()
        assert len(planning.metric) >= 2
        planning.button[0].click().run()
        assert not planning.exception

        trust = AppTest.from_file(
            str(PROJECT_ROOT / "app" / "pages" / "03_Explanation_and_Trust.py"),
            default_timeout=30,
        ).run()
        baseline_opt = next(opt for opt in trust.sidebar.selectbox[1].options if "Baseline" in opt)
        trust.sidebar.selectbox[1].set_value(baseline_opt).run()
        assert not trust.exception
        assert len(trust.metric) >= 4
        # Select Holiday schedule override on Baseline -> triggers Baseline +0 Bikes Invariance Proof
        sched_sb = next(
            sb for sb in trust.selectbox if any("Public Holiday" in str(o) for o in sb.options)
        )
        hol_opt = next(opt for opt in sched_sb.options if "Public Holiday" in opt)
        sched_sb.set_value(hol_opt).run()
        assert not trust.exception
        assert any("+0 Bikes" in w.value for w in trust.warning)
