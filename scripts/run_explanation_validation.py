"""Generate perturbation-based explanation validation report across representative test days."""

from __future__ import annotations

import json
from typing import Any

from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.data.loader import load_hourly_data
from mobility_demand.explainability import validate_histgbr_perturbations
from mobility_demand.explainability.validation import evaluate_28d_concept_group_trust
from mobility_demand.forecasting.prediction_service import build_tuned_histgbr_from_summary
from mobility_demand.forecasting.splits import get_forecast_origin, split_final_test_days


def main() -> None:
    df = load_hourly_data()
    split = split_final_test_days(df, test_days=DEFAULT_CONFIG.test_days)
    test_dates = split.test_dates
    sample_dates = list(
        dict.fromkeys([test_dates[0], test_dates[10], "2012-12-25", test_dates[-1]])
    )

    reports: list[dict[str, Any]] = []
    for d in sample_dates:
        origin = get_forecast_origin(d)
        hist = df[df["timestamp"] <= origin].copy()
        model = build_tuned_histgbr_from_summary(random_seed=DEFAULT_CONFIG.random_seed).fit(
            hist, origin
        )
        fc = model.predict_day(hist, d, origin)
        rep = validate_histgbr_perturbations(
            model, fc.metadata["features"], fc.timestamps, history=hist
        )
        reports.append(rep.model_dump())

    trust_metrics_28d = evaluate_28d_concept_group_trust(
        df,
        test_dates,
        lambda: build_tuned_histgbr_from_summary(random_seed=DEFAULT_CONFIG.random_seed),
    )

    DEFAULT_CONFIG.reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = DEFAULT_CONFIG.reports_dir / "explanation_validation.json"
    out_path.write_text(
        json.dumps(
            {
                "evaluated_dates": sample_dates,
                "reports": reports,
                "trust_metrics_28d": {
                    k: v for k, v in trust_metrics_28d.items() if k != "probe_records"
                },
                "concept_group_probes_28d": trust_metrics_28d["probe_records"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    total = sum(r["total_checks"] for r in reports)
    passed = sum(r["passed_checks"] for r in reports)
    failed = sum(r["failed_checks"] for r in reports)
    inconclusive = sum(r["inconclusive_checks"] for r in reports)
    invalid = sum(r["invalid_test_checks"] for r in reports)
    print(
        f"Explanation validation across {sample_dates}: "
        f"PASS={passed}, FAIL={failed}, INCONCLUSIVE={inconclusive}, INVALID_TEST={invalid} (total={total})"
    )


if __name__ == "__main__":
    main()
