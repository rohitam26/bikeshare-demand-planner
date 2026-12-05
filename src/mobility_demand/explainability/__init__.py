"""Model-faithful explainability and perturbation validation."""

from mobility_demand.explainability.baseline_explanation import (
    explain_baseline_forecast,
    explain_classical_forecast,
)
from mobility_demand.explainability.feature_attribution import (
    FACTOR_GROUP_MAP,
    compute_comparable_day_reference,
    explain_histgbr_forecast,
)
from mobility_demand.explainability.natural_language import (
    FORBIDDEN_OPERATOR_JARGON,
    assert_no_technical_jargon,
    generate_model_explanation,
    render_plain_language_explanation,
)
from mobility_demand.explainability.schema import (
    DailyForecastExplanation,
    ExplanationEvidence,
    PeakHourExplanation,
)
from mobility_demand.explainability.validation import (
    ExplanationValidationReport,
    PerturbationCheckResult,
    validate_histgbr_perturbations,
)

__all__ = [
    "DailyForecastExplanation",
    "ExplanationEvidence",
    "ExplanationValidationReport",
    "FACTOR_GROUP_MAP",
    "FORBIDDEN_OPERATOR_JARGON",
    "PeakHourExplanation",
    "PerturbationCheckResult",
    "assert_no_technical_jargon",
    "compute_comparable_day_reference",
    "explain_baseline_forecast",
    "explain_classical_forecast",
    "explain_histgbr_forecast",
    "generate_model_explanation",
    "render_plain_language_explanation",
    "validate_histgbr_perturbations",
]
