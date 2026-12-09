"""
GEPA screening metric v03, variant B: FP_SCORE = 0.1, FN_SCORE = 0.2.

Same feedback as ``metric.py``; only the decision scores differ (FP cost 0.9, FN cost 0.8, break-even
include-probability about 0.53, so closer to v02's recall preference than the default v03 at 0.59).
Kept as its own module so the metric path in a run's config snapshot identifies the constants.
"""

from typing import Any

from deet.optimisers.dspy_setup import require_dspy

from .metric import METRIC_VERSION, _attribute_key, _invalid, build_feedback, parse_decision

FP_SCORE = 0.1
FN_SCORE = 0.2

__all__ = ['FN_SCORE', 'FP_SCORE', 'METRIC_VERSION', 'screening_metric']


def decision_score(decision: bool, gold: bool) -> float:  # noqa: FBT001
    """1 for a correct decision, FP_SCORE for a false positive, FN_SCORE for a false negative."""
    if decision == gold:
        return 1.0
    return FP_SCORE if decision else FN_SCORE


def screening_metric(
    gold: Any,  # noqa: ANN401
    pred: Any,  # noqa: ANN401
    trace: Any = None,  # noqa: ANN401, ARG001
    pred_name: str | None = None,  # noqa: ARG001
    pred_trace: Any = None,  # noqa: ANN401, ARG001
) -> Any:  # noqa: ANN401
    """Score one prediction for GEPA. Returns a ``dspy.Prediction`` with ``score`` and ``feedback``."""
    dspy = require_dspy()
    key = _attribute_key(gold)
    decision = parse_decision(getattr(pred, key, None))
    if decision is None:
        return _invalid('Output could not be parsed as true (INCLUDE) / false (EXCLUDE)', getattr(pred, key, None))
    gold_label = parse_decision(gold.get(key))
    if gold_label is None:
        return _invalid('Adjudicated label could not be parsed as true (INCLUDE) / false (EXCLUDE)', gold.get(key))

    score = decision_score(decision, gold_label)
    return dspy.Prediction(score=score, feedback=build_feedback(gold, decision, gold_label, score))
