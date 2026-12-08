"""
GEPA screening metric v02: score the include/exclude decision only.

Why not metric_best_balance (v01): its process checks score the student's reasoning text, which
for reasoning models is a model-written summary the prompt barely controls. On correct decisions
that adds 0.70-1.00 of noise per record, which on small valsets decided the ranking alone (every
candidate 100 % accurate, the seed winning on reasoning wording) and on minibatches was as large
as one decision flip. It also penalised prompts that drop reasoning instructions.

Here the score depends on the decision alone:

    correct            1.0
    false positive     FP_CREDIT  (mild recall preference)
    false negative     0.0
    unparseable        0.0

On a balanced set the mean is 0.5 * recall + 0.5 * specificity + 0.5 * FP_CREDIT * FPR, i.e.
balanced accuracy with a small bonus for erring towards INCLUDE. Set FP_CREDIT = 0 for plain
balanced accuracy.

The guidance-based analysis (record signals, likely rule missed) is kept, but only as feedback
for wrong decisions, where it tells the reflection LM which rule the prompt failed to convey. Correct decisions get a one-line feedback so the reflection step focuses on errors.
"""

from typing import Any

from deet.optimisers.dspy_setup import require_dspy

from .checks import run_checks
from .metric_best_balance import (
    MAX_FEEDBACK_CHARS,
    MAX_FEEDBACK_RULES,
    _attribute_key,
    _false_negative_rules,
    _false_positive_rules,
    _flags_line,
    _invalid,
    _label,
    _outcome,
    _reasoning_text,
    _signals_line,
    parse_decision,
)
from .record import build_record

METRIC_VERSION = '02'
FP_CREDIT = 0.2


def decision_score(decision: bool, gold: bool) -> float:
    """1 for a correct decision, FP_CREDIT for a false positive, 0 for a false negative."""
    if decision == gold:
        return 1.0
    return FP_CREDIT if decision else 0.0


def build_feedback(gold_doc: Any, pred: Any, decision: bool, gold: bool, score: float) -> str:  # noqa: ANN401
    """One line for a correct decision; for an error, the abstract signals, fired checks and likely rule missed."""
    header = f'Outcome: {_outcome(decision, gold)} (you said {_label(decision)}; adjudicated label {_label(gold)}). Score {score:.2f}.'
    if decision == gold:
        return header + ' Correct.'

    rec = build_record(getattr(gold_doc, 'context', '') or '', gold_doc.get('document_id'))
    checks = run_checks(rec, decision, _reasoning_text(pred))
    lines = [header, _signals_line(rec)]
    flags_line = _flags_line(rec)
    if flags_line:
        lines.append(flags_line)
    # Check lines are left out: they grade the reasoning summary, which the prompt barely controls.
    # The two that matter for errors (if_in_doubt, no_outside_info) still feed the rules below.
    by_name = {check.name: check for check in checks}
    rules = _false_positive_rules(rec, by_name) if decision else _false_negative_rules(rec, by_name)
    lines.append('Likely rule missed: ' + ' '.join(rules[:MAX_FEEDBACK_RULES]))
    return '\n'.join(lines)[:MAX_FEEDBACK_CHARS]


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
    return dspy.Prediction(score=score, feedback=build_feedback(gold, pred, decision, gold_label, score))
