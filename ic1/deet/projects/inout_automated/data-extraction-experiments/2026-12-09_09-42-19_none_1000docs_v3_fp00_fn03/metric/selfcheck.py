"""
Synthetic checks for the v03 screening metric. Run with:

    uv run --all-extras python -m ic1.deet.projects.inout_automated.metric_v3.selfcheck

Needs dspy (the metric builds dspy.Prediction objects). Prints OK when every check passes.
"""

from pathlib import Path

from deet.optimisers.dspy_setup import require_dspy

from .metric import FN_SCORE, FP_SCORE, MAX_FEEDBACK_CHARS, decision_score, parse_decision, screening_metric
from .record import build_record

INCLUDE_TIGHT = 'Heatwaves were associated with increased hospital admissions for respiratory disease. We analysed 40 cities over 10 years.'
EXCLUDE_SOIL = 'We measured soil carbon in 40 plots of managed grassland in Scotland. Results inform farm management practices.'
INCLUDE_MITIGATION = 'Dietary sulphur reduced methane emissions from dairy cattle, and the study also measured milk yield in the herd.'
CLIMATE_NO_HEALTH = 'Mean annual temperature at 12 sites was recorded between 1990 and 2020 and compared across elevation.'


def _example(abstract: str, label: bool, document_id: int | None = None):  # noqa: ANN202, FBT001
    dspy = require_dspy()
    return dspy.Example(context=abstract, document_id=document_id, include=int(label)).with_inputs('context')


def _pred(decision: object):  # noqa: ANN202
    dspy = require_dspy()
    return dspy.Prediction(include=decision)


def _run(abstract: str, label: bool, decision: object):  # noqa: ANN202, FBT001
    return screening_metric(_example(abstract, label), _pred(decision))


def check_decision_score() -> None:
    """1. Cost table: correct = 1.0, FP = FP_SCORE, FN = FN_SCORE, and FP_SCORE < FN_SCORE < 1.0."""
    assert decision_score(True, True) == 1.0
    assert decision_score(False, False) == 1.0
    assert decision_score(True, False) == FP_SCORE, decision_score(True, False)
    assert decision_score(False, True) == FN_SCORE, decision_score(False, True)
    assert FP_SCORE < FN_SCORE < 1.0, (FP_SCORE, FN_SCORE)
    print('1. decision_score: ok')


def check_parse_decision() -> None:
    """2. Accepted decision values parse; anything else is None."""
    for value in (True, 1, 'include', 'EXCLUDE', 'true', 'no'):
        assert parse_decision(value) is not None, value
    assert parse_decision(True) is True
    assert parse_decision('EXCLUDE') is False
    assert parse_decision('true') is True
    assert parse_decision('no') is False
    for value in ('maybe', None, 2):
        assert parse_decision(value) is None, value
    print('2. parse_decision: ok')


def check_metric_outcomes() -> None:
    """3. TP, TN, FP and FN: score equals decision_score; feedback carries the expected text."""
    tp = _run(INCLUDE_TIGHT, True, True)
    assert tp.score == decision_score(True, True) == 1.0, tp.score
    assert tp.feedback.endswith('Correct.'), tp.feedback

    tn = _run(EXCLUDE_SOIL, False, False)
    assert tn.score == decision_score(False, False) == 1.0, tn.score
    assert tn.feedback.endswith('Correct.'), tn.feedback

    fp = _run(EXCLUDE_SOIL, False, True)
    assert fp.score == decision_score(True, False) == FP_SCORE, fp.score
    assert 'Precision matters' in fp.feedback, fp.feedback

    fn = _run(INCLUDE_TIGHT, True, False)
    assert fn.score == decision_score(False, True) == FN_SCORE, fn.score
    assert 'Recall still matters' in fn.feedback, fn.feedback
    print('3. TP / TN / FP / FN outcomes: ok')


def check_two_key_rule() -> None:
    """4. A false positive with climate but no health names the two-key rule."""
    result = _run(CLIMATE_NO_HEALTH, False, True)
    assert 'Two-key rule' in result.feedback, result.feedback
    print('4. two-key rule on climate-only FP: ok')


def check_invalid_output() -> None:
    """5. An unparseable prediction scores 0.0 and says INVALID."""
    result = _run(INCLUDE_TIGHT, True, 'maybe')
    assert result.score == 0.0, result.score
    assert 'INVALID' in result.feedback, result.feedback
    print('5. invalid output scores 0: ok')


def check_feedback_length() -> None:
    """6. Feedback never exceeds MAX_FEEDBACK_CHARS, including for a long abstract with many terms."""
    long_abstract = ' '.join(
        [
            'Heatwaves, flooding, drought, wildfire smoke, extreme precipitation, air pollution, ozone and rising sea levels were studied.',
            'Outcomes included hospital admissions, mortality, asthma, cardiovascular disease, dengue, malaria, heat stress, anxiety and depression.',
            'Adaptation measures and mitigation via fossil fuel reduction were also reviewed across many countries and years.',
        ]
        * 4
    )
    cases = [
        (long_abstract, True, True),
        (long_abstract, True, False),
        (long_abstract, False, True),
        (INCLUDE_TIGHT, True, 'maybe'),
        (EXCLUDE_SOIL, False, True),
    ]
    for abstract, label, decision in cases:
        result = _run(abstract, label, decision)
        assert len(result.feedback) <= MAX_FEEDBACK_CHARS, len(result.feedback)
    print('6. feedback length cap: ok')


def check_import_isolation() -> None:
    """7. No file in metric_v3 imports from the v01/v02 metric package."""
    folder = Path(__file__).resolve().parent
    # Built by concatenation so this file does not match its own search.
    needles = ('from ' + '..metric', 'inout_automated.metric' + '.', 'inout_automated.metric' + ' ')
    for path in sorted(folder.glob('*.py')):
        text = path.read_text(encoding='utf-8')
        for needle in needles:
            assert needle not in text, (path.name, needle)
    print('7. import isolation: ok')


def check_build_record_smoke() -> None:
    """Smoke: the record builder finds a climate factor and a health aspect in a tight-link sentence."""
    rec = build_record('Heatwaves increased hospital admissions for respiratory disease.', None)
    assert rec.climate and rec.health, (rec.climate, rec.health)
    print('smoke record builder: ok')


def main() -> None:
    """Run every synthetic check."""
    check_decision_score()
    check_parse_decision()
    check_metric_outcomes()
    check_two_key_rule()
    check_invalid_output()
    check_feedback_length()
    check_import_isolation()
    check_build_record_smoke()
    print('OK')


if __name__ == '__main__':
    main()
