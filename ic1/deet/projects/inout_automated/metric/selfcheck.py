"""
Synthetic checks for the screening metric. Run with:

    uv run --all-extras python -m ic1.deet.projects.inout_automated.metric.selfcheck

Needs dspy (the metric builds dspy.Prediction objects). Prints OK when every check passes.
"""

from deet.optimisers.dspy_setup import require_dspy

from .checks import analyse_reasoning, run_checks
from .record import build_record
from .metric_best_balance import MAX_FEEDBACK_CHARS, _score, parse_decision, screening_metric

INCLUDE_TIGHT = 'Heatwaves were associated with increased hospital admissions for respiratory disease. We analysed 40 cities over 10 years.'
REASON_TIGHT = 'The abstract reports that heatwaves were associated with hospital admissions for respiratory disease. Include.'
EXCLUDE_SOIL = 'We measured soil carbon in 40 plots of managed grassland in Scotland. Results inform farm management practices.'
REASON_SOIL = 'The abstract is about soil carbon and farm management. No climate or health factor is studied. Exclude.'
INCLUDE_MITIGATION = 'Dietary sulphur reduced methane emissions from dairy cattle, and the study also measured milk yield in the herd.'
REASON_MITIGATION = 'The abstract reports a mitigation action: dietary sulphur reduced methane emissions, which is health-relevant under section 3.2a.'


def _example(abstract: str, label: bool, document_id: int | None = None):  # noqa: ANN202, FBT001
    dspy = require_dspy()
    return dspy.Example(context=abstract, document_id=document_id, include=int(label)).with_inputs('context')


def _pred(decision: object, reasoning: str = ''):  # noqa: ANN202
    dspy = require_dspy()
    return dspy.Prediction(include=decision, reasoning=reasoning)


def _score_of(abstract: str, label: bool, decision: object, reasoning: str) -> float:
    return screening_metric(_example(abstract, label), _pred(decision, reasoning)).score


def check_correct_beats_wrong() -> None:
    """1. Correct decisions score at least 0.70; wrong ones at most 0.25."""
    cases = [
        (INCLUDE_TIGHT, True, REASON_TIGHT),
        (EXCLUDE_SOIL, False, REASON_SOIL),
        (INCLUDE_MITIGATION, True, REASON_MITIGATION),
    ]
    for abstract, label, reasoning in cases:
        correct = _score_of(abstract, label, label, reasoning)
        wrong = _score_of(abstract, label, not label, reasoning)
        assert correct >= 0.70, (correct, abstract)
        assert wrong <= 0.25, (wrong, abstract)
        if label:
            assert wrong <= 0.10, ('false negative above FN ceiling', wrong, abstract)
    print('1. correct beats wrong: ok')


def check_false_negative_below_false_positive() -> None:
    """2. For the same process quality, a false negative scores below a false positive."""
    for process in (0.5, 1.0):
        assert _score(False, True, process) < _score(True, False, process), process
    assert _score(False, True, 0.0) == _score(True, False, 0.0) == 0.0
    print('2. FN < FP at equal process quality: ok')


def check_invalid_output() -> None:
    """3. A decision that does not parse scores 0."""
    result = screening_metric(_example(INCLUDE_TIGHT, True), _pred('maybe', REASON_TIGHT))
    assert result.score == 0.0, result.score
    assert 'could not be parsed' in result.feedback
    print('3. invalid output scores 0: ok')


def check_tight_link() -> None:
    """4. A sentence that links a climate factor to a health outcome gives a tight link."""
    rec = build_record('Heatwaves were associated with increased hospital admissions for respiratory disease.', None)
    assert rec.link_level == 'tight', rec.link_level
    print('4. tight link: ok')


def check_loose_link_background() -> None:
    """5. Co-mention without a link gives a loose link, and the climate mention is background."""
    abstract = 'Climate change is a global challenge. We measured soil carbon in 40 plots. Results inform farm management. Human health was not assessed.'
    rec = build_record(abstract, None)
    assert rec.link_level == 'loose', rec.link_level
    assert rec.background_only
    print('5. loose link, background only: ok')


def check_mitigation_link() -> None:
    """6. A mitigation action gives a mitigation link."""
    rec = build_record('Dietary sulphur reduced methane emissions in dairy cattle.', None)
    assert rec.link_level == 'mitigation', rec.link_level
    print('6. mitigation link: ok')


def check_negative_contexts() -> None:
    """7. Negative contexts mask the lexicon matches they belong to."""
    assert 'c24_extremes' not in build_record('Cytokine storm was observed in patients treated with the drug.', None).present
    assert 'c25_fossil' not in build_record('Essential oil extracts were tested for antibacterial activity in the lab.', None).present
    assert 'cche6_vector' not in build_record('A support vector machine predicted outcomes in the cohort.', None).present
    assert 'c22_weather' not in build_record('Samples were stored at room temperature for the study period.', None).present
    print('7. negative contexts: ok')


def check_traps() -> None:
    """8. Sustainability-only, seasonal-only and subclinical-only abstracts fire their traps."""
    sustainability = build_record('Sustainability of farm practices was reviewed across the region in 2019.', None)
    seasonal = build_record('Seasonal patterns of visits were recorded at the clinic across the study period.', None)
    subclinical = build_record('Blood pressure and cholesterol were measured in the cohort participants.', None)
    assert 'sustainability_only' in sustainability.traps, sustainability.traps
    assert 'seasonal_only' in seasonal.traps, seasonal.traps
    assert 'subclinical_only' in subclinical.traps, subclinical.traps
    print('8. traps fire: ok')


def check_negation() -> None:
    """9. A negated reasoning clause asserts no categories."""
    reasoning = analyse_reasoning('It does not mention climate change, heat, or health.')
    assert reasoning.asserted == frozenset(), reasoning.asserted
    print('9. negation: ok')


def check_invented_content() -> None:
    """10. Reasoning that brings in content not in the abstract is penalised (R4)."""
    rec = build_record('Flooding damaged roads and farmland in the district during the spring of 2020.', None)
    by_name = {c.name: c for c in run_checks(rec, False, 'Malaria risk rises with flooding.')}
    outside = by_name['no_outside_info']
    assert outside.score is not None and outside.score < 1, outside
    assert 'cche6_vector' in outside.items, outside.items
    print('10. R4 invented content: ok')


def check_if_in_doubt() -> None:
    """11. Hedged reasoning with an EXCLUDE decision scores 0 (R1)."""
    rec = build_record(EXCLUDE_SOIL, None)
    by_name = {c.name: c for c in run_checks(rec, False, 'It is unclear whether health is addressed. Exclude.')}
    assert by_name['if_in_doubt'].score == 0.0, by_name['if_in_doubt']
    print('11. R1 if in doubt: ok')


def check_consistency() -> None:
    """12. A reasoning that ends with EXCLUDE and a decision of True scores 0 (R3)."""
    rec = build_record(INCLUDE_TIGHT, None)
    by_name = {c.name: c for c in run_checks(rec, True, 'The abstract is about heatwaves and hospital admissions. EXCLUDE')}
    assert by_name['consistency'].score == 0.0, by_name['consistency']
    print('12. R3 consistency: ok')


def check_neutral_mode() -> None:
    """13. A non-English abstract switches the lexicon checks off, but the decision still gates the score."""
    german = 'Die Studie untersucht die Auswirkungen von Hitzewellen auf die Gesundheit der Bevölkerung in Berlin während des Sommers.'
    rec = build_record(german, None)
    assert rec.neutral
    by_name = {c.name: c for c in run_checks(rec, True, 'Include.')}
    for name in ('grounding_climate', 'grounding_health', 'connection', 'no_outside_info'):
        assert by_name[name].score is None, (name, by_name[name].score)
    assert _score_of(german, True, True, 'Include.') >= 0.70
    assert _score_of(german, True, False, 'Exclude.') <= 0.10
    print('13. neutral mode: ok')


def check_feedback_format() -> None:
    """14. Every feedback string is within the length limit and starts with an Outcome line."""
    cases = [
        (INCLUDE_TIGHT, True, True, REASON_TIGHT),
        (INCLUDE_TIGHT, True, False, 'Exclude.'),
        (EXCLUDE_SOIL, False, True, REASON_SOIL),
        (EXCLUDE_SOIL, False, False, REASON_SOIL),
        (INCLUDE_MITIGATION, True, False, 'Exclude, the study is about cattle.'),
        ('Die Studie untersucht Hitzewellen.', True, False, 'Exclude.'),
        (INCLUDE_TIGHT, True, 'maybe', 'Hmm'),
    ]
    for abstract, label, decision, reasoning in cases:
        result = screening_metric(_example(abstract, label), _pred(decision, reasoning))
        assert 'Outcome:' in result.feedback, result.feedback
        assert len(result.feedback) <= MAX_FEEDBACK_CHARS, len(result.feedback)
    print('14. feedback format: ok')


def check_parse_decision() -> None:
    """Decisions parse from bools and from the accepted strings only."""
    assert parse_decision(True) is True
    assert parse_decision(1) is True
    assert parse_decision(0) is False
    assert parse_decision(2) is None
    assert parse_decision(' INCLUDE ') is True
    assert parse_decision('exclude') is False
    assert parse_decision('maybe') is None
    assert parse_decision(None) is None
    print('parse_decision: ok')


def main() -> None:
    """Run every synthetic check."""
    check_parse_decision()
    check_correct_beats_wrong()
    check_false_negative_below_false_positive()
    check_invalid_output()
    check_tight_link()
    check_loose_link_background()
    check_mitigation_link()
    check_negative_contexts()
    check_traps()
    check_negation()
    check_invented_content()
    check_if_in_doubt()
    check_consistency()
    check_neutral_mode()
    check_feedback_format()
    print('OK')


if __name__ == '__main__':
    main()
