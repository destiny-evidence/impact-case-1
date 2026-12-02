"""
GEPA screening metric: score a student's include/exclude decision and reasoning.

The adjudicated label decides the outcome. The checks only shape the score within
each outcome and explain errors in the guidance's own words. dspy is imported
inside the functions that build a ``dspy.Prediction``, so importing this module
does not need the dspy extra.
"""

from typing import Any

from deet.optimisers.dspy_setup import require_dspy

from .checks import CheckResult, run_checks
from .lexicons import SECTION_NAMES
from .record import RecordSignals, build_record

METRIC_VERSION = '01'
CORRECT_BASE, CORRECT_SPAN, FP_SPAN, FN_SPAN = 0.80, 0.20, 0.25, 0.10
WEIGHTS = {'grounding_climate': 1.0, 'grounding_health': 1.0, 'connection': 1.5, 'if_in_doubt': 1.0, 'consistency': 1.0, 'no_outside_info': 1.0}
SCREENING_KEY = 'include'  # field name of deet's screening signature (screening: true)
DEFAULT_ATTRIBUTE_KEY = 'attribute_5'  # fallback for the generic signature
MAX_FEEDBACK_RULES = 3
MAX_FEEDBACK_CHARS = 1500
MAX_TERMS_PER_CATEGORY = 2

_TRUE_VALUES = {'true', 'include', 'yes', '1'}
_FALSE_VALUES = {'false', 'exclude', 'no', '0'}


def parse_decision(value: object) -> bool | None:
    """Read a decision. Bools are used as they are; the ints 0 and 1 map to False and True; strings are matched case-insensitively. Anything else is None."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalised = value.strip().lower()
        if normalised in _TRUE_VALUES:
            return True
        if normalised in _FALSE_VALUES:
            return False
    return None


def _label(decision: bool) -> str:
    return 'INCLUDE' if decision else 'EXCLUDE'


def _attribute_key(gold: Any) -> str:  # noqa: ANN401
    labels = gold.labels().keys()
    if SCREENING_KEY in labels:
        return SCREENING_KEY
    keys = [key for key in labels if key.startswith('attribute_')]
    return keys[0] if len(keys) == 1 else DEFAULT_ATTRIBUTE_KEY


def _reasoning_text(pred: Any) -> str:  # noqa: ANN401
    reasoning = getattr(pred, 'reasoning', '') or ''
    if hasattr(reasoning, 'content'):
        reasoning = reasoning.content
    return str(reasoning)


def _process(checks: list[CheckResult]) -> float:
    """Weighted mean of the scored checks. 1.0 when every check is neutral."""
    scored = [(check.score, WEIGHTS[check.name]) for check in checks if check.score is not None]
    total_weight = sum(weight for _, weight in scored)
    if not total_weight:
        return 1.0
    return sum(score * weight for score, weight in scored) / total_weight


def _score(decision: bool, gold: bool, process: float) -> float:
    """Gate on the decision first. The process score only moves the score within an outcome."""
    if decision == gold:
        return CORRECT_BASE + CORRECT_SPAN * process
    if decision:
        return FP_SPAN * process
    return FN_SPAN * process


def _outcome(decision: bool, gold: bool) -> str:
    if decision and gold:
        return 'TRUE POSITIVE'
    if not decision and not gold:
        return 'TRUE NEGATIVE'
    return 'FALSE POSITIVE' if decision else 'FALSE NEGATIVE'


def _dimension_terms(rec: RecordSignals, dimension: set[str]) -> str:
    parts: list[str] = []
    for category in sorted(dimension):
        terms: list[str] = []
        for _, _, matched in rec.hits[category]:
            term = matched.lower()
            if term not in terms:
                terms.append(term)
        suffix = f' ({", ".join(terms[:MAX_TERMS_PER_CATEGORY])})' if terms else ''
        parts.append(f'{SECTION_NAMES[category]}{suffix}')
    return '; '.join(parts) if parts else 'none'


def _signals_line(rec: RecordSignals) -> str:
    if rec.neutral:
        return 'Abstract signals: not assessed (non-English, empty or flagged language).'
    climate = _dimension_terms(rec, rec.climate)
    health = _dimension_terms(rec, rec.health)
    tail = ', climate only in opening sentence' if rec.background_only else ''
    return f'Abstract signals: climate: {climate}; health: {health}; link: {rec.link_level}{tail}.'


def _flags_line(rec: RecordSignals) -> str | None:
    names = rec.flags.names()
    if names:
        return f'Human flags: {", ".join(names)}.'
    if rec.thin:
        return 'Human flags: none.'
    return None


def _names(categories: tuple[str, ...]) -> str:
    return ', '.join(SECTION_NAMES.get(c, c) for c in sorted(categories))


def _false_negative_rules(rec: RecordSignals, checks: dict[str, CheckResult]) -> list[str]:
    rules: list[str] = []
    if rec.thin:
        extra = ' (human coders flagged it as incomplete too)' if rec.flags.abstract_incomplete else ''
        rules.append(f'The abstract is short or incomplete{extra}. Guidance: decide from what is available and, if in doubt, INCLUDE.')
    if rec.link_level == 'mitigation':
        rules.append('§3.2a: any mitigation action (reducing fossil-fuel use or climate-forcing emissions) counts as health-relevant on its own.')
    if rec.link_level == 'tight' and rec.link_sentence:
        rules.append(
            f'§3.1: the abstract directly links a climate factor to a health aspect: "{rec.link_sentence}".'
            ' A stated health impact of a climate/forcing factor qualifies.'
        )
    if 'm32b_adaptation' in rec.present and rec.climate:
        rules.append('§3.2b: an adaptation action against a climate hazard qualifies; it need not be implemented already.')
    if 'c24_extremes' in rec.present and 'c21_climate_change' not in rec.present:
        rules.append('§2.4: extreme events count without any stated link to climate change.')
    if checks['if_in_doubt'].score == 0:
        rules.append('Your reasoning expressed doubt but excluded; the guidance says: if in doubt, INCLUDE.')
    cche = tuple(sorted(c for c in rec.present if c.startswith('cche')))
    if cche:
        rules.append(f'§3.1: indirect health outcomes via exposure pathways ({_names(cche)}) count as health even without a clinical outcome.')
    if rec.flags.pub_type_unclear:
        rules.append('Publication type was unclear even to human coders; do not exclude on publication type.')
    if not rules:
        rules.append(
            'The adjudicated label is INCLUDE. Re-check whether a climate/forcing factor and a health, health-system,'
            ' mitigation or adaptation aspect are connected in the abstract.'
        )
    return rules


def _false_positive_rules(rec: RecordSignals, checks: dict[str, CheckResult]) -> list[str]:
    rules: list[str] = []
    if 'sustainability_only' in rec.traps:
        rules.append("§2 note: 'sustainability' alone is not a climate factor.")
    if 'seasonal_only' in rec.traps:
        rules.append('§2.3 note: normal seasonal variation is not climate variability unless described as changed from normal.')
    if 'subclinical_only' in rec.traps:
        rules.append('§3.1: subclinical outcomes (biomarkers, blood pressure, glucose, cholesterol…) do not count as health outcomes.')
    if 'animal_only' in rec.traps:
        rules.append('§3.1: animal or in-vitro outcomes are not human health; include animal studies only via mitigation, food security or human health.')
    if rec.link_level == 'loose' or rec.background_only:
        suffix = '; climate appears only in the opening/background sentence' if rec.background_only else ''
        rules.append(
            f'Climate and health are only co-mentioned, never linked{suffix}.'
            ' The record must discuss a health impact of the climate factor, or a mitigation/adaptation action.'
        )
    if not rec.climate:
        rules.append('No climate, weather or forcing-agent factor (§2.1–2.8) appears in the abstract.')
    if not rec.health:
        rules.append('No health, health-system, exposure-pathway, mitigation or adaptation aspect (§3) appears in the abstract.')
    if rec.pubtype_ineligible:
        rules.append(f"§1: the abstract indicates an ineligible publication type ('{rec.pubtype_ineligible}').")
    outside = checks['no_outside_info']
    if outside.score is not None and outside.score < 1:
        rules.append(f'Your reasoning relied on content not in the abstract ({_names(outside.items)}); decide only from the abstract.')
    if not rules:
        rules.append('The adjudicated label is EXCLUDE. Re-check whether the climate–health connection is substantive rather than incidental or hypothetical.')
    return rules


def build_feedback(rec: RecordSignals, decision: bool, gold: bool, score: float, checks: list[CheckResult]) -> str:
    """Feedback for the optimiser's reflection step, in the fixed line order of the spec."""
    correct = decision == gold
    lines = [
        f'Outcome: {_outcome(decision, gold)} (you said {_label(decision)}; adjudicated label {_label(gold)}). Score {score:.2f}.',
        _signals_line(rec),
    ]
    flags_line = _flags_line(rec)
    if flags_line:
        lines.append(flags_line)
    by_name = {check.name: check for check in checks}
    for check in checks:
        if correct and (check.score is None or check.score >= 1):
            continue
        score_text = 'n/a' if check.score is None else f'{check.score:.2f}'
        lines.append(f'Checks: {check.name} {score_text}' + (f' – {check.feedback}' if check.feedback else ''))
    if not correct:
        rules = _false_negative_rules(rec, by_name) if not decision else _false_positive_rules(rec, by_name)
        lines.append('Likely rule missed: ' + ' '.join(rules[:MAX_FEEDBACK_RULES]))
    return '\n'.join(lines)[:MAX_FEEDBACK_CHARS]


def _invalid(message: str, value: object) -> Any:  # noqa: ANN401
    dspy = require_dspy()
    return dspy.Prediction(
        score=0.0,
        feedback=f'Outcome: INVALID (score 0.00). {message}: {value!r}.',
    )


def screening_metric(
    gold: Any,  # noqa: ANN401
    pred: Any,  # noqa: ANN401
    trace: Any = None,  # noqa: ANN401, ARG001
    pred_name: str | None = None,  # noqa: ARG001
    pred_trace: Any = None,  # noqa: ANN401, ARG001
) -> Any:  # noqa: ANN401
    """
    Score one prediction for GEPA. Returns a ``dspy.Prediction`` with ``score`` and ``feedback``.

    The score is gated by the decision: 0 if the output does not parse, 0.70 to 1.00
    for a correct decision, 0.25 max for a false positive and 0.10 max for a false negative.
    Within a gate, the weighted checks decide how high it goes.
    """
    dspy = require_dspy()
    key = _attribute_key(gold)
    decision = parse_decision(getattr(pred, key, None))
    if decision is None:
        return _invalid('Output could not be parsed as true (INCLUDE) / false (EXCLUDE)', getattr(pred, key, None))
    gold_label = parse_decision(gold.get(key))
    if gold_label is None:
        return _invalid('Adjudicated label could not be parsed as true (INCLUDE) / false (EXCLUDE)', gold.get(key))

    rec = build_record(getattr(gold, 'context', '') or '', gold.get('document_id'))
    checks = run_checks(rec, decision, _reasoning_text(pred))
    score = _score(decision, gold_label, _process(checks))
    return dspy.Prediction(
        score=round(score, 4),
        feedback=build_feedback(rec, decision, gold_label, score, checks),
    )
