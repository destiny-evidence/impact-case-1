"""
GEPA screening metric v03: score the include/exclude decision, with precision weighted above recall.

The score depends on the decision alone, as in v02, but the costs are changed. Most records are
EXCLUDE (about 88 %), so false positives are the common error and the one that matters most.

    correct (TP, TN)       1.0
    false positive         FP_SCORE = 0.0   (cost 1.0, the expensive error)
    false negative         FN_SCORE = 0.3   (cost 0.7, cheaper than a false positive)
    unparseable            0.0

Break-even include-probability: for a record with P(gold INCLUDE) = q, including scores
q * 1 + (1 - q) * FP_SCORE and excluding scores q * FN_SCORE + (1 - q) * 1. Including is better when
q * (1 - FN_SCORE) > (1 - q) * (1 - FP_SCORE), i.e. q > (1 - FP_SCORE) / ((1 - FP_SCORE) + (1 - FN_SCORE)),
which is about 0.59 with the constants above (v02 breaks even at about 0.44).

FN keeps partial credit so that an "exclude everything" prompt scores below any real prompt that
finds some includes, but still below a prompt that includes correctly. The FN penalty is kept lower
than the FP penalty because a missed include is recoverable at the review stage, while an FP is not.

Feedback for the reflection LM is guide-based: it names the rule of the inclusion guidance that the
prompt most likely failed to convey. For false positives the two-key rule (a §2 climate factor AND a
§3 aspect, both present and linked) comes first, and the feedback states that precision matters.
Correct decisions get a one-line feedback so the reflection step focuses on errors.

dspy is imported through ``require_dspy`` inside the functions that build a ``dspy.Prediction``, so
importing this module does not need the dspy extra.
"""

from typing import Any

from deet.optimisers.dspy_setup import require_dspy

from .lexicons import SECTION_NAMES
from .record import RecordSignals, build_record

METRIC_VERSION = '03'
FP_SCORE = 0.0  # false positive: cost 1.0 (the expensive error)
FN_SCORE = 0.3  # false negative: cost 0.7; keeps "exclude everything" below any real prompt
# correct = 1.0, unparseable = 0.0.  Break-even include-probability = (1-FP_SCORE)/((1-FP_SCORE)+(1-FN_SCORE)) ~= 0.59
SCREENING_KEY = 'include'  # field name of deet's screening signature (screening: true)
DEFAULT_ATTRIBUTE_KEY = 'attribute_5'  # fallback for the generic signature
MAX_FEEDBACK_RULES = 4
MAX_FEEDBACK_CHARS = 1800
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


def decision_score(decision: bool, gold: bool) -> float:  # noqa: FBT001
    """1 for a correct decision, FP_SCORE for a false positive, FN_SCORE for a false negative."""
    if decision == gold:
        return 1.0
    return FP_SCORE if decision else FN_SCORE


def _false_negative_rules(rec: RecordSignals) -> list[str]:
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
    cche = tuple(sorted(c for c in rec.present if c.startswith('cche')))
    if cche:
        rules.append(f'§3.1: indirect health outcomes via exposure pathways ({_names(cche)}) count as health even without a clinical outcome.')
    if rec.flags.pub_type_unclear:
        rules.append('Publication type was unclear even to human coders; do not exclude on publication type.')
    if not rules:
        rules.append(
            'The adjudicated label is INCLUDE. Re-check whether a climate/forcing factor and a health, health-system,'
            ' mitigation or adaptation aspect are connected in the abstract.'
            ' Do not over-correct towards excluding: this record qualified.'
        )
    return rules


def _false_positive_rules(rec: RecordSignals) -> list[str]:
    rules: list[str] = []
    if not rec.climate:
        rules.append(
            'Two-key rule: no climate, weather or forcing-agent factor (§2.1–2.8) appears in the abstract.'
            ' Both a §2 factor AND a §3 aspect are required; "if in doubt, include" applies to the strength of a link, never to a missing key.'
        )
    if not rec.health:
        rules.append(
            'Two-key rule: no health, health-system, exposure-pathway, mitigation or adaptation aspect (§3) appears in the abstract.'
            ' Both a §2 factor AND a §3 aspect are required; "if in doubt, include" applies to the strength of a link, never to a missing key.'
        )
    if rec.link_level == 'loose' or rec.background_only:
        suffix = '; climate appears only in the opening/background sentence' if rec.background_only else ''
        rules.append(
            f'Climate and health are only co-mentioned, never linked{suffix}.'
            ' The record must discuss a health impact of the climate factor, or a mitigation/adaptation action.'
        )
    if 'sustainability_only' in rec.traps:
        rules.append("§2 note: 'sustainability' alone is not a climate factor.")
    if 'seasonal_only' in rec.traps:
        rules.append('§2.3 note: normal seasonal variation is not climate variability unless described as changed from normal.')
    if 'subclinical_only' in rec.traps:
        rules.append('§3.1: subclinical outcomes (biomarkers, blood pressure, glucose, cholesterol…) do not count as health outcomes.')
    if 'animal_only' in rec.traps:
        rules.append('§3.1: animal or in-vitro outcomes are not human health; include animal studies only via mitigation, food security or human health.')
    if rec.pubtype_ineligible:
        rules.append(f"§1: the abstract indicates an ineligible publication type ('{rec.pubtype_ineligible}').")
    if not rules:
        rules.append(
            'The adjudicated label is EXCLUDE although both keys appear. Check whether the abstract states a substantive link'
            ' (a health impact of the climate factor, or a mitigation/adaptation action) rather than an incidental, hypothetical or background mention.'
        )
    return rules


def build_feedback(gold_doc: Any, decision: bool, gold: bool, score: float) -> str:  # noqa: ANN401, FBT001
    """Guide-based feedback for the optimiser's reflection step. One line for a correct decision; for an error, the abstract signals and the likely rule missed."""
    header = f'Outcome: {_outcome(decision, gold)} (you said {_label(decision)}; adjudicated label {_label(gold)}). Score {score:.2f}.'
    if decision == gold:
        return header + ' Correct.'

    rec = build_record(getattr(gold_doc, 'context', '') or '', gold_doc.get('document_id'))
    lines = [header, _signals_line(rec)]
    flags_line = _flags_line(rec)
    if flags_line:
        lines.append(flags_line)
    if decision:
        rules = _false_positive_rules(rec)
    else:
        rules = _false_negative_rules(rec)
    lines.append('Likely rule missed: ' + ' '.join(rules[:MAX_FEEDBACK_RULES]))
    if decision:
        lines.append(
            'Precision matters: a false positive costs more than a missed include. Only include when both keys are present in the abstract and linked.'
        )
    else:
        lines.append('Recall still matters: if in doubt about the strength of a link between a present climate factor and a present health aspect, include.')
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
