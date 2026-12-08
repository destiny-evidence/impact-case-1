"""One function per check. Each returns a CheckResult; a score of None means neutral (not scored)."""

import re
from dataclasses import dataclass, field

from .lexicons import (
    DIMENSIONS,
    HEDGES,
    INCIDENTAL_CUES,
    RELATED,
    RELATIONAL_CUES,
    SECTION_NAMES,
    VERDICT,
)
from .record import RecordSignals
from .text import category_hits, clauses, has_any, is_negated, normalise

CLIMATE = frozenset(DIMENSIONS['climate'])
HEALTH = frozenset(DIMENSIONS['health'])


@dataclass
class CheckResult:
    """The outcome of one check. ``items`` names the categories behind the feedback."""

    name: str
    score: float | None  # None = neutral, excluded from the process mean
    feedback: str  # one line, '' if nothing to say
    items: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Reasoning:
    """The student's reasoning, analysed once."""

    text: str
    clauses: tuple[tuple[str, frozenset[str]], ...]  # non-negated clauses, with the categories each asserts
    asserted: frozenset[str]  # categories asserted anywhere in the reasoning


def analyse_reasoning(reasoning: str) -> Reasoning:
    """Split the reasoning into clauses and keep the categories that non-negated clauses assert."""
    text = normalise(reasoning)
    kept: list[tuple[str, frozenset[str]]] = []
    for clause in clauses(text):
        if is_negated(clause):
            continue
        kept.append((clause, frozenset(name for name, spans in category_hits(clause).items() if spans)))
    asserted = frozenset().union(*(cats for _, cats in kept))
    return Reasoning(text=text, clauses=tuple(kept), asserted=asserted)


def grounded(category: str, rec: RecordSignals) -> bool:
    """A category is grounded if the abstract has it, or a category it is related to."""
    return category in rec.present or any(related in rec.present for related in RELATED.get(category, []))


def _reached(category: str, asserted: frozenset[str]) -> bool:
    """A record category is reached directly, or through a RELATED key that the reasoning asserts."""
    return category in asserted or any(category in RELATED.get(key, []) for key in asserted)


def _names(categories: list[str] | set[str] | frozenset[str]) -> str:
    return '; '.join(SECTION_NAMES.get(c, c) for c in sorted(categories))


def grounding(dim: str, rec: RecordSignals, reasoning: Reasoning) -> CheckResult:
    """Does the reasoning engage with the climate (or health) factors the abstract contains?"""
    name = f'grounding_{dim}'
    record_dim: set[str] = getattr(rec, dim)
    if rec.neutral or not record_dim:
        return CheckResult(name, None, '')
    reached = {c for c in record_dim if _reached(c, reasoning.asserted)}
    score = min(1.0, len(reached) / min(2, len(record_dim)))
    missed = record_dim - reached
    if score >= 1:
        return CheckResult(name, score, '')
    feedback = f'The reasoning does not engage with {_names(missed)}, which the abstract contains.'
    return CheckResult(name, score, feedback, tuple(sorted(missed)))


def _link_stated(rec: RecordSignals, reasoning: Reasoning) -> bool:
    """Does one non-negated clause name a grounded climate factor and a grounded health aspect, with a relational cue?"""
    if rec.link_level == 'mitigation':
        return 'm32a_mitigation' in reasoning.asserted
    for clause, cats in reasoning.clauses:
        climate_ok = any(c in CLIMATE and grounded(c, rec) for c in cats)
        health_ok = any(c in HEALTH and grounded(c, rec) for c in cats)
        if climate_ok and health_ok and has_any(RELATIONAL_CUES, clause):
            return True
    return False


def connection(rec: RecordSignals, reasoning: Reasoning) -> CheckResult:
    """Does the reasoning state the climate-health link, when the abstract states one?"""
    name = 'connection'
    if rec.neutral or rec.link_level == 'none':
        return CheckResult(name, None, '')
    stated = _link_stated(rec, reasoning)
    if rec.link_level == 'loose':
        if stated or has_any(INCIDENTAL_CUES, reasoning.text):
            return CheckResult(name, 1.0, '')
        feedback = 'The abstract only co-mentions climate and health; the reasoning neither links them nor calls the mention incidental.'
        return CheckResult(name, 0.5, feedback)
    if stated:
        return CheckResult(name, 1.0, '')
    if rec.link_level == 'mitigation':
        feedback = 'The reasoning does not name the mitigation action that the abstract reports (§3.2a).'
    else:
        feedback = 'The abstract links a climate factor to a health aspect, but the reasoning does not state that link (§3.1).'
    return CheckResult(name, 0.0, feedback)


def if_in_doubt(decision: bool, reasoning: Reasoning) -> CheckResult:
    """If the reasoning hedges, the guidance says to include."""
    name = 'if_in_doubt'
    if decision:
        return CheckResult(name, None, '')
    if has_any(HEDGES, reasoning.text):
        return CheckResult(name, 0.0, 'The reasoning expresses doubt but the output excludes; the guidance says: if in doubt, INCLUDE.')
    return CheckResult(name, 1.0, '')


def consistency(decision: bool, reasoning: Reasoning) -> CheckResult:
    """The verdict stated in the reasoning (the last one) should match the output."""
    name = 'consistency'
    verdicts = re.findall(VERDICT, reasoning.text)
    if not verdicts:
        return CheckResult(name, None, '')
    stated_verdict = verdicts[-1]
    if (stated_verdict == 'INCLUDE') == decision:
        return CheckResult(name, 1.0, '')
    output = 'INCLUDE' if decision else 'EXCLUDE'
    return CheckResult(name, 0.0, f'The reasoning concludes {stated_verdict}, but the output says {output}.')


def no_outside_info(rec: RecordSignals, reasoning: Reasoning) -> CheckResult:
    """The reasoning should decide from the abstract, not from categories the abstract lacks (h31_direct excluded)."""
    name = 'no_outside_info'
    if rec.neutral:
        return CheckResult(name, None, '')
    invented = sorted(c for c in reasoning.asserted if c != 'h31_direct' and not grounded(c, rec))
    score = 1 - min(1, len(invented) / 2)
    feedback = f'The reasoning relies on content not in the abstract: {_names(invented)}.' if invented else ''
    return CheckResult(name, score, feedback, tuple(invented))


def run_checks(rec: RecordSignals, decision: bool, reasoning_text: str) -> list[CheckResult]:
    """Run all six checks. Names match the keys of metric_best_balance.WEIGHTS."""
    reasoning = analyse_reasoning(reasoning_text)
    return [
        grounding('climate', rec, reasoning),
        grounding('health', rec, reasoning),
        connection(rec, reasoning),
        if_in_doubt(decision, reasoning),
        consistency(decision, reasoning),
        no_outside_info(rec, reasoning),
    ]
