"""Signals derived from the abstract (and its human flags). Computed once per record."""

from dataclasses import dataclass, field
from typing import Literal

from .flags import HumanFlags, flags_for
from .lexicons import (
    ANIMAL,
    CHANGE_WORDS,
    DIMENSIONS,
    PUBTYPE_INELIGIBLE,
    RELATIONAL_CUES,
    SEASONAL,
    SUSTAINABILITY,
)
from .text import (
    Span,
    category_hits,
    english_stopword_ratio,
    first_match,
    has_any,
    normalise,
    sentence_spans,
)

CLIMATE = frozenset(DIMENSIONS['climate'])
HEALTH = frozenset(DIMENSIONS['health'])
ANIMAL_INELIGIBLE_HEALTH = frozenset({'h31_direct', 'hsys', 'm32a_mitigation', 'cche3_food'})
LINK_SENTENCE_MAX = 200

LinkLevel = Literal['mitigation', 'tight', 'loose', 'none']


@dataclass
class RecordSignals:
    """Everything the checks need to know about the abstract."""

    abstract: str
    flags: HumanFlags
    n_words: int
    hits: dict[str, list[Span]]
    present: set[str]
    climate: set[str]
    health: set[str]
    neutral: bool
    thin: bool
    link_level: LinkLevel
    link_sentence: str | None
    background_only: bool
    traps: set[str] = field(default_factory=set)
    pubtype_ineligible: str | None = None


def build_record(abstract: str, document_id: int | None) -> RecordSignals:
    """Derive the signals for one abstract. Pure, apart from reading the flag table."""
    text = normalise(abstract)
    flags = flags_for(document_id)
    n_words = len(text.split())

    neutral = n_words < 5 or flags.language_unassessable or english_stopword_ratio(text) < 0.15
    letters = sum(c.isalpha() for c in text)
    non_space = sum(not c.isspace() for c in text)
    letter_ratio = letters / non_space if non_space else 0.0
    thin = n_words < 40 or flags.abstract_incomplete or letter_ratio < 0.6

    hits = category_hits(text)
    present = {name for name, spans in hits.items() if spans}
    climate = present & CLIMATE
    health = present & HEALTH

    sentence_list = sentence_spans(text)
    link_level, link_sentence = _link(text, sentence_list, hits, climate, health, present)

    return RecordSignals(
        abstract=text,
        flags=flags,
        n_words=n_words,
        hits=hits,
        present=present,
        climate=climate,
        health=health,
        neutral=neutral,
        thin=thin,
        link_level=link_level,
        link_sentence=link_sentence,
        background_only=_background_only(sentence_list, hits, climate),
        traps=_traps(text, present, climate, health),
        pubtype_ineligible=first_match(PUBTYPE_INELIGIBLE, text),
    )


def _spans_in(hits: dict[str, list[Span]], names: set[str], start: int, end: int) -> list[Span]:
    """Spans of the given categories that start inside [start, end)."""
    return [span for name in names for span in hits[name] if start <= span[0] < end]


def _overlaps(a: Span, b: Span) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _link(
    text: str,
    sentence_list: list[tuple[int, int]],
    hits: dict[str, list[Span]],
    climate: set[str],
    health: set[str],
    present: set[str],
) -> tuple[LinkLevel, str | None]:
    """How the abstract relates its climate and health aspects."""
    if 'm32a_mitigation' in present:
        return 'mitigation', None
    if climate and health:
        for start, end in sentence_list:
            climate_spans = _spans_in(hits, climate, start, end)
            health_spans = _spans_in(hits, health, start, end)
            separate = any(not _overlaps(a, b) for a in climate_spans for b in health_spans)
            sentence = text[start:end].strip()
            if separate and has_any(RELATIONAL_CUES, sentence):
                return 'tight', sentence[:LINK_SENTENCE_MAX]
        return 'loose', None
    return 'none', None


def _background_only(
    sentence_list: list[tuple[int, int]],
    hits: dict[str, list[Span]],
    climate: set[str],
) -> bool:
    """Three or more sentences, with every climate hit in the opening sentence."""
    if len(sentence_list) < 3 or not climate:
        return False
    first_end = sentence_list[0][1]
    climate_spans = [span for name in climate for span in hits[name]]
    return all(span[0] < first_end for span in climate_spans)


def _traps(text: str, present: set[str], climate: set[str], health: set[str]) -> set[str]:
    """Surface patterns that look relevant but usually are not."""
    traps: set[str] = set()
    if has_any(SUSTAINABILITY, text) and not climate:
        traps.add('sustainability_only')
    if has_any(SEASONAL, text) and climate <= {'c22_weather'} and not has_any(CHANGE_WORDS, text):
        traps.add('seasonal_only')
    if 'h31_subclinical' in present and not health:
        traps.add('subclinical_only')
    if has_any(ANIMAL, text) and not (health & ANIMAL_INELIGIBLE_HEALTH):
        traps.add('animal_only')
    return traps
