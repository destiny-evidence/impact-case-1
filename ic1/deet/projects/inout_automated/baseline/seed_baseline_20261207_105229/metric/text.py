"""Text normalisation, sentence and clause splitting, and lexicon matching."""

import functools
import re
import unicodedata
from dataclasses import dataclass

from .lexicons import (
    CASE_SENSITIVE,
    CATEGORIES,
    NEGATION_CUES,
    NEGATIVE_CONTEXTS,
)

Span = tuple[int, int, str]

STOPWORDS = frozenset('the of and in to a is for with on that by this are was were from as be at an which we these or it has have been their'.split())

_SENTENCE_BREAK = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9(])|\n+')
_CLAUSE_BREAK = re.compile(r'[;:]|\b(?:but|however|whereas|although|while)\b', re.IGNORECASE)
_WORD = re.compile(r'[^\W\d_]+')


def normalise(text: str) -> str:
    """
    NFKC-normalise, replace non-breaking spaces and collapse runs of spaces.

    Newlines are kept, because sentence splitting uses them.
    """
    text = unicodedata.normalize('NFKC', text or '')
    text = text.replace(' ', ' ')
    text = re.sub(r'[^\S\n]+', ' ', text)
    return text.strip()


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Return (start, end) offsets of the non-empty sentences of ``text``."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_BREAK.finditer(text):
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def sentences(text: str) -> list[str]:
    """Split ``text`` into sentences, on sentence punctuation and on newlines."""
    return [text[s:e].strip() for s, e in sentence_spans(text)]


def clauses(text: str) -> list[str]:
    """Split each sentence further on semicolons, colons and contrast words."""
    parts: list[str] = []
    for sentence in sentences(text):
        start = 0
        for match in _CLAUSE_BREAK.finditer(sentence):
            parts.append(sentence[start : match.start()])
            start = match.end()
        parts.append(sentence[start:])
    return [part.strip() for part in parts if part.strip()]


def _compile_alternatives(fragments: tuple[str, ...], flags: int) -> re.Pattern[str] | None:
    """Compile fragments as one ``\\b(?:...)`` alternation, or None if there are none."""
    if not fragments:
        return None
    body = '|'.join(f'(?:{fragment})' for fragment in fragments)
    return re.compile(rf'\b(?:{body})', flags)


@functools.cache
def _plain(fragments: tuple[str, ...]) -> re.Pattern[str] | None:
    """Case-insensitive pattern for a context list."""
    return _compile_alternatives(fragments, re.IGNORECASE)


def _mask(text: str, negatives: re.Pattern[str] | None) -> str:
    """Replace negative-context spans with spaces of equal length, so offsets stay valid."""
    if negatives is None:
        return text
    chars = list(text)
    for match in negatives.finditer(text):
        chars[match.start() : match.end()] = ' ' * (match.end() - match.start())
    return ''.join(chars)


@dataclass(frozen=True)
class Matcher:
    """Compiled patterns for one category, with its negative contexts."""

    insensitive: re.Pattern[str] | None
    sensitive: re.Pattern[str] | None
    negatives: re.Pattern[str] | None

    def find(self, text: str) -> list[Span]:
        """Return (start, end, matched) spans, after masking negative contexts."""
        masked = _mask(text, self.negatives)
        spans: list[Span] = []
        for pattern in (self.insensitive, self.sensitive):
            if pattern is None:
                continue
            spans.extend((m.start(), m.end(), text[m.start() : m.end()]) for m in pattern.finditer(masked))
        return sorted(spans)


@functools.cache
def compile_category(
    fragments: tuple[str, ...],
    negatives: tuple[str, ...],
    case_sensitive: frozenset[str],
) -> Matcher:
    """Compile a category once. Fragments in ``case_sensitive`` are matched exactly."""
    sensitive = tuple(f for f in fragments if f in case_sensitive)
    insensitive = tuple(f for f in fragments if f not in case_sensitive)
    return Matcher(
        insensitive=_compile_alternatives(insensitive, re.IGNORECASE),
        sensitive=_compile_alternatives(sensitive, 0),
        negatives=_compile_alternatives(negatives, re.IGNORECASE),
    )


@functools.cache
def _matchers() -> dict[str, Matcher]:
    return {
        name: compile_category(
            tuple(fragments),
            tuple(NEGATIVE_CONTEXTS.get(name, [])),
            frozenset(CASE_SENSITIVE),
        )
        for name, fragments in CATEGORIES.items()
    }


def category_hits(text: str) -> dict[str, list[Span]]:
    """Spans of every lexicon category in ``text`` (normalised). Empty lists for no hit."""
    return {name: matcher.find(text) for name, matcher in _matchers().items()}


def has_any(patterns: list[str], text: str) -> bool:
    """True if any context pattern matches ``text``."""
    pattern = _plain(tuple(patterns))
    return pattern is not None and pattern.search(text) is not None


def first_match(patterns: list[str], text: str) -> str | None:
    """The matched text of the first pattern (in list order) that matches, or None."""
    for pattern in patterns:
        match = re.search(rf'\b(?:{pattern})', text, re.IGNORECASE)
        if match:
            return match.group(0)
    return None


def is_negated(clause: str) -> bool:
    """True if a clause contains a negation cue."""
    return has_any(NEGATION_CUES, clause)


def english_stopword_ratio(text: str) -> float:
    """Share of word tokens that are common English function words."""
    tokens = _WORD.findall(text.lower())
    if not tokens:
        return 0.0
    return sum(token in STOPWORDS for token in tokens) / len(tokens)
