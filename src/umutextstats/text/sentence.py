from collections.abc import Iterator
from functools import lru_cache
from typing import NamedTuple

import regex as re

from umutextstats.text.patterns import ABBREVIATIONS, SENTENCE_END_REGEX


class SentenceSpan(NamedTuple):
    """Offsets are Python character indices into the input, end exclusive."""

    text: str
    start: int
    end: int


# Keep punctuation inside addresses, but leave final punctuation for the
# boundary scanner. Restrict bare domains so "Hola.Adiós" still splits.
_ADDRESS = re.compile(
    r'''(?ix)
    (?<![\w.+-])
    (?:
        (?:https?://|www\.)[^\s<>"«»]+
        | [\w.%+-]+@(?:[\w-]+\.)+[a-z]{2,63}\b
        | (?:[\w-]+\.)+(?:es|com|org|net|edu|gov|eu|io)\b
          (?:[/?\#][^\s<>"«»]*)?
    )
    '''
)
_ABBREVIATION = re.compile(
    r"(?i)(?<!\w)(?:" + "|".join(map(re.escape, sorted(ABBREVIATIONS))) + r")\.(?![.!?])"
)
_CLOSERS = "\"'»”’)]}"


def iter_sentence_spans(text: str) -> Iterator[SentenceSpan]:
    """Segment original text without rewriting it or shifting offsets."""
    text = "" if text is None else str(text)
    protected = {m.end() - 1 for m in _ABBREVIATION.finditer(text)}
    for address in _ADDRESS.finditer(text):
        end = address.start() + len(address.group().rstrip(".,!?:;…" + _CLOSERS))
        protected.update(
            m.start() for m in SENTENCE_END_REGEX.finditer(text, address.start(), end)
        )

    start = 0
    for match in SENTENCE_END_REGEX.finditer(text):
        pos, end = match.span()
        if pos in protected:
            continue
        if (
            match.group() == "." and pos > 0 and end < len(text)
            and text[pos - 1].isdigit() and text[end].isdigit()
        ):
            continue
        while end < len(text) and text[end] in _CLOSERS:
            end += 1
        while start < end and text[start].isspace():
            start += 1
        if start < end:
            yield SentenceSpan(text[start:end], start, end)
        start = end

    tail = text[start:].strip()
    if tail:
        start = text.index(tail, start)
        yield SentenceSpan(tail, start, start + len(tail))


@lru_cache(maxsize=50_000)
def get_sentences(text: str) -> tuple[str, ...]:
    return tuple(span.text for span in iter_sentence_spans(text))


@lru_cache(maxsize=50_000)
def count_sentence_endings(text: str) -> int:
    """Count raw punctuation groups, including those inside tokens."""
    return len(SENTENCE_END_REGEX.findall("" if text is None else str(text)))


@lru_cache(maxsize=50_000)
def count_sentences(text: str) -> int:
    return len(get_sentences(text))
