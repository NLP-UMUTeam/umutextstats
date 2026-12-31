import pandas as pd
import pytest

from umutextstats.dimensions.count import SentenceCountDimension
from umutextstats.dimensions.error import (
    ErrorCapitalizationStartingWithLowerCaseDimension,
    ErrorStyleSentencesStartingWithNumbers,
)
from umutextstats.dimensions.readability import ReadabilityDimension
from umutextstats.dimensions.rtie import RTIEDimension
from umutextstats.text.sentence import (
    count_sentence_endings,
    count_sentences,
    get_sentences,
    iter_sentence_spans,
)


@pytest.mark.parametrize("text, expected", [
    ("  ", ()),
    ("Cuesta 15.000 euros. Fin", ("Cuesta 15.000 euros.", "Fin")),
    ("Mide 3.14 m.", ("Mide 3.14 m.",)),
    ("La Dra. Gil habló con el Sr. Ruiz.", ("La Dra. Gil habló con el Sr. Ruiz.",)),
    ("«Hola.» ¿Qué tal?!", ("«Hola.»", "¿Qué tal?!")),
    ("Hola.Adiós.", ("Hola.", "Adiós.")),
    ("Visita um.es. Fin.", ("Visita um.es.", "Fin.")),
    ("Mira https://www.um.es/a?q=3.14. Fin", ("Mira https://www.um.es/a?q=3.14.", "Fin")),
    ("Usa a.b@um.es. Fin", ("Usa a.b@um.es.", "Fin")),
    ("  😊 Hola!\n\tadiós  ", ("😊 Hola!", "adiós")),
])
def test_shared_boundaries(text, expected):
    spans = list(iter_sentence_spans(text))
    assert tuple(s.text for s in spans) == get_sentences(text) == expected
    assert count_sentences(text) == len(expected)
    assert all(text[s.start:s.end] == s.text for s in spans)
    assert all(a.end <= b.start for a, b in zip(spans, spans[1:]))


def test_raw_punctuation_is_a_separate_measure():
    assert count_sentence_endings("El Sr. Gil pagó 3.14 euros.") == 3
    assert count_sentences("El Sr. Gil pagó 3.14 euros.") == 1


def test_dimensions_share_boundaries():
    text = "El Sr. Gil pagó 15.000 euros. Fin"
    df = pd.DataFrame({"text_norm": [text], "sentence_count": [99]})
    dim = SentenceCountDimension(key="count")
    assert dim.compute_single(df.iloc[0]) == dim.compute(df).iloc[0] == 2
    assert ReadabilityDimension(key="read")._analyze_text(text)[2] == 2
    assert RTIEDimension(key="rtie")._sentences(text) == list(get_sentences(text))


def test_error_evidence_with_unicode_and_numeric_separators():
    text = "😊 Cuesta 15.000 euros.\n 15.0 euros más. Escribe a a.b@um.es. fin."
    numbers = ErrorStyleSentencesStartingWithNumbers(key="numbers")
    lower = ErrorCapitalizationStartingWithLowerCaseDimension(key="lower")
    for dim, expected in [(numbers, "15.0 euros más."), (lower, "fin.")]:
        sentences, matches = dim._analyze_text(text)
        assert len(sentences) == 4
        match, = matches
        assert match.group(0) == text[match.start():match.end()] == expected
