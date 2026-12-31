"""Exercise the shipped Spanish YAML through the real extraction factory."""

import pandas as pd
import pytest

from umutextstats.cli.extract import filter_config
from umutextstats.config import load_config
from umutextstats.extraction import ExtractionEngine
from umutextstats.preprocessing import preprocess_dataframe

LOWER = "errors-orthographics-sentences-starting-in-lowercase"
NUMBER = "errors-sentences-starting-with-numbers"
REPEATED = "errors-sentences-starting-with-the-same-word"


@pytest.fixture(scope="module")
def results():
    texts = [
        "Hola. Adiós.",
        "Hola. adiós.",
        "hola. adiós.",
        "¡Hola, María! ¿Cómo estás?",
        "1000 personas. Hola.",
        "Hola. hola.",
        "Holaaa mundo. Hola de nuevo.",
    ]
    frame = preprocess_dataframe(
        pd.DataFrame({"text_raw": texts}), show_progress=False
    )
    config = filter_config(load_config(), "|".join([LOWER, NUMBER, REPEATED]))
    return ExtractionEngine(config=config, show_progress=False).compute(frame).dimensions


def test_capitalization_uses_original_case_and_offsets(results):
    result = results[LOWER]
    assert result.values.iloc[:4].tolist() == [0.0, 50.0, 100.0, 0.0]
    assert result.evidence_descriptor.source == "text_raw"
    assert result.evidence.iloc[1] == [{"text": "adiós.", "start": 6, "end": 12}]


def test_number_evidence_keeps_all_digits(results):
    result = results[NUMBER]
    assert result.values.iloc[4] == 50.0
    assert result.evidence_descriptor.source == "text_raw"
    assert result.evidence.iloc[4] == [
        {"text": "1000 personas.", "start": 0, "end": 14}
    ]


def test_repeated_starts_ignore_case_but_preserve_spelling(results):
    assert results[REPEATED].values.iloc[5:].tolist() == [100.0, 0.0]
