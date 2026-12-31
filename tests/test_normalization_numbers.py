import pandas as pd
import pytest

from umutextstats.preprocessing import preprocess_dataframe
from umutextstats.preprocessing.normalizer import default_normalizer
from umutextstats.preprocessing.steps import RemoveRepeatedCharsStep


@pytest.mark.parametrize("number", [
    "15.000", "15.0", "1.000.000", "15.000,00", "0,0001", "1000",
    "111222333", "000042", "٩٩٩", "１２２２",
])
def test_repeated_digits_are_preserved(number):
    assert RemoveRepeatedCharsStep()(number) == number
    assert default_normalizer().normalize(number) == number


def test_repetitions_next_to_digits():
    assert RemoveRepeatedCharsStep()("sííí000!!!") == "sí000!"
    assert default_normalizer().normalize("Holaaaa 1000!!!") == "hola 1000!"


def test_amounts_in_dataframe():
    text = "El presupuesto será de 15.000 euros y comenzará el próximo 12 de enero de 2027."
    frame = preprocess_dataframe(pd.DataFrame({"text_raw": [text]}), show_progress=False)
    assert frame.at[0, "text_raw"] == text
    assert frame.at[0, "text_norm"] == text.lower()
