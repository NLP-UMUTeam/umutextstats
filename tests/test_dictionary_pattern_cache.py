from types import SimpleNamespace

import pytest

from umutextstats.dictionaries import DictionaryEntries
from umutextstats.dimensions.word_per_dictionary import (
    WordPerDictionary,
    _compile_dictionary_pattern as compile_pattern,
)


@pytest.fixture(autouse=True)
def reset_cache():
    compile_pattern.cache_clear()
    yield
    compile_pattern.cache_clear()


def dimension(words, exceptions=(), name="one", regex=True):
    entries = DictionaryEntries(words=list(words), exceptions=list(exceptions))
    return WordPerDictionary(
        key=name, dictionary_name=name, use_regex=regex,
        dictionary_loader=SimpleNamespace(load=lambda _: entries),
    )


def test_shares_patterns_across_instances_but_not_lists():
    first = dimension(["sol", "luna"], ["luna"])
    second = dimension(["sol", "luna"], ["luna"], name="two")
    info = compile_pattern.cache_info()
    assert (info.misses, info.hits, info.currsize) == (2, 4, 2)
    assert first.patterns[1] is second.exception_patterns[0]
    first.patterns.clear()
    first.exception_patterns.clear()
    assert len(second.patterns) == 2 and len(second.exception_patterns) == 1


def test_order_duplicates_boundaries_and_offsets():
    dim = dimension(["luna", "sol", "luna"])
    before = compile_pattern.cache_info()
    matches = dim.iter_positive_matches("SOL solera Luna")
    assert [(m.group(), m.span()) for m in matches] == [
        ("Luna", (11, 15)), ("SOL", (0, 3)), ("Luna", (11, 15))
    ]
    assert compile_pattern.cache_info() == before


def test_new_content_under_same_name():
    dimension(["sol"])
    dim = dimension(["luna"])
    assert [m.group() for m in dim.iter_positive_matches("sol luna")] == ["luna"]
    assert compile_pattern.cache_info().misses == 2


def test_error_context_is_not_cached():
    for name in ("first", "second"):
        with pytest.raises(ValueError) as error:
            dimension(["a"], ["b", "("], name=name)
        assert f"'{name}' (exception) at line 2" in str(error.value)
    assert compile_pattern.cache_info().currsize == 2


def test_literal_mode_bypasses_cache():
    dimension(["sol"], ["luna"], regex=False)
    assert compile_pattern.cache_info().misses == 0
