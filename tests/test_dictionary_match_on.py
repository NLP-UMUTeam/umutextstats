from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from umutextstats.config import load_config
from umutextstats.config.inspect import inspect_dimension_text, build_match_distribution
from umutextstats.config.yaml_exporter import dump_yaml_config
from umutextstats.dictionaries import DictionaryEntries
from umutextstats.dimensions.word_per_dictionary import WordPerDictionary
from umutextstats.extraction import ExtractionEngine

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "dictionary-match.yaml"


def dim(words, mode="lemma", exceptions=(), **kw):
    loader = SimpleNamespace(load=lambda _: DictionaryEntries(list(words), list(exceptions)))
    return WordPerDictionary(key="sample", dictionary_name="test", match_on=mode,
                             dictionary_loader=loader, **kw)


def tok(text, lemma, tag="VERB", start=0, word=None):
    return dict(text=text, word=word or text, lemma=lemma, pos=tag, start=start,
                end=start + len(text), source="text_clean")


def frame(text, tokens, count=1):
    return pd.DataFrame([dict(text_raw="<b>" + text + "</b>", text_clean=text,
                              text_norm=text.lower(), word_count=count,
                              linguistic_tokens=tokens)], index=[8])


def test_extraction_and_config_round_trip(tmp_path):
    path = tmp_path / "test.yaml"
    path.write_text(dump_yaml_config(load_config(EXAMPLE)), encoding="utf-8")
    config = load_config(path)
    text = "Modernizaron"
    df = frame(text, [tok(text, "modernizar")])
    df["tagged_pos"] = "Modernizaron__(VERB)"
    results = ExtractionEngine(config=config, show_progress=False).compute(df).dimensions
    assert results["verbalizers-text"].values.iloc[0] == 0
    assert results["verbalizers-word"].values.iloc[0] == 0
    result = results["verbalizers-lemma"]
    assert result.values.iloc[0] == 100
    assert result.evidence_descriptor.source == "text_clean"
    assert result.evidence.iloc[0] == [{"text": text, "start": 0, "end": 12}]
    assert config.dimensions[-1].pos_tag == "VERB"


@pytest.mark.parametrize("regex", [True, False])
def test_pos_by_occurrence_and_negation(regex):
    df = frame("Vino vino", [tok("Vino", "vino", "NOUN"), tok("vino", "venir", start=5)], 2)
    df["tagged_pos"] = "Vino__(VERB), vino__(NOUN)"
    d = dim(["vino"], "word", pos_tag="VERB", use_regex=regex)
    assert d.compute_single(df.iloc[0]) == 50
    assert d.compute_result(df).evidence.iloc[0] == [{"text": "vino", "start": 5, "end": 9}]
    assert dim(["venir"], exceptions=["VENIR"], use_regex=regex).compute(df).iloc[0] == 0
    assert dim(["venir"], use_regex=regex).compute(df).iloc[0] == 50


def test_contraction_matches_components_but_counts_one_surface():
    df = frame("del", [tok("del", "de", "ADP", word="de"), tok("del", "el", "DET", word="el")])
    d = dim(["de", "de", "el"], "word", percentage=False)
    assert d.compute_single(df.iloc[0]) == 1
    assert d.compute_result(df).evidence.iloc[0] == [{"text": "del", "start": 0, "end": 3}]
    assert dim(["el"], pos_tag="DET").compute_single(df.iloc[0]) == 100


def test_matches_whole_lemma_and_preserves_enclitic_surface():
    df = frame("explicárselo", [tok("explicárselo", "explicar", word="explicar"),
                               tok("explicárselo", "selo", "NOUN", word="selo")])
    assert dim(["plicar"]).compute_single(df.iloc[0]) == 0
    hit, = dim(["explicar"], pos_tag="VERB").inspect(df.iloc[0]).matches
    assert hit.match == "explicárselo"
    assert dim(["dar"]).compute_single(frame("dámelo", [tok("dámelo", "dámelar")]).iloc[0]) == 0


def test_inspect_uses_the_clean_reference():
    text = "Modernizaron"
    annotations = {"linguistic_tokens": [tok(text, "modernizar")], "text_clean": text}
    inspection = inspect_dimension_text(config=load_config(EXAMPLE), key="verbalizers-lemma",
                                       text="<b>Modernizaron</b>", annotations=annotations)
    assert inspection.offset_source == "text_clean"
    _, ref = build_match_distribution(inspection, "<b>Modernizaron</b>", annotations)
    hit, = inspection.matches
    assert ref[hit.start:hit.end] == hit.match == text


def test_no_stanza_is_unavailable_not_a_lexical_match():
    d = dim(["dar"])
    df = pd.DataFrame({"text_norm": ["dar"]})
    assert d.compute(df).iloc[0] is None
    with pytest.raises(ValueError, match="annotate"):
        d.inspect(df.iloc[0])
    assert d.compute(frame("", [], 0)).iloc[0] == 0


def test_bad_mode(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("dimensions: [{key: x, class: WordPerDictionary, match_on: lemmas}]")
    with pytest.raises(ValueError, match="match_on"):
        load_config(path)


def test_lemma_processor_required(tmp_path):
    path = tmp_path / "nolemma.yaml"
    path.write_text("nlp: {processors: [tokenize, pos]}\n"
                    "dimensions: [{key: x, class: WordPerDictionary, match_on: lemma}]")
    with pytest.raises(ValueError, match="lemma processor"):
        load_config(path)


def test_api_keeps_surface_evidence(monkeypatch):
    pytest.importorskip("fastapi")
    from umutextstats.server import manager
    from umutextstats.server.app import Document

    def annotate(df, **kwargs):
        df["linguistic_tokens"] = [[tok("modernizaron", "modernizar", start=4)]]
        df["tagged_pos"] = "Los__(DET), modernizaron__(VERB)"
        return df

    service = manager.PipelineManager(EXAMPLE)
    service.annotator = object()
    monkeypatch.setattr(manager, "annotate_dataframe_with_stanza", annotate)
    payload = service.analyze([Document(text="<b>Los</b> modernizaron.")], "full",
                              include_references=True)
    doc = payload["documents"][0]
    key = "verbalizers-lemma"
    source = payload["metadata"]["dimension_metadata"][key]["evidence"]["source"]
    assert source == "text_clean"
    hit, = doc["dimensions"][key]["evidence"]
    assert doc["references"][source][hit["start"]:hit["end"]] == "modernizaron"
