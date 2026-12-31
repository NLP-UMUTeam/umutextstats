from types import SimpleNamespace

import pandas as pd
import pytest

from umutextstats.cli import extract
from umutextstats.preprocessing import prepare_stanza_input, preprocess_dataframe


def test_clean_is_derived_from_raw_not_lowercase_or_csv_fields():
    df = pd.DataFrame({
        "text_raw": ["<b>José García</b> visita Madrid. https://example.org", "murcia"],
        "text_clean": ["ignored", "ignored"],
    })
    preprocess_dataframe(df, show_progress=False)
    before = df.copy()
    prepare_stanza_input(df, "text_clean")
    assert df.text_clean.tolist() == ["José García visita Madrid.", "murcia"]
    assert df.text_norm.tolist() == ["josé garcía visita madrid.", "murcia"]
    pd.testing.assert_frame_equal(df[["text_raw", "text_norm"]], before[["text_raw", "text_norm"]])


def test_cli_stanza_receives_case_preserved_column(tmp_path, monkeypatch):
    from umutextstats.cli.main import build_parser

    source = tmp_path / "input.csv"
    source.write_text("text\nMaría visita Murcia.\n", encoding="utf-8")
    calls = []

    def annotate(frame, **kwargs):
        calls.append((kwargs["input_column"], frame[kwargs["input_column"]].tolist()))
        return frame

    monkeypatch.setattr(extract, "annotate_dataframe_with_stanza", annotate)
    args = build_parser().parse_args([
        "extract", str(source), "--only", "document-structure", "--no-cache",
        "-o", str(tmp_path / "out.jsonl"),
    ])
    extract.run_extract(args)
    assert calls == [("text_clean", ["María visita Murcia."])]


def test_full_api_preserves_case_in_actual_tag_formatters(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from umutextstats.server.app import app, manager as service
    from umutextstats.server import manager

    class Annotator(manager.StanzaAnnotator):
        def __post_init__(self):
            pass

        def annotate_texts(self, texts):
            assert texts == ["María", "Madrid"]
            result = []
            for token, label in zip(texts, ["PER", "LOC"]):
                word = SimpleNamespace(text=token, upos="PROPN", feats="Gender=Fem",
                                       deprel="root", head=0)
                entity = SimpleNamespace(text=token, type=label)
                sentence = SimpleNamespace(words=[word], ents=[entity])
                result.append(SimpleNamespace(sentences=[sentence]))
            return result

    subset = manager.filter_config(manager.load_config(),
        "morphosyntax-gender|lexical-locations-density|stylometry-corpus")
    monkeypatch.setattr(manager, "configuration", lambda profile: subset)
    monkeypatch.setattr(service, "annotator", Annotator())
    response = TestClient(app).post("/analyze/batch", json={
        "profile": "full", "include_references": True,
        "documents": [{"text": "<b>María</b>"}, {"text": "Madrid"}],
    })
    assert response.status_code == 200
    a, b = response.json()["documents"]
    assert a["text"] == "<b>María</b>"
    assert a["references"]["text_clean"] == "María"
    assert a["references"]["text_norm"] == "maría"
    assert b["references"]["text_clean"] == "Madrid"
    assert b["references"]["tagged_ner"] == "LOC(Madrid)"
    pos = a["references"]["tagged_pos"]
    hit, = a["dimensions"]["morphosyntax-gender-words-feminine"]["evidence"]
    assert pos[hit["start"]:hit["end"]] == hit["text"] == "María"


@pytest.mark.parametrize("column, expected", [
    ("text_clean", "María pagó 15.000 euros."),
    ("text_norm", "maría pagó 15.000 euros."),
    ("text_raw", "<b>María</b> pagó 15.000 euros."),
])
def test_configured_inputs_are_consistent(column, expected, tmp_path, monkeypatch):
    from umutextstats.cli import inspect
    from umutextstats.config import load_config
    from umutextstats.config.yaml_exporter import dump_yaml_config

    config = tmp_path / "input.yaml"
    config.write_text(f"nlp:\n  input_column: {column}\n", encoding="utf-8")
    config.write_text(dump_yaml_config(load_config(config)), encoding="utf-8")
    assert load_config(config).nlp.input_column == column
    raw = "<b>María</b> pagó 15.000 euros."
    source = tmp_path / "input.txt"
    source.write_text(raw, encoding="utf-8")
    df = preprocess_dataframe(pd.DataFrame({"text_raw": [raw]}), show_progress=False)
    assert prepare_stanza_input(df, column)[column].iloc[0] == expected
    assert df.text_norm.iloc[0] == "maría pagó 15.000 euros."

    class Annotator:
        def annotate_texts(self, texts):
            assert texts == [expected]
            return [SimpleNamespace(sentences=[])]

    monkeypatch.setattr(inspect, "StanzaAnnotator", lambda **kw: Annotator())
    monkeypatch.setattr(inspect, "inspect_dimension_text", lambda **kw: kw["text"])
    monkeypatch.setattr(inspect, "render_inspection", lambda result, text: result)
    inspect.run_inspect(SimpleNamespace(
        config=config, input=str(source), annotate=True, key="test", no_segments=True,
    ))


def test_legacy_config_preserves_inspect_and_extract_defaults(tmp_path):
    from umutextstats.config import load_config
    from umutextstats.config.yaml_exporter import dump_yaml_config

    path = tmp_path / "old.yaml"
    path.write_text("nlp: {backend: stanza}", encoding="utf-8")
    path.write_text(dump_yaml_config(load_config(path)), encoding="utf-8")
    nlp = load_config(path).nlp
    assert nlp.input_column == "text_norm"
    assert nlp.inspection_column == "text_raw"


def test_reject_arbitrary_column(tmp_path):
    from umutextstats.config import load_config

    path = tmp_path / "bad.yaml"
    path.write_text("nlp: {input_column: author}", encoding="utf-8")
    with pytest.raises(ValueError, match="input_column"):
        load_config(path)


def test_dictionary_pos_filter_accepts_mixed_case_annotations():
    from umutextstats.dictionaries import DictionaryEntries
    from umutextstats.dimensions.word_per_dictionary import WordPerDictionary

    loader = SimpleNamespace(load=lambda _: DictionaryEntries(words=["médica"], exceptions=[]))
    dim = WordPerDictionary(key="test", dictionary_name="test", pos_tag="NOUN",
                            dictionary_loader=loader)
    hit, = dim.get_accepted_matches("la médica", "La__(DET), Médica__(NOUN)")
    assert hit.span() == (3, 9)
