import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from umutextstats.cli.main import build_parser
from umutextstats.server import manager
from umutextstats.server.app import app

client = TestClient(app)


def test_discovery():
    assert build_parser().parse_args(["serve"]).port == 8020
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/capabilities").json()["default_profile"] == "basic"
    assert len(client.get("/features?profile=full").json()["dimensions"]) > 2
    assert len(client.get("/features").json()["dimensions"]) == 2


def test_single_and_batch():
    docs = [{"id": 0, "text": "Hola mundo."}, {"id": "b", "text": "Murcia."}]
    single = client.post("/analyze", json=docs[0]).json()
    result = client.post("/analyze/batch", json={"documents": docs}).json()
    assert result["metadata"]["_type"] == "metadata"
    assert result["documents"][0] == single["documents"][0]
    assert [d["id"] for d in result["documents"]] == [0, "b"]
    assert [d["dimensions"]["stylometry-corpus-words-count"]["value"]
            for d in result["documents"]] == [2, 1]


def test_validation():
    for payload in [{"text": " "}, {"text": "ok", "profile": "other"},
                    {"text": "ok", "config": "/tmp/x"}]:
        assert client.post("/analyze", json=payload).status_code == 422
    assert client.post("/analyze/batch", json={"documents": []}).status_code == 422
    docs = [{"text": "a" * 20000}] * 6
    assert client.post("/analyze/batch", json={"documents": docs}).status_code == 413


def test_missing_models(monkeypatch):
    def fail(**kwargs):
        raise ImportError("stanza")
    monkeypatch.setattr(manager, "StanzaAnnotator", fail)
    response = client.post("/analyze", json={"profile": "full", "text": "Hola"})
    assert response.status_code == 503


def test_lazy_reuse(monkeypatch):
    from umutextstats.server.app import Document
    pipeline = manager.PipelineManager()
    basic = manager.configuration("basic")
    instances = []
    monkeypatch.setattr(manager, "configuration", lambda profile: basic)
    monkeypatch.setattr(manager, "StanzaAnnotator", lambda **kwargs: object())
    def annotate(frame, **kwargs):
        instances.append(kwargs["annotator"])
        return frame
    monkeypatch.setattr(manager, "annotate_dataframe_with_stanza", annotate)
    for _ in range(2):
        pipeline.analyze([Document(text="Una prueba.")], "full")
    assert instances[0] is instances[1]


def test_mixed_files_order_ids_metadata_and_sources():
    files = [
        ("files", ("a.csv", '\ufeffuid;body;label\n001;"Murcia; centro";news\n')),
        ("files", ("b.jsonl", '{"uid":"001","body":"Otro","metadata":{"n":3},"label":"poem"}')),
        ("files", ("c.txt", "Uno\n\nDos")),
    ]
    response = client.post("/analyze/files", files=files, data={
        "text_key": "body", "id_key": "uid", "txt_mode": "line", "csv_separator": ";",
    })
    assert response.status_code == 200, response.text
    docs = response.json()["documents"]
    assert [d["id"] for d in docs] == ["001", "001", 2, 3]
    assert [d["text"] for d in docs] == ["Murcia; centro", "Otro", "Uno", "Dos"]
    assert docs[0]["metadata"] == {"label": "news"}
    assert docs[1]["metadata"] == {"label": "poem", "n": 3}
    assert docs[3]["source"] == {"file": "c.txt", "file_index": 3, "line": 3}


def test_default_txt_file():
    r = client.post("/analyze/files", files={"files": ("test.txt", "A\nB")})
    assert [d["text"] for d in r.json()["documents"]] == ["A\nB"]


@pytest.mark.parametrize("filename,content,status", [
    ("x.csv", "foo\nHola", 422),
    ("x.csv", "text,text\nHola,Adiós", 422),
    ("x.txt", b"\xff", 422),
    ("x.jsonl", '{"text": "hola", "id": false}', 422),
    ("x.jsonl", '{"text": "hola", "n":NaN}', 422),
    ("x.jsonl", '{"text":"Hola","a":1,"metadata":{"a":2}}', 422),
    ("x.jsonl", '{"text": "hola"}\n{', 422),
    ("x.txt", "a\n" * 51, 413),
    ("x.txt", "a" * 20001, 422),
    ("x.txt", "  ", 422),
    ("x.xml", "a", 422),
])
def test_bad_files(filename, content, status):
    r = client.post("/analyze/files", files={"files": (filename, content)},
                    data={"txt_mode": "line"})
    assert r.status_code == status


def test_metadata_in_json_endpoints():
    doc = {"text": "Hola", "metadata": {"a": [1, "b"], "label": "news"}}
    for path, data in [("/analyze", doc), ("/analyze/batch", {"documents": [doc]})]:
        r = client.post(path, json=data)
        assert r.json()["documents"][0]["metadata"] == doc["metadata"]


def test_reference_opt_in_preserves_existing_response():
    assert client.get("/capabilities").json()["include_references"] == {
        "supported": True, "default": False,
    }
    payload = {"text": "¡HOLA! 😊\n\nMurcia", "metadata": {"label": "test"}}
    original = client.post("/analyze", json=payload).json()
    assert "references" not in original["documents"][0]
    enriched = client.post("/analyze", json={**payload, "include_references": True}).json()
    record = enriched["documents"][0]
    refs = record.pop("references")
    assert enriched == original
    assert "text_raw" not in refs
    assert "murcia" in refs["text_norm"]
    for source, length in record["reference_lengths"].items():
        text = record["text"] if source == "text_raw" else refs[source]
        assert len(text) == length


def test_batch_and_upload_use_independent_references():
    docs = [{"id": "a", "text": "UNO"}, {"id": "a", "text": "DOS"}]
    batch = client.post("/analyze/batch", json={
        "include_references": True, "documents": docs,
    })
    files = client.post("/analyze/files", files={"files": ("test.txt", "UNO\nDOS")},
                        data={"include_references": "true", "txt_mode": "line"})
    for response in (batch, files):
        assert response.status_code == 200
        records = response.json()["documents"]
        assert [r["references"]["text_norm"] for r in records] == ["uno", "dos"]
    assert files.json()["documents"][1]["source"]["line"] == 2


def test_reference_field_requires_boolean():
    response = client.post("/analyze", json={"include_references": ["text"], "text": "Hola"})
    assert response.status_code == 422


def test_full_reference_matches_actual_pos_extractor(monkeypatch):
    from umutextstats.server.app import manager as service
    tagged = "el__(DET)(Gender=Masc), día__(NOUN)(Gender=Masc), maría__(PROPN)(Gender=Fem)"
    def annotate(frame, **kwargs):
        frame["tagged_pos"] = tagged
        return frame

    config = manager.filter_config(manager.load_config(), "morphosyntax-gender")
    monkeypatch.setattr(manager, "configuration", lambda profile: config)
    monkeypatch.setattr(manager, "annotate_dataframe_with_stanza", annotate)
    monkeypatch.setattr(service, "annotator", object())
    response = client.post("/analyze", json={
        "text": "El día María", "profile": "full", "include_references": True,
    })
    assert response.status_code == 200
    record = response.json()["documents"][0]
    key = "morphosyntax-gender-words-feminine"
    source = response.json()["metadata"]["dimension_metadata"][key]["evidence"]["source"]
    ref = record["references"][source]
    assert ref == tagged
    hit, = record["dimensions"][key]["evidence"]
    assert ref[hit["start"]:hit["end"]] == hit["text"] == "maría"
