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
    def fail():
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
    monkeypatch.setattr(manager, "StanzaAnnotator", object)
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
