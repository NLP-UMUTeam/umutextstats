import pandas as pd
import pytest
import yaml

from umutextstats.config import load_config
from umutextstats.config.yaml_exporter import dump_yaml_config
from umutextstats.nlp import annotate_dataframe_with_stanza

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from umutextstats.server import manager
from umutextstats.server.app import create_app


def config_path(tmp_path, **settings):
    path = tmp_path / "custom.yaml"
    data = {
        "language": "en",
        "nlp": {"backend": "stanza", "processors": ["tokenize", "pos"]},
        "dimensions": [
            {"key": "document-structure", "class": "ParagraphCountDimension"},
            {"key": "other", "class": "ParagraphCountDimension"},
        ],
    }
    data.update(settings)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_yaml_round_trip(tmp_path):
    path = config_path(tmp_path, nlp={"backend": None}, server={"preload": True})
    path.write_text(dump_yaml_config(load_config(path)), encoding="utf-8")
    config = load_config(path)
    assert config.language == "en"
    assert config.nlp.backend is None
    assert config.server.preload and not config.server.warmup


@pytest.mark.parametrize("data", [
    {"nlp": {"processors": []}},
    {"nlp": {"backend": "unknown"}},
    {"nlp": {"processors": ["pos", "pos"]}},
    {"server": {"warm_up": True}},
    {"server": {"default_profile": "other"}},
    {"language": ""},
])
def test_bad_options(tmp_path, data):
    with pytest.raises(ValueError):
        load_config(config_path(tmp_path, **data))


def test_legacy_defaults(tmp_path):
    path = tmp_path / "old.yaml"
    path.write_text("dimensions: []", encoding="utf-8")
    config = load_config(path)
    assert config.language == "es" and config.nlp.backend == "stanza"
    assert not config.server.preload and not config.server.warmup


@pytest.mark.parametrize("preload,warmup", [(True, True), (True, False), (False, True), (False, False)])
def test_startup_reuses_model(tmp_path, monkeypatch, preload, warmup):
    models, calls = [], []

    def build(**kwargs):
        models.append(kwargs)
        return object()

    def annotate(frame, **kwargs):
        calls.append(kwargs["annotator"])
        return frame

    monkeypatch.setattr(manager, "StanzaAnnotator", build)
    monkeypatch.setattr(manager, "annotate_dataframe_with_stanza", annotate)
    path = config_path(tmp_path, server={"preload": preload, "warmup": warmup})
    with TestClient(create_app(path)) as client:
        caps = client.get("/capabilities").json()
        assert caps["language"] == "en"
        assert caps["stanza_loaded"] == (preload or warmup)
        assert caps["startup"]["warmed_up"] == warmup
        assert len(calls) == int(warmup)
        assert len(client.get("/features").json()["dimensions"]) == 1
        assert len(client.get("/features?profile=full").json()["dimensions"]) == 2
        for _ in range(2):
            result = client.post("/analyze", json={"profile": "full", "text": "Test."})
            assert result.json()["documents"][0]["text"] == "Test."
        assert models == [{"lang": "en", "processors": "tokenize,pos"}]
        assert len(calls) == 2 + int(warmup)
        assert all(m is calls[0] for m in calls)


def test_no_stanza_default_full(tmp_path, monkeypatch):
    monkeypatch.setattr(manager, "StanzaAnnotator", lambda **kw: pytest.fail("unwanted model"))
    path = config_path(tmp_path, nlp={"backend": None},
                       server={"default_profile": "full", "preload": True, "warmup": True})
    with TestClient(create_app(path)) as client:
        assert client.get("/features").json()["profile"] == "full"
        assert client.get("/capabilities").json()["stanza_loaded"] is False
        assert client.post("/analyze", json={"text": "A"}).json()["profile"] == "full"
        assert client.post("/analyze/batch", json={"documents": [{"text": "A"}]}).json()["profile"] == "full"
        assert client.post("/analyze/files", files={"files": ("a.txt", b"A")}).json()["profile"] == "full"
        assert client.post("/analyze", json={"text": "A", "profile": "basic"}).json()["profile"] == "basic"


def test_failed_preload(tmp_path, monkeypatch):
    def missing(**options):
        raise ImportError("No model")

    monkeypatch.setattr(manager, "StanzaAnnotator", missing)
    path = config_path(tmp_path, server={"preload": True, "warmup": True})
    with TestClient(create_app(path)) as client:
        assert client.get("/capabilities").json()["startup"]["status"] == "degraded"
        assert client.post("/analyze", json={"text": "A"}).status_code == 200
        assert client.post("/analyze", json={"profile": "full", "text": "A"}).status_code == 503
    path = config_path(tmp_path, server={"preload": True, "default_profile": "full"})
    with pytest.raises(manager.ModelUnavailable), TestClient(create_app(path)):
        pass


def test_cli_cache_uses_language_and_processors(tmp_path):
    class Cache:
        def build_key(self, path, namespace, params):
            assert params["lang"] == "en"
            assert params["processors"] == "tokenize,pos"
            return "hit"

        def load(self, namespace, key):
            return pd.DataFrame({k: ["cached"] for k in (
                "tagged_pos", "tagged_ner", "tagged_morph", "tagged_dep"
            )})

    config = load_config(config_path(tmp_path))
    result = annotate_dataframe_with_stanza(
        pd.DataFrame({"text_norm": ["hi"]}), input_path="dummy",
        cache=Cache(), **config.stanza_options(),
    )
    assert result.tagged_pos.iloc[0] == "cached"


def test_custom_configuration_without_basic_dimensions(tmp_path):
    dimensions = [{"key": "other", "class": "ParagraphCountDimension"}]
    path = config_path(tmp_path, dimensions=dimensions, server={"default_profile": "full"})
    with TestClient(create_app(path)) as client:
        assert client.get("/capabilities").json()["profiles"] == ["full"]
        assert client.get("/features?profile=basic").status_code == 422
    path = config_path(tmp_path, dimensions=dimensions, nlp={"backend": None})
    with TestClient(create_app(path)) as client:
        assert client.post("/analyze", json={"text": "Hi"}).status_code == 200
