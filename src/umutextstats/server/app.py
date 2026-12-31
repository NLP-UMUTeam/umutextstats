import logging
from importlib.util import find_spec

from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import JsonValue, ValidationError
from umutextstats.server.uploads import FORMATS, MAX_BYTES, read_files
from pydantic import BaseModel, ConfigDict, Field, field_validator

from umutextstats.output.structured_jsonl import SCHEMA_VERSION
from umutextstats.server.manager import (
    ModelUnavailable, PipelineManager, Profile, catalogue, configuration,
)

app = FastAPI(title="UMUTextStats", version="0.1.0")
manager = PipelineManager()
MAX_TEXT = 20_000
MAX_DOCS = 50
MAX_TOTAL = 100_000


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str | int | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    text: str = Field(min_length=1, max_length=MAX_TEXT)

    @field_validator("id", mode="before")
    @classmethod
    def validate_id(cls, value):
        if value is not None and type(value) not in (str, int):
            raise ValueError("Expected a string or integer ID")
        return value

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):
        if not value.strip():
            raise ValueError("Text cannot be blank")
        return value


class Analyze(Document):
    profile: Profile = "basic"
    include_references: bool = False


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    documents: list[Document] = Field(min_length=1, max_length=MAX_DOCS)
    profile: Profile = "basic"
    include_references: bool = False


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/capabilities")
def capabilities():
    return {
        "language": "es", "schema_version": SCHEMA_VERSION,
        "default_profile": "basic", "profiles": ["basic", "full"],
        "include_references": {"supported": True, "default": False},
        "stanza_installed": find_spec("stanza") is not None,
        "stanza_loaded": manager.annotator is not None,
        "uploads": {"formats": FORMATS, "txt_modes": ["file", "line"],
                    "max_bytes": MAX_BYTES, "encoding": "utf-8"},
        "limits": {"documents": MAX_DOCS, "characters_per_document": MAX_TEXT,
                   "total_characters": MAX_TOTAL},
    }


@app.get("/features")
def features(profile: Profile = "basic"):
    return {"profile": profile, "dimensions": catalogue(configuration(profile).dimensions)}


def extract(documents, profile, include_references):
    if sum(len(d.text) for d in documents) > MAX_TOTAL:
        raise HTTPException(413, "Too many characters in batch")
    try:
        return manager.analyze(documents, profile, include_references=include_references)
    except ModelUnavailable as exc:
        logging.getLogger(__name__).exception("Stanza initialization failed")
        raise HTTPException(503, str(exc)) from exc


@app.post("/analyze")
def analyze(request: Analyze):
    return extract([request], request.profile, request.include_references)


@app.post("/analyze/batch")
def batch(request: Batch):
    return extract(request.documents, request.profile, request.include_references)


@app.post("/analyze/files")
def upload(
    files: list[UploadFile] = File(...),
    profile: Profile = Form("basic"),
    include_references: bool = Form(False),
    txt_mode: Literal["file", "line"] = Form("file"),
    text_key: str = Form("text"),
    id_key: str = Form("id"),
    csv_separator: str = Form(","),
):
    items, sources = read_files(
        files, txt_mode=txt_mode, text_key=text_key, id_key=id_key,
        separator=csv_separator, limit=MAX_DOCS,
    )
    documents = []
    for where, data in items:
        try:
            documents.append(Document.model_validate(data))
        except ValidationError as exc:
            error = exc.errors()[0]
            detail = f"{where}: {error['loc'][0]}: {error['msg']}"
            raise HTTPException(422, detail) from exc
    result = extract(documents, profile, include_references)
    for record, source in zip(result["documents"], sources, strict=True):
        record["source"] = source
    return result
