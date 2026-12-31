import logging
from contextlib import asynccontextmanager
from importlib.util import find_spec

from typing import Literal

from fastapi import APIRouter, Request, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import JsonValue, ValidationError
from umutextstats.server.uploads import FORMATS, MAX_BYTES, read_files
from pydantic import BaseModel, ConfigDict, Field, field_validator

from umutextstats.output.structured_jsonl import SCHEMA_VERSION
from umutextstats.server.manager import (
    ModelUnavailable, PipelineManager, Profile, catalogue,
)

router = APIRouter()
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
    profile: Profile | None = None
    include_references: bool = False


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    documents: list[Document] = Field(min_length=1, max_length=MAX_DOCS)
    profile: Profile | None = None
    include_references: bool = False


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/capabilities")
def capabilities(http: Request):
    manager = http.app.state.pipeline
    config = manager.config("full")
    return {
        "language": config.language, "schema_version": SCHEMA_VERSION,
        "default_profile": config.server.default_profile, "profiles": manager.profiles,
        "include_references": {"supported": True, "default": False},
        "nlp": config.nlp.model_dump(),
        "startup": manager.startup,
        "stanza_installed": find_spec("stanza") is not None,
        "stanza_loaded": manager.annotator is not None,
        "uploads": {"formats": FORMATS, "txt_modes": ["file", "line"],
                    "max_bytes": MAX_BYTES, "encoding": "utf-8"},
        "limits": {"documents": MAX_DOCS, "characters_per_document": MAX_TEXT,
                   "total_characters": MAX_TOTAL},
    }


def resolve_profile(manager, profile):
    selected = profile or manager.config("full").server.default_profile
    if selected not in manager.profiles:
        raise HTTPException(422, f"Unavailable profile: {selected}")
    return selected


@router.get("/features")
def features(http: Request, profile: Profile | None = None):
    manager = http.app.state.pipeline
    profile = resolve_profile(manager, profile)
    return {"profile": profile, "dimensions": catalogue(manager.config(profile).dimensions)}


def extract(http, documents, profile, include_references):
    manager = http.app.state.pipeline
    profile = resolve_profile(manager, profile)
    if sum(len(d.text) for d in documents) > MAX_TOTAL:
        raise HTTPException(413, "Too many characters in batch")
    try:
        return manager.analyze(documents, profile, include_references=include_references)
    except ModelUnavailable as exc:
        logging.getLogger(__name__).exception("Stanza initialization failed")
        raise HTTPException(503, str(exc)) from exc


@router.post("/analyze")
def analyze(http: Request, request: Analyze):
    return extract(http, [request], request.profile, request.include_references)


@router.post("/analyze/batch")
def batch(http: Request, request: Batch):
    return extract(http, request.documents, request.profile, request.include_references)


@router.post("/analyze/files")
def upload(
    http: Request,
    files: list[UploadFile] = File(...),
    profile: Profile | None = Form(None),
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
    result = extract(http, documents, profile, include_references)
    for record, source in zip(result["documents"], sources, strict=True):
        record["source"] = source
    return result


@asynccontextmanager
async def lifespan(application: FastAPI):
    pipeline = application.state.pipeline
    sample = Document(text="La Universidad de Murcia presentó ayer sus resultados.")
    pipeline.initialize(sample)
    yield


def create_app(config_path=None):
    application = FastAPI(title="UMUTextStats", version="0.1.0", lifespan=lifespan)
    application.state.pipeline = PipelineManager(config_path)
    application.include_router(router)
    return application


app = create_app()
manager = app.state.pipeline
