"""One manager per server process. Only model and configuration state is shared."""
import json
import logging
from copy import deepcopy
from functools import lru_cache
from io import StringIO
from threading import Lock
from time import perf_counter

import pandas as pd


from umutextstats.cli.extract import filter_config, filter_dimension_tree
from umutextstats.common import add_common_features
from umutextstats.config import load_config
from umutextstats.config.runtime import Profile
from umutextstats.extraction import ExtractionEngine
from umutextstats.nlp import StanzaAnnotator, annotate_dataframe_with_stanza
from umutextstats.output import write_structured_jsonl_stream
from umutextstats.preprocessing import prepare_stanza_input, preprocess_dataframe

BASIC_KEYS = "stylometry-corpus|document-structure"


@lru_cache(maxsize=2)
def configuration(profile: Profile):
    # filter_config mutates its argument. Load each profile independently.
    config = load_config()
    return filter_config(config, BASIC_KEYS) if profile == "basic" else config


def catalogue(dimensions):
    return [
        dict(key=d.key, description=d.description, implementation=d.class_name,
             children=catalogue(d.children))
        for d in dimensions
    ]


class ModelUnavailable(RuntimeError):
    pass


class PipelineManager:
    def __init__(self, path=None):
        self.annotator = None
        self.lock = Lock()
        self.startup = {}
        self._custom = {}
        if path is not None:
            full = load_config(path)
            self._custom["full"] = full
            # Filtering mutates the tree. Never prune the full configuration.
            basic = deepcopy(full)
            basic.dimensions = filter_dimension_tree(basic.dimensions, set(BASIC_KEYS.split("|")))
            if basic.dimensions:
                self._custom["basic"] = basic
            elif full.nlp.backend is None:
                self._custom["basic"] = full
            elif full.server.default_profile == "basic":
                raise ValueError("No basic dimensions. Set server.default_profile to full.")

    @property
    def profiles(self):
        return [p for p in ("basic", "full") if not self._custom or p in self._custom]

    def config(self, profile):
        if not self._custom:
            return configuration(profile)
        return self._custom[profile]

    def _ensure_model(self):
        config = self.config("full")
        if self.annotator is None and config.nlp.backend == "stanza":
            try:
                self.annotator = StanzaAnnotator(**config.stanza_options())
            except Exception as exc:
                raise ModelUnavailable(
                    f"Cannot initialise Stanza models for {config.language}"
                ) from exc

    def initialize(self, sample):
        logger = logging.getLogger("uvicorn.error")
        config = self.config("full")
        settings = config.server
        self.startup = {"preloaded": False, "warmed_up": False}
        if not (settings.preload or settings.warmup):
            return
        try:
            if settings.preload:
                start = perf_counter()
                for profile in self.profiles:
                    self.config(profile)
                self._ensure_model()
                self.startup["preloaded"] = True
                self.startup["preload_seconds"] = round(perf_counter() - start, 3)
                logger.info("Preload (%s) took %.3fs", config.language, self.startup["preload_seconds"])
            if settings.warmup:
                start = perf_counter()
                # Run exactly the HTTP extraction path. Discard all sample results.
                self.analyze([sample], "full")
                self.startup["warmed_up"] = True
                self.startup["warmup_seconds"] = round(perf_counter() - start, 3)
                logger.info("Full warmup took %.3fs", self.startup["warmup_seconds"])
        except ModelUnavailable:
            if settings.default_profile == "full":
                raise
            self.startup["status"] = "degraded"
            logger.exception("Stanza unavailable. Basic remains available, full will retry.")

    def analyze(self, documents, profile: Profile, *, include_references: bool = False):
        with self.lock:
            texts = [d.text for d in documents]
            frame = pd.DataFrame({"text_raw": texts, "text": texts})
            frame = preprocess_dataframe(frame, show_progress=False)
            config = self.config(profile)
            use_stanza = profile == "full" and config.nlp.backend == "stanza"
            if use_stanza:
                self._ensure_model()
                # A shared filename cache key would mix unrelated HTTP requests.
                frame = annotate_dataframe_with_stanza(
                    prepare_stanza_input(frame, config.nlp.input_column),
                    input_column=config.nlp.input_column,
                    input_path="-", annotator=self.annotator,
                    use_cache=False, write_cache=False,
                )
            frame = add_common_features(frame)
            engine = ExtractionEngine(config=config, show_progress=False)
            stream = StringIO()
            write_structured_jsonl_stream(engine.compute(frame), stream)
            stream.seek(0)
            metadata = json.loads(next(stream))
            records = [
                dict(json.loads(line), id=doc.id if doc.id is not None else i,
                     text=doc.text, metadata=doc.metadata)
                for i, (doc, line) in enumerate(zip(documents, stream, strict=True))
            ]
            if include_references:
                # Evidence descriptors determine the sources, never client-supplied keys.
                # text_raw already travels in record["text"].
                for i, record in enumerate(records):
                    record["references"] = {
                        source: frame[source].iat[i]
                        for source in record.get("reference_lengths", {})
                        if source != "text_raw"
                    }
                    if use_stanza and config.nlp.input_column == "text_clean":
                        record["references"]["text_clean"] = frame["text_clean"].iat[i]
            return {"profile": profile, "metadata": metadata, "documents": records}
