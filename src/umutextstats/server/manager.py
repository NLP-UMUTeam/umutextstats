"""One manager per server process. Only model and configuration state is shared."""
import json
from functools import lru_cache
from io import StringIO
from threading import Lock
from typing import Literal

import pandas as pd

from umutextstats.cli.extract import filter_config
from umutextstats.common import add_common_features
from umutextstats.config import load_config
from umutextstats.extraction import ExtractionEngine
from umutextstats.nlp import StanzaAnnotator, annotate_dataframe_with_stanza
from umutextstats.output import write_structured_jsonl_stream
from umutextstats.preprocessing import preprocess_dataframe

Profile = Literal["basic", "full"]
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
    def __init__(self):
        self.annotator = None
        self.lock = Lock()

    def analyze(self, documents, profile: Profile, *, include_references: bool = False):
        with self.lock:
            texts = [d.text for d in documents]
            frame = pd.DataFrame({"text_raw": texts, "text": texts})
            frame = preprocess_dataframe(frame, show_progress=False)
            if profile == "full":
                if self.annotator is None:
                    try:
                        self.annotator = StanzaAnnotator()
                    except Exception as exc:
                        raise ModelUnavailable("Cannot initialise Spanish Stanza models") from exc
                # A shared filename cache key would mix unrelated HTTP requests.
                frame = annotate_dataframe_with_stanza(
                    frame, input_path="-", annotator=self.annotator,
                    use_cache=False, write_cache=False,
                )
            frame = add_common_features(frame)
            engine = ExtractionEngine(config=configuration(profile), show_progress=False)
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
            return {"profile": profile, "metadata": metadata, "documents": records}
