# Python API

UMUTextStats is primarily exposed through its command-line interface.

A stable high-level Python API is still being defined. Internal classes can currently be imported, but their paths and signatures may change during development.

---

## Recommended current approach

For reproducible workflows, use the CLI from Python through `subprocess`.

```python
from __future__ import annotations

import subprocess
from pathlib import Path


input_path = Path("dataset.csv")
analysis_path = Path("analysis.jsonl")
features_path = Path("features.csv")

subprocess.run(
    [
        "umutextstats",
        "extract",
        str(input_path),
        "--text-column",
        "text",
        "--output",
        str(analysis_path),
    ],
    check=True,
)

subprocess.run(
    [
        "umutextstats",
        "vectorize",
        str(analysis_path),
        "--output",
        str(features_path),
    ],
    check=True,
)
```

This approach uses the same public interface as shell workflows and avoids depending on internal modules.

---

## Reading the feature matrix

```python
import pandas as pd


features = pd.read_csv("features.csv")

print(features.shape)
print(features.head())
```

---

## Reading structured JSONL

```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator


def read_structured_jsonl(
    path: Path,
) -> tuple[dict, Iterator[dict]]:
    stream = path.open(encoding="utf-8")

    metadata = json.loads(next(stream))

    def documents() -> Iterator[dict]:
        try:
            for line in stream:
                yield json.loads(line)
        finally:
            stream.close()

    return metadata, documents()


metadata, documents = read_structured_jsonl(
    Path("analysis.jsonl")
)

print(metadata["schema_version"])
print(len(metadata["dimensions"]))

for document in documents:
    print(document.get("id"))
```

---

## Inspecting dimension metadata

```python
import json


with open("analysis.jsonl", encoding="utf-8") as stream:
    metadata = json.loads(next(stream))

dimension = (
    "psycholinguistic-processes-negative-general"
)

descriptor = metadata[
    "dimension_metadata"
][dimension]

print(
    json.dumps(
        descriptor,
        ensure_ascii=False,
        indent=2,
    )
)
```

---

## Internal APIs

The repository contains internal modules for:

- configuration loading;
- preprocessing;
- Stanza annotation;
- dimension execution;
- structured extraction;
- evidence aggregation;
- vectorization;
- output formatting.

These modules are useful for development and tests, but they are not yet guaranteed to be stable public APIs.

Code depending directly on internal modules should pin a specific UMUTextStats revision.

---

## Planned high-level API

A future public API may provide a workflow similar to:

```python
from umutextstats import UMUTextStats


analyzer = UMUTextStats.from_config(
    "configs/default.yaml"
)

result = analyzer.extract_dataframe(
    dataframe,
    text_column="text",
)

result.write_jsonl("analysis.jsonl")

features = result.vectorize()
features.to_csv("features.csv", index=False)
```

This example documents the intended direction, not a currently guaranteed interface.

The future API should:

- reuse the same extraction engine as the CLI;
- preserve structured metadata and evidence;
- avoid separate legacy and structured computation paths;
- provide explicit configuration and Stanza resource handling;
- support both iterators and data frames.

---

## Public API stability

Until a stable high-level API is published:

- prefer CLI commands for production workflows;
- treat `src/umutextstats` modules as internal;
- use structured JSONL as the interchange format;
- keep extraction and vectorization as separate reproducible stages.