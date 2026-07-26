# Development

This document contains notes for contributors and local development.

---

## Local environment

Create and activate a virtual environment:

```bash
cd /path/to/umutextstats-python

python3 -m venv .venv
source .venv/bin/activate
```

Install the repository in editable mode:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

Install development dependencies when provided:

```bash
python -m pip install -e ".[dev]"
```

Install Stanza support when provided:

```bash
python -m pip install -e ".[stanza]"
```

---

## Verify the loaded source

```bash
python - <<'PY'
from umutextstats.cli import main

print(main.__file__)
PY
```

It should point to:

```text
/path/to/umutextstats-python/src/umutextstats/cli/main.py
```

---

## Run the CLI

```bash
umutextstats --help
```

Direct module execution is also possible:

```bash
python -m umutextstats.cli.main --help
```

---

## Run tests

Run the complete suite:

```bash
pytest
```

Run one file:

```bash
pytest tests/test_structured_jsonl.py
```

Run one test:

```bash
pytest \
  tests/test_structured_jsonl.py::test_name
```

Stop after the first failure:

```bash
pytest -x
```

Show local variables in failures:

```bash
pytest -l
```

---

## Principal workflow

The main processing architecture is:

```text
input
  │
  ▼
preprocessing and annotation
  │
  ▼
structured extraction
  │
  ▼
structured JSONL
  ├── vectorization
  ├── aggregation
  ├── summarization
  └── positional analysis
```

Structured extraction should be the single source of truth.

New commands should not create an independent feature-computation path that can diverge from `extract`.

---

## Command organization

CLI commands are registered through `CommandSpec`.

Typical structure:

```text
src/umutextstats/cli/
├── main.py
├── command.py
├── extract.py
├── vectorize.py
├── summarize.py
├── aggregate.py
├── position.py
├── inspect.py
├── explain.py
├── config.py
└── cache.py
```

Each command module should expose a command specification containing:

- command name;
- help text;
- argument registration;
- execution function.

---

## Removing legacy commands

When removing a command:

1. delete its command module;
2. remove its import from `cli/main.py`;
3. remove it from the command registry;
4. move any still-used helpers to their actual owner;
5. update affected tests;
6. search for references in source and documentation.

Example search:

```bash
grep -RIn \
  "cli\.analyze\|ANALYZE_COMMAND\|run_analyze" \
  src tests docs README.md
```

Helpers used only by `extract` should normally live in `cli/extract.py` rather than in a generic shared module.

---

## Structured JSONL tests

Changes to the extraction format should test:

- metadata record type;
- schema version;
- dimension list;
- `dimension_metadata`;
- document records;
- null values;
- reference lengths;
- evidence serialization;
- backward compatibility where required.

A schema declaring version `1.1` should not silently omit required metadata expected by evidence-aware consumers.

---

## Equivalence tests

Dimensions that support multiple execution methods should preserve equivalent behavior across:

- scalar computation;
- vectorized computation;
- inspection;
- evidence extraction.

Tests should cover edge cases such as:

- missing values;
- empty documents;
- zero denominators;
- fallback values;
- scaling;
- regular-expression disabling;
- POS-aware matching.

---

## Configuration paths

Configuration resources must not depend on the current working directory.

A resource path inside a custom configuration should resolve relative to the configuration file.

Packaged defaults should use `importlib.resources` or an equivalent package-resource mechanism.

Avoid code such as:

```python
Path("configs/default.yaml")
```

when locating package defaults.

---

## Optional dependencies

Heavy integrations such as Stanza should provide:

- a documented optional dependency;
- a clear error when unavailable;
- a command-line alternative such as `--no-stanza`;
- explicit resource-directory support.

Recommended error style:

```text
Stanza support is not installed.

Install it with:
    pip install "umutextstats[stanza]"

Or disable Stanza with:
    --no-stanza
```

---

## Profiling

Extraction can optionally write profiling information when supported:

```bash
umutextstats extract dataset.csv \
  --output analysis.jsonl \
  --stats stats.csv
```

Profiling should distinguish major stages such as:

- configuration loading;
- input reading;
- preprocessing;
- Stanza annotation;
- common features;
- dimension extraction;
- output serialization.

---

## Code quality principles

Prefer:

- one source of truth for feature computation;
- typed helper functions;
- explicit error messages;
- deterministic outputs;
- resource paths independent of the working directory;
- small CLI modules;
- tests for both success and failure cases.

Avoid:

- duplicated extraction engines;
- implicit global paths;
- silent dependency failures;
- schema versions that do not match emitted fields;
- deriving evidence descriptors heuristically in downstream consumers.