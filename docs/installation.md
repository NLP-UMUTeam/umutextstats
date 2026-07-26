# Installation

This document describes how to install UMUTextStats for development and local use.

## Requirements

- Python 3.10 or later
- `pip`
- A virtual environment is recommended

Some linguistic dimensions require Stanza and its language models.

---

## Development installation

Clone or enter the repository:

```bash
cd /path/to/umutextstats-python
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the project in editable mode:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

An editable installation loads the source code directly from the repository. Changes to the Python files are therefore available without reinstalling the package.

Verify the installation:

```bash
umutextstats --help
```

You can also verify the imported source location:

```bash
python - <<'PY'
from umutextstats.cli import main

print(main.__file__)
PY
```

The resulting path should point to the current repository.

---

## Installing optional Stanza support

UMUTextStats can use Stanza for:

- POS tagging;
- named entity recognition;
- dependency parsing;
- other morphosyntactic annotations.

When Stanza is defined as an optional project dependency, install it with:

```bash
python -m pip install -e ".[stanza]"
```

Until the optional dependency is available in the package configuration, it can be installed directly:

```bash
python -m pip install stanza
```

Verify the installation:

```bash
python - <<'PY'
import stanza

print(stanza.__version__)
PY
```

---

## Downloading Stanza models

Download the required Spanish resources:

```bash
python - <<'PY'
import stanza

stanza.download("es")
PY
```

Stanza normally stores its models in:

```text
~/stanza_resources
```

The exact location can depend on the local Stanza configuration.

---

## Custom Stanza resource directory

Stanza supports storing models in a custom directory:

```bash
python - <<'PY'
import stanza

stanza.download(
    "es",
    dir="/data/models/stanza",
)
PY
```

UMUTextStats should pass the same directory when creating the Stanza pipeline.

The planned command-line option is:

```bash
umutextstats extract dataset.csv \
  --stanza-resources-dir /data/models/stanza \
  --output analysis.jsonl
```

It should also be possible to configure the directory through:

```bash
export STANZA_RESOURCES_DIR=/data/models/stanza
```

The expected precedence is:

1. `--stanza-resources-dir`;
2. `STANZA_RESOURCES_DIR`;
3. project configuration;
4. Stanza default directory.

---

## Running without Stanza

For feature families that do not require linguistic annotation:

```bash
umutextstats extract dataset.csv \
  --no-stanza \
  --output analysis.jsonl
```

Dimensions that depend on Stanza annotations may be unavailable or produce no value when Stanza is disabled.

---

## Using UMUTextStats from the repository

The preferred method is an editable installation:

```bash
python -m pip install -e .
```

For temporary development execution, the source directory can also be added to `PYTHONPATH`:

```bash
cd /path/to/umutextstats-python

export PYTHONPATH="$PWD/src"

python -m umutextstats.cli.main --help
```

Editable installation is usually more convenient because it also installs the `umutextstats` executable.

---

## Installing in another project

From another directory, install the local repository using its absolute path:

```bash
python -m pip install -e /home/user/umutextstats-python
```

Verify the editable location:

```bash
python -m pip show umutextstats
```

The output should contain an editable project location pointing to the repository.

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'stanza'`

Install Stanza:

```bash
python -m pip install stanza
```

Or execute extraction without Stanza:

```bash
umutextstats extract dataset.csv \
  --no-stanza \
  --output analysis.jsonl
```

### Stanza cannot find its language models

Check the resource directory:

```bash
find ~/stanza_resources -maxdepth 2 -type d
```

For a custom location:

```bash
find /data/models/stanza -maxdepth 2 -type d
```

Make sure that the same directory is used both when downloading and loading the models.

### The command loads a different installation

Check the executable:

```bash
which umutextstats
```

Check the imported module:

```bash
python - <<'PY'
from umutextstats.cli import main

print(main.__file__)
PY
```

Reinstall the intended repository:

```bash
python -m pip uninstall -y umutextstats
python -m pip install -e /path/to/umutextstats-python
```