<p align="center">
  <img src="docs/umutextstats-logo.png" alt="UMUTextStats logo" width="500"/>
</p>

# UMUTextStats Python

UMUTextStats is a configurable linguistic feature extraction framework for Spanish text.

It computes interpretable lexical, morphosyntactic, stylistic, pragmatic, psycholinguistic, social-media and error-related features from configurable linguistic dimensions.

The project is a Python adaptation and extension of the original UMUTextStats system.

---

## Main features

- CSV and standard-input processing
- YAML and legacy XML configurations
- Text preprocessing and linguistic annotation
- POS tagging, named entity recognition and dependency parsing
- Dictionary-based and pattern-based dimensions
- Readability, lexical and morphosyntactic features
- Ratio and composite dimensions
- Structured evidence for supported dimensions
- Feature inspection and explanation
- Corpus aggregation and positional analysis
- Cached processing and optional profiling

---

## Installation

For local development:

```bash
pip install -e .
```

See [Installation](docs/installation.md) for dependency details, Stanza setup and installation outside the repository.

---

## Quick start

### 1. Extract a structured analysis

```bash
umutextstats extract dataset.csv \
  --text-column text \
  --output analysis.jsonl
```

The output is a structured JSONL file containing:

- dimension metadata;
- document-level values;
- normalization information;
- reference lengths;
- available evidence.

### 2. Create a feature matrix

```bash
umutextstats vectorize analysis.jsonl \
  --output features.csv
```

### 3. Summarize the extracted features

```bash
umutextstats summarize features.csv \
  --output summary.json
```

---

## Processing model

```text
CSV or standard input
        │
        ▼
     extract
        │
        ▼
structured JSONL
        ├── vectorize
        ├── summarize
        ├── aggregate
        └── position
```

The structured JSONL representation is the central exchange format used by the analysis commands.

---

## Example

Given a CSV file:

```csv
id,text
1,Me encanta trabajar con Python.
2,Este resultado es terrible.
```

Extract the linguistic analysis:

```bash
umutextstats extract dataset.csv \
  --text-column text \
  --output analysis.jsonl
```

Create a flat feature matrix:

```bash
umutextstats vectorize analysis.jsonl \
  --output features.csv
```

---

## Inspecting dimensions

Use `inspect` to understand why a dimension matches a text.

```bash
echo "Me encanta #Python y #NLP" \
  | umutextstats inspect digital-addressivity-hashtags -
```

Using a custom configuration:

```bash
umutextstats inspect \
  digital-platform-language-jargon \
  tweet.txt \
  --config configs/social_media.yaml
```

---

## Custom configurations

Use `--config` with `extract` or other configuration-aware commands:

```bash
umutextstats extract dataset.csv \
  --text-column text \
  --config path/to/config.yaml \
  --output analysis.jsonl
```

Both YAML and legacy XML configurations are supported.

---

## Documentation

- [Installation](docs/installation.md)
- [Command-line interface](docs/cli.md)
- [Configuration](docs/configuration.md)
- [Structured JSONL format](docs/structured-jsonl.md)
- [Python API](docs/python-api.md)
- [Cache management](docs/cache.md)
- [Development](docs/development.md)

---

## Development

Run the test suite with:

```bash
pytest
```

UMUTextStats Python is under active development. Interfaces, configuration formats and feature implementations may evolve while the Python version is aligned with and extended beyond the original system.

---

## Citation

```bibtex
@inproceedings{garcia2022umutextstats,
  title={Umutextstats: A linguistic feature extraction tool for spanish},
  author={Garc{\'\i}a-D{\'\i}az, Jos{\'e} Antonio and
          Vivancos-Vicente, Pedro Jos{\'e} and
          Almela, Angela and
          Valencia-Garc{\'\i}a, Rafael},
  booktitle={Proceedings of the thirteenth language resources and evaluation conference},
  pages={6035--6044},
  year={2022}
}
```

---

## Acknowledgements

This work is part of the research project AIInFunds (PDC2021-121112-I00), funded by MCIN/AEI/10.13039/501100011033 and by the European Union NextGenerationEU/PRTR.

It is also part of the research project LaTe4PSP (PID2019-107652RB-I00), funded by MCIN/AEI/10.13039/501100011033.

The project was partially supported by Fundación Séneca, the Regional Agency for Science and Technology of Murcia, through project 20963/PI/18.

José Antonio García-Díaz was supported by Banco Santander and the University of Murcia through the Doctorado Industrial programme.