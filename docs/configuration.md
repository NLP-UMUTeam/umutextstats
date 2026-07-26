# Configuration

UMUTextStats uses hierarchical configuration files to define linguistic dimensions and their extraction parameters.

Supported formats include:

- YAML;
- legacy XML.

---

## Default configuration

When `--config` is omitted, UMUTextStats loads its default configuration.

```bash
umutextstats extract dataset.csv \
  --output analysis.jsonl
```

The default configuration distributed with the package should be loaded through package resources rather than a path relative to the current working directory.

This allows the application to run from any directory.

---

## Custom configuration

Use an explicit path:

```bash
umutextstats extract dataset.csv \
  --config /absolute/path/custom.yaml \
  --output analysis.jsonl
```

Relative paths are interpreted from the current working directory when resolving the configuration file itself:

```bash
umutextstats extract dataset.csv \
  --config configs/custom.yaml \
  --output analysis.jsonl
```

Both YAML and XML files are accepted when supported by the configuration loader.

---

## Configuration search directory

A future configuration search mechanism may support:

```bash
export UMUTEXTSTATS_CONFIG_DIR=/home/user/umutextstats-configs
```

This would allow:

```bash
umutextstats extract dataset.csv \
  --config custom.yaml \
  --output analysis.jsonl
```

The proposed lookup order is:

1. exact path supplied with `--config`;
2. `UMUTEXTSTATS_CONFIG_DIR`;
3. packaged configuration resources.

An explicit path should always take precedence.

---

## Paths inside configuration files

Paths to dictionaries and related resources should be resolved relative to the configuration file, not relative to the shell working directory.

Example structure:

```text
project-config/
├── custom.yaml
├── dictionaries/
│   ├── positive.txt
│   └── negative.txt
└── patterns/
    └── social_media.txt
```

Example YAML fragment:

```yaml
dimensions:
  - key: negative-language
    class: WordPerDictionary
    dictionary: dictionaries/negative.txt
```

When loading:

```text
/project-config/custom.yaml
```

the dictionary path should resolve to:

```text
/project-config/dictionaries/negative.txt
```

This keeps configurations portable as a directory containing:

- the configuration file;
- dictionaries;
- patterns;
- other resources.

---

## Configuration hierarchy

Configurations define dimension trees.

A simplified example:

```yaml
dimensions:
  - key: psycholinguistic-processes
    description: Psycholinguistic dimensions
    children:
      - key: psycholinguistic-processes-negative-general
        class: WordPerDictionary
        dictionary: negative
        percentage: true
```

A dimension may contain:

- `key`;
- `description`;
- implementation class;
- parameters;
- child dimensions;
- evidence information;
- normalization settings.

The exact parameters depend on the dimension class.

---

## Selecting dimension subtrees

Use `--only` to extract selected dimension families:

```bash
umutextstats extract dataset.csv \
  --only stylometry \
  --output analysis.jsonl
```

Combine multiple trees with `|`:

```bash
umutextstats extract dataset.csv \
  --only 'stylometry|errors|register' \
  --output analysis.jsonl
```

When a parent dimension is selected, its descendants are retained.

When a descendant is selected, the required hierarchy is preserved.

---

## Configuration validation

Validate a file:

```bash
umutextstats config validate configs/custom.yaml
```

Validation may detect:

- duplicated keys;
- unknown dimension classes;
- invalid composite strategies;
- invalid ratio definitions;
- missing required parameters;
- unresolved resources.

Example:

```text
[error] stylometry-words: Duplicated dimension key.
[error] readability: Unknown class: UnknownDimension
```

---

## Inspecting the dimension tree

Print the configured hierarchy:

```bash
umutextstats config tree
```

Limit its depth:

```bash
umutextstats config tree --max-depth 2
```

Example:

```text
└── morphosyntax
    ├── morphosyntax-gender
    │   ├── morphosyntax-gender-feminine
    │   └── morphosyntax-gender-masculine
    └── morphosyntax-number
```

---

## Configuration portability

For portable experiments:

1. keep the configuration and its local resources together;
2. use relative paths inside the configuration;
3. pass the configuration using an absolute path;
4. avoid paths tied to a specific server or user account.

Recommended structure:

```text
experiment/
├── config/
│   ├── experiment.yaml
│   ├── dictionaries/
│   └── patterns/
├── data/
└── results/
```

Example:

```bash
umutextstats extract data/dataset.csv \
  --config "$PWD/config/experiment.yaml" \
  --output results/analysis.jsonl
```