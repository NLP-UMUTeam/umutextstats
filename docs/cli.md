# Command-line interface

UMUTextStats uses a structured processing workflow:

```text
input text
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

Use the general help command to inspect the available commands:

```bash
umutextstats --help
```

Use command-specific help for the complete list of options:

```bash
umutextstats extract --help
```

---

## `extract`

Extract linguistic dimensions and write a structured JSONL document.

```bash
umutextstats extract dataset.csv \
  --text-column text \
  --output analysis.jsonl
```

Using another text column:

```bash
umutextstats extract dataset.csv \
  --text-column tweet \
  --output analysis.jsonl
```

Using a custom configuration:

```bash
umutextstats extract dataset.csv \
  --config configs/custom.yaml \
  --output analysis.jsonl
```

Evaluate only selected dimension trees:

```bash
umutextstats extract dataset.csv \
  --only 'stylometry|readability' \
  --output analysis.jsonl
```

Disable Stanza:

```bash
umutextstats extract dataset.csv \
  --no-stanza \
  --output analysis.jsonl
```

Disable the cache:

```bash
umutextstats extract dataset.csv \
  --no-cache \
  --output analysis.jsonl
```

Limit the number of input rows:

```bash
umutextstats extract dataset.csv \
  --head 100 \
  --output analysis.jsonl
```

Read CSV data from standard input:

```bash
cat dataset.csv \
  | umutextstats extract - \
      --text-column text \
      --output analysis.jsonl
```

Structured JSONL is the principal output of `extract`.

---

## `vectorize`

Convert structured JSONL into a flat feature matrix.

```bash
umutextstats vectorize analysis.jsonl \
  --output features.csv
```

The resulting CSV normally contains:

- a document identifier;
- one column per flattened dimension;
- optional positional columns.

Add positional features for a dimension:

```bash
umutextstats vectorize analysis.jsonl \
  --position-dimension psycholinguistic-processes-negative-general \
  --position-segments 5 \
  --output features_with_position.csv
```

Use `--position-dimension` multiple times:

```bash
umutextstats vectorize analysis.jsonl \
  --position-dimension psycholinguistic-processes-positive-general \
  --position-dimension psycholinguistic-processes-negative-general \
  --position-segments 5 \
  --output affective_features.csv
```

For each positional dimension, the output contains columns similar to:

```text
<dimension>__position_total
<dimension>__position_share_1
<dimension>__position_share_2
<dimension>__position_share_3
<dimension>__position_share_4
<dimension>__position_share_5
```

---

## `summarize`

Compute descriptive statistics over a feature matrix.

```bash
umutextstats summarize features.csv
```

Write a JSON summary:

```bash
umutextstats summarize features.csv \
  --output summary.json
```

Write long-format CSV:

```bash
umutextstats summarize features.csv \
  --format long \
  --output summary.csv
```

Write nested JSON:

```bash
umutextstats summarize features.csv \
  --format nested \
  --output summary.json
```

Consult the command help for ranking, sparse-feature and filtering options:

```bash
umutextstats summarize --help
```

---

## `aggregate`

Compute grouped feature statistics using a metadata file.

Example metadata:

```csv
id,split,author
1,train,alice
2,test,bob
```

Example feature matrix:

```csv
id,feature_1,feature_2
1,0.4,2
2,0.1,1
```

Aggregate by split:

```bash
umutextstats aggregate \
  features.csv \
  --metadata metadata.csv \
  --group-by split \
  --id-column id \
  --output aggregate_by_split.json
```

Aggregate by author:

```bash
umutextstats aggregate \
  features.csv \
  --metadata metadata.csv \
  --group-by author \
  --id-column id \
  --output aggregate_by_author.json
```

---

## `position`

Aggregate the positional distribution of a dimension from structured JSONL.

```bash
umutextstats position \
  analysis.jsonl \
  psycholinguistic-processes-negative-general
```

Choose the number of segments:

```bash
umutextstats position \
  analysis.jsonl \
  psycholinguistic-processes-negative-general \
  --segments 5
```

Write the result to JSON:

```bash
umutextstats position \
  analysis.jsonl \
  psycholinguistic-processes-negative-general \
  --segments 5 \
  --output negative_position.json
```

Positional analysis requires a dimension with a valid evidence descriptor in `dimension_metadata`.

---

## `inspect`

Explain why one dimension matches a text.

Inspect text from standard input:

```bash
echo "Me encanta #Python y #NLP" \
  | umutextstats inspect digital-addressivity-hashtags -
```

Inspect a text file:

```bash
umutextstats inspect \
  digital-platform-language-jargon \
  tweet.txt
```

Use a custom configuration:

```bash
umutextstats inspect \
  digital-platform-language-jargon \
  tweet.txt \
  --config configs/social_media.yaml
```

---

## `explain`

Display descriptive information about configured dimensions.

```bash
umutextstats explain \
  psycholinguistic-processes-negative-general
```

Use the command help to inspect available filtering and output options:

```bash
umutextstats explain --help
```

---

## `config`

Validate and inspect configuration files.

Validate a configuration:

```bash
umutextstats config validate configs/default.yaml
```

Print the dimension tree:

```bash
umutextstats config tree
```

Limit the depth:

```bash
umutextstats config tree --max-depth 2
```

Use a custom configuration when supported:

```bash
umutextstats config tree \
  --config configs/custom.yaml
```

---

## `cache`

Inspect and clean the local processing cache.

```bash
umutextstats cache info
```

```bash
umutextstats cache list
```

```bash
umutextstats cache prune \
  --older-than-days 30
```

```bash
umutextstats cache clear
```

See [Cache management](cache.md) for more information.

---

## Standard input and UNIX pipes

Commands that accept `-` as input can read from standard input.

Example:

```bash
echo 'text
hola mundo
esto es una prueba' \
  | umutextstats extract - \
      --text-column text \
      --only stylometry \
      --no-stanza \
      --output analysis.jsonl
```

The structured output can then be processed separately:

```bash
umutextstats vectorize analysis.jsonl \
  --output features.csv

umutextstats summarize features.csv \
  --output summary.json
```

Writing explicit intermediate files is recommended for large corpora because it preserves the structured analysis and avoids repeating expensive annotation.