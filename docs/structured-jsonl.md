# Structured JSONL format

Structured JSONL is the central exchange format produced by `extract`.

It preserves more information than a flat feature matrix, including:

- schema metadata;
- configured dimensions;
- dimension descriptors;
- document-level measurements;
- normalization information;
- reference lengths;
- evidence occurrences.

---

## File structure

A structured JSONL file contains:

1. one metadata record;
2. one record per document.

Example:

```json
{"_type":"metadata","schema_version":"1.1","dimensions":["words","readability"],"dimension_metadata":{}}
{"_type":"document","id":"1","dimensions":{"words":{"value":12}}}
{"_type":"document","id":"2","dimensions":{"words":{"value":18}}}
```

Each JSON object occupies one line.

---

## Metadata record

The first line has:

```json
{
  "_type": "metadata",
  "schema_version": "1.1",
  "dimensions": [
    "stylometry-words",
    "psycholinguistic-processes-negative-general"
  ],
  "dimension_metadata": {
    "psycholinguistic-processes-negative-general": {
      "kind": "atomic",
      "class_name": "WordPerDictionary",
      "description": "Percentage of words related with negative feelings",
      "dictionary": "negative",
      "percentage": true,
      "measure": "rate",
      "normalization_unit": "words",
      "scale": 100.0,
      "evidence": {
        "kind": "text_span",
        "source": "text_norm",
        "unit": "characters"
      }
    }
  }
}
```

### `_type`

Identifies the record as metadata:

```json
"_type": "metadata"
```

### `schema_version`

Identifies the structured format version:

```json
"schema_version": "1.1"
```

Consumers should validate the version before processing the remaining records.

### `dimensions`

Ordered list of dimension keys included in the extraction.

### `dimension_metadata`

Mapping from dimension keys to their descriptors.

Descriptors can include:

- implementation class;
- description;
- measure type;
- normalization unit;
- scale;
- dimension-specific parameters;
- evidence descriptor.

---

## Evidence descriptor

A dimension that preserves positional evidence can declare:

```json
{
  "kind": "text_span",
  "source": "text_norm",
  "unit": "characters"
}
```

The fields mean:

- `kind`: representation of the evidence;
- `source`: document field against which positions are measured;
- `unit`: positional unit.

A `text_span` descriptor indicates that occurrences contain character offsets over the specified source.

Commands such as `position` and positional `vectorize` require a valid evidence descriptor.

---

## Document records

Each remaining line represents one document.

A simplified record:

```json
{
  "_type": "document",
  "id": "document-1",
  "dimensions": {
    "psycholinguistic-processes-negative-general": {
      "value": 2.5,
      "evidence": [
        {
          "start": 15,
          "end": 23,
          "text": "terrible"
        }
      ]
    }
  }
}
```

The exact fields depend on the dimension type.

A dimension result may contain:

- `value`;
- numerator;
- denominator;
- normalization data;
- evidence;
- component values;
- unavailable or null state.

---

## Reference lengths

Positional evidence is interpreted relative to the source text length.

A document can therefore preserve reference lengths such as:

```json
{
  "reference_lengths": {
    "text_norm": {
      "characters": 428
    }
  }
}
```

This allows an occurrence such as:

```json
{
  "start": 214,
  "end": 222
}
```

to be assigned consistently to a relative segment.

---

## Positional segmentation

With five segments, the source is divided into five equal relative intervals.

For a dimension with four occurrences, a vector could be:

```text
segment counts:  1, 0, 2, 1, 0
shares:          0.25, 0.00, 0.50, 0.25, 0.00
total:           4
```

The flattened columns are:

```text
<dimension>__position_total
<dimension>__position_share_1
<dimension>__position_share_2
<dimension>__position_share_3
<dimension>__position_share_4
<dimension>__position_share_5
```

Documents with no occurrences receive:

```text
total:  0
shares: 0, 0, 0, 0, 0
```

---

## Creating structured JSONL

```bash
umutextstats extract dataset.csv \
  --text-column text \
  --output analysis.jsonl
```

Inspect the metadata line:

```bash
python - <<'PY'
import json

with open("analysis.jsonl", encoding="utf-8") as stream:
    metadata = json.loads(next(stream))

print(json.dumps(metadata, ensure_ascii=False, indent=2))
PY
```

---

## Creating a flat matrix

```bash
umutextstats vectorize analysis.jsonl \
  --output features.csv
```

The flat matrix is suitable for:

- exploratory analysis;
- classical machine learning;
- feature selection;
- statistical modelling.

Structured JSONL should be retained when evidence, hierarchy or positional information may be needed later.

---

## Compatibility

Readers should:

1. verify `_type == "metadata"` on the first line;
2. check `schema_version`;
3. treat unknown metadata fields as extensible;
4. distinguish missing dimensions from dimensions with null values;
5. require `dimension_metadata` for evidence-dependent operations.

A schema version may remain readable by the global vectorizer while lacking the metadata required for positional analysis.