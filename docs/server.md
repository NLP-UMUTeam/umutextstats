# UMUTextStats HTTP API

Use an editable installation in the project virtual environment.

```bash
python -m pip install -e '.[server,server-test]'
python -m pytest -q
umutextstats serve --host 127.0.0.1 --port 8020
```

Open /docs for interactive requests. The server binds to loopback by default and has no authentication. Run a single worker to keep a single Stanza instance. Extraction is serialized. Use a protected reverse proxy with request size limits before external deployment.

GET /health checks liveness. GET /capabilities reports limits, language and Stanza status. GET /features?profile=basic lists the configured tree, including group nodes. The dimensions actually computed appear in metadata.dimensions.

```bash
curl -sS http://127.0.0.1:8020/analyze -H 'Content-Type: application/json' -d '{"text":"Hola mundo.","id":"a","profile":"basic"}'
curl -sS http://127.0.0.1:8020/analyze/batch -H 'Content-Type: application/json' -d '{"documents":[{"id":"a","text":"Hola."},{"id":"b","text":"Buenos días."}]}'
```

Both return profile, metadata and an ordered documents array with text, id (zero-based position if omitted), dimensions and reference lengths when available. The metadata and document data come from the structured JSONL writer. No files are uploaded. Input limits are 50 documents, 20000 characters each and 100000 characters in total.

Default basic uses the same dimensions as extract --no-stanza --only 'stylometry-corpus|document-structure'. Full uses the default Spanish configuration. It requires the NLP dependencies and resources used by the CLI. Configure these in the same environment and working directory. First use may download resources according to the existing loaders. Stanza initialization failures return 503. Text processing skips the CLI file cache. This does not disable model caches.

## Corpus uploads

POST /analyze/files accepts multipart form data. Repeat files for each UTF-8 TXT, CSV or JSONL input. The default profile is basic. Use txt_mode=file (default) or line (skip blank lines), text_key=text, id_key=id and csv_separator=, (also semicolon, tab or pipe). Limits apply to the combined corpus. File contents may total 5 MiB after multipart parsing. Configure a separate HTTP body limit at the proxy.

    curl -sS http://127.0.0.1:8020/analyze/files -F files=@articles.csv -F files=@lines.txt -F txt_mode=line -F profile=basic

All analysis endpoints accept document metadata as a JSON object and return it per document. Uploads keep extra fields in metadata. JSONL can also supply nested metadata if keys do not collide. CSV values stay strings. Missing IDs default to the zero-based corpus position. IDs can repeat. Use array position for navigation. Each upload record includes source.file, source.file_index and source.line (one-based, final physical line for CSV records). Invalid inputs reject the entire batch before analysis.

## Optional evidence references

Pass the boolean include_references at the root of /analyze or /analyze/batch JSON,
or as a multipart field in /analyze/files. It defaults to false. Check
GET /capabilities for include_references.supported before requesting this option.

    curl -sS http://127.0.0.1:8020/analyze -H 'Content-Type: application/json' -d '{"text":"¡Hola, María! 😊","profile":"full","include_references":true}'

When enabled, documents[i].references contains the exact strings used by the
extractor for sources in reference_lengths except text_raw, which is already
available as documents[i].text. The keys depend on the profile and dimensions.
Read the source and unit from metadata.dimension_metadata[key].evidence.
For character offsets, use zero-based Unicode code points and an exclusive end
(Array.from(reference).slice(start, end).join('') in JavaScript). Some extractors
apply additional transformations such as accent removal. Tagged offsets index
the tagged string, not the original text. Do not infer word alignment from
substring search. The option increases response size and includes linguistic
annotations; request it only where needed.
