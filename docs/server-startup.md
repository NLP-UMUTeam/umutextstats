# Server startup

Run `umutextstats serve --config path/to/config.yaml` or omit the option to
use the packaged default. Keep the existing dimensions or includes in this
same YAML. Includes resolve relative to the YAML file.

```yaml
language: es
directory_folder: es
nlp:
  backend: stanza
  processors: [tokenize, mwt, pos, lemma, ner, depparse]
server:
  preload: true
  warmup: true
  default_profile: basic
```

The packaged default enables both startup steps. Older files without these
settings use Spanish, the same processors, lazy loading and basic by default.
Restart the process after editing the file. Use one worker per model copy.

- Preload prepares the profiles and constructs Stanza once per process.
- Warmup runs a short Spanish sample through full extraction and discards the
  response. It loads the model even if preload is false. Disable both for lazy
  loading. Extraction still creates per-request dimension instances.
- If Stanza initialization fails, basic stays available when it is the default.
  Full requests retry and return 503 on failure. With full as default the
  requested startup operation fails instead. Other warmup errors stop startup.
- GET /capabilities shows the language, available profiles, NLP options,
  current model status and startup timings in seconds. Warmup time excludes
  any separate preload. Compare the first and later full requests separately.
- A custom YAML with no basic dimensions needs default_profile full when
  using Stanza. With backend null and no basic subset, both profiles use the
  custom tree. Use null only for dimensions that need no Stanza annotations.
- The language and processors also apply to extract and inspect --annotate.
  The extract option --no-stanza overrides YAML. Choosing a language does
  not translate dictionaries, patterns or the warmup sample.
