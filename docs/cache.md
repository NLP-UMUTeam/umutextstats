# Cache management

UMUTextStats includes a local cache to avoid repeating expensive processing stages.

Cached stages may include:

- preprocessing;
- Stanza annotations;
- common linguistic annotations;
- other reusable intermediate computations.

---

## Cache behavior

The extraction command can read and write cached results when processing a file.

```bash
umutextstats extract dataset.csv \
  --output analysis.jsonl
```

Disable all cache access:

```bash
umutextstats extract dataset.csv \
  --no-cache \
  --output analysis.jsonl
```

Choose another cache directory:

```bash
umutextstats extract dataset.csv \
  --cache-dir /data/cache/umutextstats \
  --output analysis.jsonl
```

---

## Cache policy for partial runs

Full file extraction can read and write cache entries.

A partial execution may read reusable cached stages but should not overwrite a complete cache entry.

Examples of partial executions:

```bash
umutextstats extract dataset.csv \
  --head 100 \
  --output sample.jsonl
```

```bash
umutextstats extract dataset.csv \
  --only stylometry \
  --output stylometry.jsonl
```

The intended policy is:

| Execution | Read cache | Write cache |
|---|---:|---:|
| Full file | Yes | Yes |
| `--head` | Yes | No |
| `--only` | Yes | No |
| Standard input | No | No |
| `--no-cache` | No | No |

Standard input is not cached because it has no stable input file identity.

---

## Show cache information

```bash
umutextstats cache info
```

Example:

```text
Cache dir: .cache
Exists: True
Files: 182
Size: 4.2 GB
```

Use a custom directory:

```bash
umutextstats cache info \
  --cache-dir /data/cache/umutextstats
```

---

## List cache entries

```bash
umutextstats cache list
```

Limit the number of displayed entries:

```bash
umutextstats cache list --limit 100
```

Example:

```text
2026-07-20 11:30:42      12.4 MB  stanza/abc123.pkl
2026-07-20 11:28:01      84.1 MB  preprocessing/def456.parquet
```

---

## Prune old entries

Delete entries older than a number of days:

```bash
umutextstats cache prune \
  --older-than-days 30
```

Skip confirmation:

```bash
umutextstats cache prune \
  --older-than-days 30 \
  --yes
```

---

## Clear the cache

```bash
umutextstats cache clear
```

Skip confirmation:

```bash
umutextstats cache clear --yes
```

Use a custom directory:

```bash
umutextstats cache clear \
  --cache-dir /data/cache/umutextstats \
  --yes
```

---

## Cache invalidation

Cache keys should include the parameters that affect a processing stage.

Examples include:

- input file identity;
- input content;
- text column;
- preprocessing parameters;
- Stanza language;
- Stanza processors;
- Stanza resource directory;
- GPU or CPU configuration;
- batch size;
- relevant implementation version.

Changing one of these values should create a different cache entry rather than reuse incompatible results.

---

## Safe cleanup

The cache contains derived artifacts.

Deleting it does not remove:

- source datasets;
- configurations;
- structured JSONL outputs;
- feature matrices;
- experiment results.

The deleted artifacts will be recomputed during later executions.