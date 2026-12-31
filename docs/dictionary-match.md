# WordPerDictionary matching

The optional YAML field `match_on` defaults to `text`. Existing text searches
still support phrases, original dictionary match multiplicity and tagged POS.
See `examples/dictionary-match.yaml` for a standalone comparison.

- `word` tests the individual Stanza word. For example, "del" can match "de".
- `lemma` tests the lemma returned by Stanza. For example, "modernizaron"
  can match the lemma "modernizar". Missing lemmas are skipped.
- Both structured modes test whole words using the existing case-insensitive
  regex or literal dictionary, including NEG exceptions. POS is checked per
  word. Use text mode for expressions spanning several words.
- Matching components with a shared character span contribute one occurrence
  per dimension. Evidence uses the surface text and half-open offsets into
  the Stanza input column. Rates retain the existing document word denominator.
- Missing linguistic_tokens gives an unavailable value in extraction.
  Run inspect with --annotate. Enable the lemma processor for lemma matching
  and the pos processor for POS filters. Results depend on the model analysis.
