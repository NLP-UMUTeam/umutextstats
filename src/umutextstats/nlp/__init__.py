from umutextstats.cache import CacheManager
from umutextstats.nlp.stanza_annotator import (
    StanzaAnnotator,
    format_tagged_ner,
    format_tagged_pos,
    format_tagged_morph,
    format_tagged_dep,
)


def annotate_dataframe_with_stanza(
    df,
    input_path: str,
    input_column: str = "text_norm",
    doc_column: str = "stanza_doc",
    pos_column: str = "tagged_pos",
    ner_column: str = "tagged_ner",
    morph_column: str = "tagged_morph",
    dep_column: str = "tagged_dep",
    annotator: StanzaAnnotator | None = None,
    use_cache: bool = True,
    write_cache: bool = True,
    cache: CacheManager | None = None,
    head: int | None = None,
    lang: str = StanzaAnnotator.lang,
    processors: str = StanzaAnnotator.processors,
):
    cache = cache or CacheManager()

    params = {
        "input_column": input_column,
        "pos_column": pos_column,
        "ner_column": ner_column,
        "morph_column": morph_column,
        "dep_column": dep_column,
        "lang": annotator.lang if annotator else lang,
        "processors": annotator.processors if annotator else processors,
        "use_gpu": annotator.use_gpu if annotator else StanzaAnnotator.use_gpu,
        "pos_batch_size": annotator.pos_batch_size if annotator else StanzaAnnotator.pos_batch_size,
        "ner_batch_size": annotator.ner_batch_size if annotator else StanzaAnnotator.ner_batch_size,
        "batch_size_docs": annotator.batch_size_docs if annotator else StanzaAnnotator.batch_size_docs,
        "cache_version": 2,
        "head": head,
    }

    key = None

    if use_cache or write_cache:
        key = cache.build_key(input_path, "stanza", params)

    output_columns = [
        pos_column,
        ner_column,
        morph_column,
        dep_column,
    ]

    if use_cache and key is not None:
        cached = cache.load("stanza", key)
        if cached is not None:
            for column in output_columns:
                df[column] = cached[column]
            return df

    annotator = annotator or StanzaAnnotator(lang=lang, processors=processors)

    df = annotator.annotate_dataframe(
        df,
        input_column=input_column,
        output_column=doc_column,
    )

    df[pos_column] = df[doc_column].apply(format_tagged_pos)
    df[ner_column] = df[doc_column].apply(format_tagged_ner)
    df[morph_column] = df[doc_column].apply(format_tagged_morph)
    df[dep_column] = df[doc_column].apply(format_tagged_dep)

    if doc_column in df.columns:
        df = df.drop(columns=[doc_column])

    if write_cache and key is not None:
        cache.save(df[output_columns], "stanza", key)

    return df