# src/umutextstats/preprocessing/__init__.py

from tqdm.auto import tqdm

from umutextstats.preprocessing.normalizer import TextNormalizer, default_normalizer


def preprocess_dataframe(
    df,
    input_column: str = "text_raw",
    output_column: str = "text_norm",
    normalizer: TextNormalizer | None = None,
    show_progress: bool = True,
):
    if input_column not in df.columns:
        raise ValueError(f"Input column '{input_column}' not found in dataframe")

    # Lazy enough: normalizer only created when this function is actually computing.
    normalizer = normalizer or default_normalizer()

    if show_progress:
        tqdm.pandas(desc="Preprocessing")
        df[output_column] = df[input_column].progress_apply(normalizer.normalize)
    else:
        df[output_column] = df[input_column].apply(normalizer.normalize)

    return df


def prepare_stanza_input(df, input_column: str):
    """Build only the requested representation, never trust an imported text_clean."""
    if input_column == "text_clean":
        return preprocess_dataframe(
            df,
            input_column="text_raw",
            output_column="text_clean",
            normalizer=default_normalizer(preserve_case=True),
            show_progress=False,
        )
    if input_column not in ("text_raw", "text_norm"):
        raise ValueError(f"Unknown Stanza input column: {input_column}")
    return df


def stanza_inspection_text(text: str, input_column: str) -> str:
    """Apply the same normalization to a single file as to a corpus document."""
    if input_column == "text_raw":
        return text
    return default_normalizer(preserve_case=input_column == "text_clean").normalize(text)
