from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console

from umutextstats.cli.command import CommandSpec
from umutextstats.config import load_config
from umutextstats.config.inspect import (
    build_match_distribution,
    inspect_dimension_text,
    render_inspection,
    render_match_distribution,
    render_segmented_text,
)
from umutextstats.preprocessing import stanza_inspection_text
from umutextstats.nlp.linguistic_tokens import linguistic_tokens
from umutextstats.nlp.stanza_annotator import (
    StanzaAnnotator,
    format_tagged_dep,
    format_tagged_morph,
    format_tagged_ner,
    format_tagged_pos,
)


def add_inspect_arguments(
    parser: argparse.ArgumentParser,
) -> None:
    parser.add_argument(
        "key",
        help="Dimension key to inspect.",
    )

    parser.add_argument(
        "input",
        help="Input text file or '-' for stdin.",
    )

    parser.add_argument(
        "-c",
        "--config",
        default=None,
        help=(
            "Configuration file. "
            "If omitted, package default config is used."
        ),
    )

    parser.add_argument(
        "--annotate",
        action="store_true",
        help=(
            "Run linguistic annotation "
            "before inspection."
        ),
    )

    parser.add_argument(
        "--segments",
        type=int,
        default=3,
        help=(
            "Split the inspected text into N relative "
            "segments and show the positional distribution "
            "of matches. Default: 3."
        ),
    )

    parser.add_argument(
        "--no-segments",
        action="store_true",
        help=(
            "Disable the positional distribution output."
        ),
    )


def run_inspect(
    args: argparse.Namespace,
) -> None:
    config = load_config(
        args.config
    )

    if args.input == "-":
        text = sys.stdin.read()
    else:
        text = Path(
            args.input
        ).read_text(
            encoding="utf-8"
        )

    annotations = None

    if args.annotate:
        if config.nlp.backend is None:
            raise SystemExit("--annotate requires nlp.backend: stanza")
        annotator = StanzaAnnotator(**config.stanza_options())

        stanza_text = stanza_inspection_text(text, config.nlp.inspection_column)
        docs = annotator.annotate_texts([stanza_text])

        doc = docs[0]

        annotations = {
            "linguistic_tokens": linguistic_tokens(
                doc, stanza_text, config.nlp.inspection_column
            ),
            "tagged_pos": format_tagged_pos(
                doc
            ),
            "tagged_dep": format_tagged_dep(
                doc
            ),
            "tagged_ner": format_tagged_ner(
                doc
            ),
            "tagged_morph": format_tagged_morph(
                doc
            ),
        }

        if config.nlp.inspection_column == "text_clean":
            annotations["text_clean"] = stanza_text

    inspection = inspect_dimension_text(
        config=config,
        key=args.key,
        text=text,
        annotations=annotations,
    )

    if args.annotate and getattr(inspection, "offset_source", None) == config.nlp.inspection_column:
        text = stanza_text

    console = Console()

    console.print(
        render_inspection(
            inspection,
            text,
        )
    )

    if not args.no_segments:
        distribution, reference_text = build_match_distribution(
            inspection=inspection,
            text=text,
            annotations=annotations,
            segments=args.segments,
        )

        console.print()

        console.print(
            render_match_distribution(
                distribution
            )
        )

        console.print()

        console.print(
            render_segmented_text(
                distribution=distribution,
                text=reference_text,
                matches=inspection.matches,
            )
        )


COMMAND = CommandSpec(
    name="inspect",
    help="Inspect a dimension",
    add_arguments=add_inspect_arguments,
    run=run_inspect,
)