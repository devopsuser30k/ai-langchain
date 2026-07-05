"""Unit tests for `SpacyTextSplitter`.

These tests use spaCy's rule-based ``sentencizer`` pipeline, which is built from
a blank English model and therefore needs no downloaded model or network access.
"""

from unittest.mock import patch

import pytest

from langchain_text_splitters.spacy import (
    SpacyTextSplitter,
    _make_spacy_pipeline_for_splitting,
)

pytest.importorskip("spacy")

TEXT = "This is sentence one. And this is sentence two."


def test_split_text_with_sentencizer() -> None:
    """Sentences are split and rejoined with the configured separator."""
    splitter = SpacyTextSplitter(separator="|||", pipeline="sentencizer")
    assert splitter.split_text(TEXT) == [
        "This is sentence one.|||And this is sentence two."
    ]


def test_split_text_without_stripping_whitespace() -> None:
    """`strip_whitespace=False` keeps the trailing space of each sentence."""
    splitter = SpacyTextSplitter(
        separator="|||", pipeline="sentencizer", strip_whitespace=False
    )
    assert splitter.split_text(TEXT) == [
        "This is sentence one. |||And this is sentence two."
    ]


def test_invalid_chunk_overlap_raises() -> None:
    """A chunk overlap larger than the chunk size is rejected."""
    with pytest.raises(ValueError, match="larger chunk overlap"):
        SpacyTextSplitter(chunk_size=2, chunk_overlap=4, pipeline="sentencizer")


def test_missing_spacy_raises_import_error() -> None:
    """A helpful `ImportError` is raised when spaCy is not installed."""
    with (
        patch("langchain_text_splitters.spacy._HAS_SPACY", new=False),
        pytest.raises(ImportError, match="Spacy is not installed"),
    ):
        _make_spacy_pipeline_for_splitting("sentencizer")
