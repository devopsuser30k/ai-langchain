"""Unit tests for `NLTKTextSplitter`.

These tests mock NLTK's tokenizers so they run without network access or the
`punkt` data downloads that the integration tests rely on.
"""

from unittest.mock import MagicMock, patch

import pytest

from langchain_text_splitters.nltk import NLTKTextSplitter


def test_use_span_tokenize_with_non_empty_separator_raises() -> None:
    """A non-empty separator is incompatible with `use_span_tokenize`."""
    with pytest.raises(
        ValueError, match="When use_span_tokenize is True, separator should be ''"
    ):
        NLTKTextSplitter(separator="\n\n", use_span_tokenize=True)


def test_missing_nltk_raises_import_error() -> None:
    """A helpful `ImportError` is raised when NLTK is not installed."""
    with (
        patch("langchain_text_splitters.nltk._HAS_NLTK", new=False),
        pytest.raises(ImportError, match="NLTK is not installed"),
    ):
        NLTKTextSplitter()


def test_split_text_merges_sentences() -> None:
    """Sentences returned by `sent_tokenize` are merged with the separator."""
    text = "This is sentence one. And this is sentence two."
    sentences = ["This is sentence one.", "And this is sentence two."]
    with patch("nltk.tokenize.sent_tokenize", return_value=sentences):
        splitter = NLTKTextSplitter(separator="|||")
        assert splitter.split_text(text) == [
            "This is sentence one.|||And this is sentence two."
        ]


def test_split_text_passes_language_to_tokenizer() -> None:
    """The configured language is forwarded to `sent_tokenize`."""
    mock_tokenize = MagicMock(return_value=["Ein Satz."])
    with patch("nltk.tokenize.sent_tokenize", mock_tokenize):
        splitter = NLTKTextSplitter(language="german")
        splitter.split_text("Ein Satz.")

    mock_tokenize.assert_called_once_with("Ein Satz.", "german")


def test_split_text_with_span_tokenize() -> None:
    """`use_span_tokenize` preserves the inter-sentence whitespace via spans."""
    text = "Sentence one.  Sentence two."
    fake_tokenizer = MagicMock()
    # Spans cover "Sentence one." and "Sentence two.", leaving the two spaces
    # between them to be attached to the second sentence.
    fake_tokenizer.span_tokenize.return_value = [(0, 13), (15, 28)]

    with patch(
        "nltk.tokenize._get_punkt_tokenizer", return_value=fake_tokenizer
    ) as mock_get:
        splitter = NLTKTextSplitter(separator="", use_span_tokenize=True)
        result = splitter.split_text(text)

    mock_get.assert_called_once_with("english")
    assert result == ["Sentence one.  Sentence two."]
