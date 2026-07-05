"""Unit tests for `KonlpyTextSplitter`.

`konlpy` requires a JVM and is not installed in the unit-test environment, so a
fake module is injected to exercise the splitting logic.
"""

from unittest.mock import MagicMock, patch

import pytest

from langchain_text_splitters.konlpy import KonlpyTextSplitter


def test_missing_konlpy_raises_import_error() -> None:
    """A helpful `ImportError` is raised when konlpy is not installed."""
    with (
        patch("langchain_text_splitters.konlpy._HAS_KONLPY", new=False),
        pytest.raises(ImportError, match="Konlpy is not installed"),
    ):
        KonlpyTextSplitter()


def test_split_text_merges_sentences() -> None:
    """Sentences from `Kkma.sentences` are merged with the separator."""
    kkma_instance = MagicMock()
    kkma_instance.sentences.return_value = ["첫 번째 문장.", "두 번째 문장."]
    fake_konlpy = MagicMock()
    fake_konlpy.tag.Kkma.return_value = kkma_instance

    with (
        patch("langchain_text_splitters.konlpy._HAS_KONLPY", new=True),
        patch("langchain_text_splitters.konlpy.konlpy", new=fake_konlpy, create=True),
    ):
        splitter = KonlpyTextSplitter(separator="|||")
        result = splitter.split_text("첫 번째 문장. 두 번째 문장.")

    kkma_instance.sentences.assert_called_once()
    assert result == ["첫 번째 문장.|||두 번째 문장."]
