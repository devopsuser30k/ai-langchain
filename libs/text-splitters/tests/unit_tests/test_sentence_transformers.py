"""Unit tests for `SentenceTransformersTokenTextSplitter`.

A fake `SentenceTransformer` and tokenizer are injected so the token-splitting
logic can be exercised deterministically without downloading a model.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from langchain_text_splitters.sentence_transformers import (
    SentenceTransformersTokenTextSplitter,
)

# Sentinel token ids emitted by the fake tokenizer around every sequence.
_START_TOKEN = -1
_END_TOKEN = -2


class _FakeTokenizer:
    """Character-level tokenizer that brackets output with start/stop tokens."""

    def encode(
        self,
        text: str,
        max_length: int | None = None,  # noqa: ARG002
        truncation: str | None = None,  # noqa: ARG002
    ) -> list[int]:
        return [_START_TOKEN, *[ord(c) for c in text], _END_TOKEN]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(chr(i) for i in token_ids)


class _FakeModel:
    """Minimal stand-in for `sentence_transformers.SentenceTransformer`."""

    def __init__(self, model_name: str, *, max_seq_length: int | None = 512) -> None:
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.tokenizer = _FakeTokenizer()


def _patch_model(*, max_seq_length: int | None = 512):  # noqa: ANN202
    def _factory(model_name: str, **_kwargs: object) -> _FakeModel:
        return _FakeModel(model_name, max_seq_length=max_seq_length)

    return patch(
        "langchain_text_splitters.sentence_transformers.SentenceTransformer",
        side_effect=_factory,
    )


def test_count_tokens_includes_start_and_stop_tokens() -> None:
    """`count_tokens` counts the sentinel start/stop tokens too."""
    with _patch_model():
        splitter = SentenceTransformersTokenTextSplitter()
    # "hello" is 5 chars plus the 2 sentinel tokens.
    assert splitter.count_tokens(text="hello") == 7


def test_split_text_returns_single_chunk_when_it_fits() -> None:
    """Short input that fits within the token budget yields one chunk."""
    with _patch_model():
        splitter = SentenceTransformersTokenTextSplitter()
    assert splitter.split_text(text="abc") == ["abc"]


def test_split_text_splits_into_multiple_chunks() -> None:
    """Input longer than `tokens_per_chunk` is broken into overlapping chunks."""
    with _patch_model():
        splitter = SentenceTransformersTokenTextSplitter(
            chunk_overlap=0, tokens_per_chunk=2
        )
    assert splitter.split_text(text="abcde") == ["ab", "cd", "e"]


def test_tokens_per_chunk_defaults_to_model_maximum() -> None:
    """When unset, `tokens_per_chunk` inherits the model's max sequence length."""
    with _patch_model(max_seq_length=128):
        splitter = SentenceTransformersTokenTextSplitter()
    assert splitter.maximum_tokens_per_chunk == 128
    assert splitter.tokens_per_chunk == 128


def test_tokens_per_chunk_above_model_maximum_raises() -> None:
    """Requesting more tokens than the model allows is rejected."""
    with (
        _patch_model(max_seq_length=10),
        pytest.raises(ValueError, match="maximum token limit"),
    ):
        SentenceTransformersTokenTextSplitter(tokens_per_chunk=20)


def test_missing_model_maximum_requires_explicit_tokens_per_chunk() -> None:
    """A model without a max length requires an explicit `tokens_per_chunk`."""
    with (
        _patch_model(max_seq_length=None),
        pytest.raises(ValueError, match="does not have a maximum token limit"),
    ):
        SentenceTransformersTokenTextSplitter()


def test_model_name_is_stored() -> None:
    """The configured model name is preserved on the splitter."""
    with _patch_model():
        splitter = SentenceTransformersTokenTextSplitter(model_name="custom/model")
    assert splitter.model_name == "custom/model"


def test_missing_sentence_transformers_raises_import_error() -> None:
    """A helpful `ImportError` is raised when the package is unavailable."""
    with (
        patch(
            "langchain_text_splitters.sentence_transformers._HAS_SENTENCE_TRANSFORMERS",
            new=False,
        ),
        pytest.raises(ImportError, match="sentence_transformers"),
    ):
        SentenceTransformersTokenTextSplitter()
