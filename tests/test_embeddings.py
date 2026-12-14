import numpy as np
import pytest

from src.embeddings import EmbeddingService

EMBEDDING_DIM = 384


@pytest.fixture(scope="module")
def service():
    return EmbeddingService()


def test_empty_input_returns_empty_list(service):
    assert service.generate_embeddings([]) == []


def test_valid_input_returns_embedding_array(service):
    result = service.generate_embeddings(["I love eating apples."])

    assert isinstance(result, np.ndarray)
    assert result.shape[0] == 1


def test_every_embedding_has_384_dimensions(service):
    sentences = [
        "I love eating apples.",
        "Apples are my favourite fruit.",
        "The server crashed during deployment.",
    ]

    result = service.generate_embeddings(sentences)

    assert result.ndim == 2
    assert all(len(vector) == EMBEDDING_DIM for vector in result)


@pytest.mark.parametrize("texts", [[""], ["   "], ["valid text", ""]])
def test_empty_strings_are_rejected(service, texts):
    with pytest.raises(ValueError):
        service.generate_embeddings(texts)


def test_multiple_sentences_produce_correct_number_of_embeddings(service):
    sentences = ["one", "two", "three", "four", "five"]

    result = service.generate_embeddings(sentences)

    assert result.shape == (len(sentences), EMBEDDING_DIM)
