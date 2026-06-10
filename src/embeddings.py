from __future__ import annotations

from openai import OpenAI

from src.config import (
    EMBED_BATCH_SIZE,
    OPENAI_API_KEY,
    OPENAI_EMBEDDING_DIMENSIONS,
    OPENAI_EMBEDDING_MODEL,
)


class EmbeddingDimensionError(ValueError):
    """Размерность вектора не совпадает с ожидаемой."""


def get_openai_client() -> OpenAI:
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY не задан. Укажите ключ в файле .env."
        )
    return OpenAI(api_key=OPENAI_API_KEY)


def get_embedding_config() -> dict[str, str | int]:
    return {
        "model": OPENAI_EMBEDDING_MODEL,
        "dimensions": OPENAI_EMBEDDING_DIMENSIONS,
    }


def validate_embedding_dimensions(
    vectors: list[list[float]],
    *,
    expected: int = OPENAI_EMBEDDING_DIMENSIONS,
) -> None:
    if not vectors:
        return
    for index, vector in enumerate(vectors):
        if len(vector) != expected:
            raise EmbeddingDimensionError(
                f"Вектор #{index} имеет размерность {len(vector)}, "
                f"ожидается {expected}. "
                f"Проверьте OPENAI_EMBEDDING_MODEL и OPENAI_EMBEDDING_DIMENSIONS "
                f"и пересоберите индекс (scripts/build_index.py)."
            )


def embed_texts(
    texts: list[str],
    *,
    model: str | None = None,
    dimensions: int | None = None,
) -> list[list[float]]:
    if not texts:
        return []

    model = model or OPENAI_EMBEDDING_MODEL
    dimensions = dimensions or OPENAI_EMBEDDING_DIMENSIONS
    client = get_openai_client()

    all_embeddings: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start : start + EMBED_BATCH_SIZE]
        response = client.embeddings.create(
            model=model,
            input=batch,
            dimensions=dimensions,
        )
        batch_embeddings = [item.embedding for item in response.data]
        validate_embedding_dimensions(batch_embeddings, expected=dimensions)
        all_embeddings.extend(batch_embeddings)

    return all_embeddings


def embed_query(
    query: str,
    *,
    model: str | None = None,
    dimensions: int | None = None,
) -> list[float]:
    """Эмбеддинг запроса с той же моделью и размерностью, что и у индекса."""
    return embed_texts([query], model=model, dimensions=dimensions)[0]
