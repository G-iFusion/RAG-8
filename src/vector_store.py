from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb.config import Settings

from src.cache import clear_query_cache
from src.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    OPENAI_EMBEDDING_DIMENSIONS,
    OPENAI_EMBEDDING_MODEL,
    RETRIEVAL_MIN_SCORE,
    TOP_K,
)
from src.embeddings import embed_query, embed_texts, get_embedding_config
from src.ingest import get_chunks


class VectorStoreDimensionError(RuntimeError):
    """Размерность запроса не совпадает с размерностью векторов в ChromaDB."""


class VectorStore:
    """
    Работа с векторной базой ChromaDB.

    Коллекция — именованный набор векторов с метаданными (текстовые чанки).
    Разбиение текста на чанки выполняется в модуле `src/chunking.py`.
    """

    def __init__(
        self,
        *,
        persist_path: Path | str = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self.persist_path = Path(persist_path)
        self.collection_name = collection_name

        self.persist_path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.persist_path),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata=self._collection_metadata(),
        )

    @staticmethod
    def _collection_metadata() -> dict[str, str | int]:
        return {
            "hnsw:space": "cosine",
            "embedding_model": OPENAI_EMBEDDING_MODEL,
            "embedding_dimensions": OPENAI_EMBEDDING_DIMENSIONS,
        }

    @property
    def count(self) -> int:
        return self._collection.count()

    def get_stored_embedding_config(self) -> dict[str, str | int | None]:
        metadata = self._collection.metadata or {}
        stored_dimensions = metadata.get("embedding_dimensions")
        return {
            "model": metadata.get("embedding_model"),
            "dimensions": int(stored_dimensions) if stored_dimensions is not None else None,
        }

    def _ensure_query_compatible(self) -> None:
        if self.count == 0:
            return

        stored = self.get_stored_embedding_config()
        stored_model = stored.get("model")
        stored_dimensions = stored.get("dimensions")

        if stored_model and stored_model != OPENAI_EMBEDDING_MODEL:
            raise VectorStoreDimensionError(
                f"Модель эмбеддингов в базе ({stored_model}) не совпадает с текущей "
                f"({OPENAI_EMBEDDING_MODEL}). Пересоберите индекс: scripts/build_index.py"
            )

        if stored_dimensions is not None and stored_dimensions != OPENAI_EMBEDDING_DIMENSIONS:
            raise VectorStoreDimensionError(
                f"Размерность векторов в базе ({stored_dimensions}) не совпадает с текущей "
                f"({OPENAI_EMBEDDING_DIMENSIONS}). Пересоберите индекс: scripts/build_index.py"
            )

    @staticmethod
    def _chunk_metadata(chunk: dict[str, str | int]) -> dict[str, str | int]:
        return {
            "source": str(chunk["source"]),
            "index": int(chunk.get("index", 0)),
            "token_count": int(chunk.get("token_count", 0)),
            "chunk_id": str(chunk["id"]),
            "embedding_model": OPENAI_EMBEDDING_MODEL,
            "embedding_dimensions": OPENAI_EMBEDDING_DIMENSIONS,
        }

    def rebuild(self, *, prefer_jsonl: bool = True) -> int:
        """Индексация чанков: эмбеддинг + сохранение в коллекцию ChromaDB."""
        chunks = get_chunks(prefer_jsonl=prefer_jsonl)
        if not chunks:
            return 0

        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass

        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata=self._collection_metadata(),
        )

        texts = [str(chunk["text"]) for chunk in chunks]
        embeddings = embed_texts(texts)

        self._collection.add(
            ids=[str(chunk["id"]) for chunk in chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[self._chunk_metadata(chunk) for chunk in chunks],
        )
        clear_query_cache()
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = TOP_K,
        *,
        min_score: float | None = None,
    ) -> list[dict[str, str]]:
        """
        Поиск релевантных чанков.

        1. Преобразует запрос в эмбеддинг (OpenAI).
        2. Ищет ближайшие векторы в коллекции ChromaDB (cosine).
        3. Фильтрует по порогу score и возвращает top_k результатов.
        """
        if self.count == 0:
            return []

        min_score = RETRIEVAL_MIN_SCORE if min_score is None else min_score

        self._ensure_query_compatible()
        query_embedding = embed_query(query)

        if len(query_embedding) != OPENAI_EMBEDDING_DIMENSIONS:
            raise VectorStoreDimensionError(
                f"Размерность вектора запроса ({len(query_embedding)}) "
                f"не совпадает с OPENAI_EMBEDDING_DIMENSIONS ({OPENAI_EMBEDDING_DIMENSIONS})."
            )

        fetch_k = min(max(top_k, top_k * 3), self.count)
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=fetch_k,
            include=["documents", "metadatas", "distances"],
        )

        hits: list[dict[str, str]] = []
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        for doc, meta, distance in zip(documents, metadatas, distances):
            score = 1.0 - float(distance)
            if score < min_score:
                continue

            hits.append(
                {
                    "text": doc,
                    "source": meta.get("source", "unknown"),
                    "chunk_id": meta.get("chunk_id", ""),
                    "index": str(meta.get("index", "")),
                    "token_count": str(meta.get("token_count", "")),
                    "distance": f"{distance:.4f}",
                    "score": f"{score:.4f}",
                }
            )
            if len(hits) >= top_k:
                break

        return hits

    def get_collection_stats(self) -> dict[str, str | int | float | None]:
        """Статистика по коллекции ChromaDB."""
        config = get_embedding_config()
        stored = self.get_stored_embedding_config()
        collection_meta = self._collection.metadata or {}

        return {
            "collection_name": self.collection_name,
            "persist_path": str(self.persist_path),
            "chunks_count": self.count,
            "embedding_model": stored.get("model") or config["model"],
            "embedding_dimensions": stored.get("dimensions") or config["dimensions"],
            "distance_metric": collection_meta.get("hnsw:space", "cosine"),
            "top_k_default": TOP_K,
            "min_score_default": RETRIEVAL_MIN_SCORE,
        }

    def info(self) -> dict[str, str | int | None]:
        """Обратная совместимость — делегирует get_collection_stats()."""
        stats = self.get_collection_stats()
        return {
            "collection": stats["collection_name"],
            "persist_path": stats["persist_path"],
            "chunks_in_db": stats["chunks_count"],
            "current_model": str(stats["embedding_model"]),
            "current_dimensions": int(stats["embedding_dimensions"] or 0),
            "stored_model": stats["embedding_model"],
            "stored_dimensions": stats["embedding_dimensions"],
        }


def verify_vector_store() -> bool:
    """Проверка подключения к ChromaDB и поиска по коллекции."""
    store = VectorStore()
    stats = store.get_collection_stats()

    assert stats["collection_name"] == COLLECTION_NAME, "Имя коллекции не совпадает"
    assert Path(str(stats["persist_path"])).exists(), "Путь ChromaDB не существует"
    assert "chunks_count" in stats, "Статистика должна содержать chunks_count"

    if store.count == 0:
        print("Коллекция пуста — для индексации запустите: python scripts/build_index.py")
        return True

    hits = store.search("VEO 3.1 prompt structure dialogue", top_k=3)
    assert isinstance(hits, list), "search() должен возвращать список"
    if hits:
        assert "text" in hits[0], "Результат поиска должен содержать текст чанка"
        assert "score" in hits[0], "Результат поиска должен содержать score"

    return True


if __name__ == "__main__":
    print("Проверка VectorStore (ChromaDB)...")
    verify_vector_store()

    store = VectorStore()
    stats = store.get_collection_stats()
    print("OK: verify_vector_store() пройдена")
    print(f"  Путь:        {stats['persist_path']}")
    print(f"  Коллекция:   {stats['collection_name']}")
    print(f"  Чанков:      {stats['chunks_count']}")
    print(f"  Модель:      {stats['embedding_model']}")
    print(f"  Размерность: {stats['embedding_dimensions']}")
    print(f"  Метрика:     {stats['distance_metric']}")

    if store.count > 0:
        hits = store.search("dialogue and audio in VEO prompt", top_k=2)
        print(f"  Тест-поиск: {len(hits)} результат(ов)")
        for index, hit in enumerate(hits, 1):
            print(f"    [{index}] score={hit['score']} source={hit['source']}")
