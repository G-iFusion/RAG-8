from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.config import CACHE_DB_PATH, CACHE_ENABLED, CACHE_MAX_SIZE


@dataclass
class CachedEntry:
    answer: str
    sources: list[dict[str, str]]
    stats: dict[str, str | int | float] = field(default_factory=dict)


class QueryCache:
    """SQLite-кэш вопросов и ответов RAG."""

    def __init__(self, db_path: Path = CACHE_DB_PATH, max_size: int = CACHE_MAX_SIZE) -> None:
        self.db_path = db_path
        self.max_size = max(1, max_size)
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        return connection

    def _init_db(self) -> None:
        with self._lock:
            with self._connect() as connection:
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS rag_cache (
                        query_hash TEXT PRIMARY KEY,
                        query TEXT NOT NULL,
                        answer TEXT NOT NULL,
                        context TEXT,
                        stats TEXT,
                        created_at REAL NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS cache_meta (
                        key TEXT PRIMARY KEY,
                        value INTEGER NOT NULL DEFAULT 0
                    );

                    INSERT OR IGNORE INTO cache_meta (key, value) VALUES ('hits', 0);
                    INSERT OR IGNORE INTO cache_meta (key, value) VALUES ('misses', 0);
                    """
                )
                connection.commit()

    @staticmethod
    def compute_query_hash(payload: dict[str, str | int | bool | float]) -> str:
        normalized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    make_key = compute_query_hash

    @staticmethod
    def _extract_query(payload: dict[str, str | int | bool | float]) -> str:
        query = payload.get("user_request")
        if isinstance(query, str) and query.strip():
            return query.strip()
        return json.dumps(payload, sort_keys=True, ensure_ascii=False)

    def _increment_meta(self, key: str, delta: int = 1) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO cache_meta (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = value + ?
                """,
                (key, delta, delta),
            )
            connection.commit()

    def _get_meta(self, key: str) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value FROM cache_meta WHERE key = ?",
                (key,),
            ).fetchone()
            return int(row["value"]) if row else 0

    def _enforce_max_size(self) -> None:
        with self._connect() as connection:
            count = connection.execute("SELECT COUNT(*) AS cnt FROM rag_cache").fetchone()["cnt"]
            overflow = count - self.max_size
            if overflow <= 0:
                return

            connection.execute(
                """
                DELETE FROM rag_cache
                WHERE query_hash IN (
                    SELECT query_hash FROM rag_cache
                    ORDER BY created_at ASC
                    LIMIT ?
                )
                """,
                (overflow,),
            )
            connection.commit()

    def get(self, payload: dict[str, str | int | bool | float]) -> CachedEntry | None:
        if not CACHE_ENABLED:
            return None

        query_hash = self.compute_query_hash(payload)
        with self._lock:
            with self._connect() as connection:
                row = connection.execute(
                    """
                    SELECT answer, context, stats
                    FROM rag_cache
                    WHERE query_hash = ?
                    """,
                    (query_hash,),
                ).fetchone()

                if row is None:
                    self._increment_meta("misses")
                    return None

                self._increment_meta("hits")
                connection.execute(
                    "UPDATE rag_cache SET created_at = ? WHERE query_hash = ?",
                    (time.time(), query_hash),
                )
                connection.commit()

                sources = json.loads(row["context"] or "[]")
                stats = json.loads(row["stats"] or "{}")
                return CachedEntry(
                    answer=row["answer"],
                    sources=sources,
                    stats=stats,
                )

    def set(self, payload: dict[str, str | int | bool | float], entry: CachedEntry) -> None:
        if not CACHE_ENABLED:
            return

        query_hash = self.compute_query_hash(payload)
        query = self._extract_query(payload)
        context = json.dumps(entry.sources, ensure_ascii=False)
        stats = json.dumps(entry.stats, ensure_ascii=False)
        created_at = time.time()

        with self._lock:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO rag_cache (query_hash, query, answer, context, stats, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(query_hash) DO UPDATE SET
                        query = excluded.query,
                        answer = excluded.answer,
                        context = excluded.context,
                        stats = excluded.stats,
                        created_at = excluded.created_at
                    """,
                    (query_hash, query, entry.answer, context, stats, created_at),
                )
                connection.commit()
            self._enforce_max_size()

    def get_stats(self) -> dict[str, int | float]:
        hits = self._get_meta("hits")
        misses = self._get_meta("misses")
        total = hits + misses
        hit_rate = (hits / total * 100) if total else 0.0

        with self._connect() as connection:
            size = connection.execute("SELECT COUNT(*) AS cnt FROM rag_cache").fetchone()["cnt"]

        return {
            "size": size,
            "max_size": self.max_size,
            "hits": hits,
            "misses": misses,
            "hit_rate_percent": round(hit_rate, 1),
            "db_path": str(self.db_path),
        }

    def stats(self) -> dict[str, int | float]:
        return self.get_stats()

    def clear(self) -> None:
        with self._lock:
            with self._connect() as connection:
                connection.execute("DELETE FROM rag_cache")
                connection.execute("UPDATE cache_meta SET value = 0 WHERE key = 'hits'")
                connection.execute("UPDATE cache_meta SET value = 0 WHERE key = 'misses'")
                connection.commit()


_cache: QueryCache | None = None


def get_query_cache() -> QueryCache:
    global _cache
    if _cache is None:
        _cache = QueryCache()
    return _cache


def clear_query_cache() -> None:
    get_query_cache().clear()


def verify_cache() -> bool:
    """Проверка корректности работы SQLite-кэша."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as temp_file:
        test_path = Path(temp_file.name)

    cache = QueryCache(db_path=test_path)
    cache.clear()

    payload = {
        "user_request": "test query for cache verification",
        "aspect_ratio": "16:9",
        "include_audio": True,
    }
    entry = CachedEntry(
        answer="test answer",
        sources=[{"text": "chunk", "source": "docs_clean.txt", "score": "0.9"}],
        stats={"chunks_used": 1},
    )

    assert cache.get(payload) is None, "Первый get должен вернуть None"

    cache.set(payload, entry)
    cached = cache.get(payload)
    assert cached is not None, "После set запись должна находиться"
    assert cached.answer == entry.answer, "Ответ должен совпадать"
    assert cached.sources == entry.sources, "Контекст должен совпадать"

    stats = cache.get_stats()
    assert stats["hits"] >= 1, "Должен быть минимум один hit"
    assert stats["misses"] >= 1, "Должен быть минимум один miss"
    assert stats["size"] == 1, "В базе должна быть одна запись"

    cache.clear()
    del cache
    try:
        if test_path.exists():
            test_path.unlink()
    except OSError:
        pass
    return True


if __name__ == "__main__":
    print("Проверка SQLite-кэша...")
    verify_cache()
    print("OK: verify_cache() пройдена")

    cache = get_query_cache()
    demo_payload = {
        "user_request": "demo: cat in garden cinematic shot",
        "aspect_ratio": "16:9",
        "include_audio": True,
        "style_hint": "",
        "top_k": 5,
        "min_score": 0.3,
        "history": "",
        "llm_model": "demo",
        "embedding_model": "demo",
        "embedding_dimensions": 1536,
        "index_size": 42,
    }

    if cache.get(demo_payload) is None:
        cache.set(
            demo_payload,
            CachedEntry(
                answer="Demo answer from SQLite cache.",
                sources=[{"text": "demo context", "source": "docs_clean.txt"}],
                stats={"demo": True},
            ),
        )
        print("Запись demo добавлена в кэш.")

    cached = cache.get(demo_payload)
    print("Повторное чтение:", "найдено" if cached else "не найдено")
    print("Статистика:", cache.get_stats())
