"""
RAG Pipeline — центральный модуль, объединяющий все компоненты.

Оркестрация:
  1. Проверка SQLite-кэша
  2. Поиск чанков в ChromaDB
  3. Сборка промпта (системный + контекст + вопрос)
  4. Генерация ответа через OpenAI
"""

from __future__ import annotations

from dataclasses import dataclass, field

from openai import OpenAI

from src.cache import CachedEntry, clear_query_cache, get_query_cache
from src.chunking import count_tokens
from src.config import (
    MAX_HISTORY_TOKENS,
    OPENAI_EMBEDDING_DIMENSIONS,
    OPENAI_EMBEDDING_MODEL,
    OPENAI_MODEL,
    RETRIEVAL_MIN_SCORE,
    TOP_K,
)
from src.context_budget import (
    calculate_budget,
    count_messages_tokens,
    select_chunks_for_context,
    trim_history_to_budget,
)
from src.embeddings import get_openai_client
from src.vector_store import VectorStore

DEFAULT_SYSTEM_PROMPT = """You are an expert prompt engineer for Google VEO 3.1 video generation.

Your job: transform the user's idea (in any language) into a production-ready VEO 3.1 prompt in English.

Rules:
- Use retrieved knowledge about VEO 3.1 best practices
- Output ONE cohesive scene for a single clip (4-8 seconds)
- Include: subject, action, environment, camera, lighting, style, optional audio/dialogue
- Use cinematic terminology; keep 80-250 words unless user asks otherwise
- Add a "Negative prompt" line when useful
- If user specifies aspect ratio (16:9, 9:16), include it
- Respond in Russian for explanations, but the final VEO prompt must be in English

Output format (markdown):
## VEO 3.1 Prompt
<english prompt ready to paste>

## Negative Prompt (optional)
<english negative prompt or "—">

## Пояснение
<brief Russian explanation of choices>

## Параметры
- Формат: ...
- Камера: ...
- Стиль: ...
"""


@dataclass
class RAGResult:
    answer: str
    sources: list[dict[str, str]]
    from_cache: bool = False
    stats: dict[str, str | int | float] = field(default_factory=dict)


class RAGPipeline:
    """Дирижёр RAG-системы: кэш → поиск → LLM."""

    def __init__(
        self,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        vector_store: VectorStore | None = None,
        cache=None,
        client: OpenAI | None = None,
    ) -> None:
        self.system_prompt = system_prompt
        self.cache = cache or get_query_cache()
        self.vector_store = vector_store or VectorStore()
        self.client = client or get_openai_client()

    def ensure_index(self) -> int:
        if self.vector_store.count == 0:
            return self.vector_store.rebuild()
        return self.vector_store.count

    @staticmethod
    def _normalize_request(text: str) -> str:
        return " ".join(text.strip().split())

    @staticmethod
    def build_user_prompt(
        user_request: str,
        *,
        context: str,
        aspect_ratio: str = "16:9",
        include_audio: bool = True,
        style_hint: str = "",
    ) -> str:
        """Шаблон user-промпта: вопрос + параметры + найденные чанки."""
        return f"""User request:
{user_request}

Preferences:
- Aspect ratio: {aspect_ratio}
- Include audio/dialogue: {"yes" if include_audio else "no"}
- Style hint: {style_hint or "not specified"}

Retrieved VEO 3.1 knowledge:
{context or "No knowledge base context available."}
"""

    def _cache_payload(
        self,
        user_request: str,
        *,
        aspect_ratio: str,
        include_audio: bool,
        style_hint: str,
        top_k: int,
        min_score: float,
        history: list[dict[str, str]] | None,
    ) -> dict[str, str | int | bool | float]:
        history_key = "|".join(
            f"{message.get('role', '')}:{self._normalize_request(message.get('content', ''))}"
            for message in (history or [])
        )
        return {
            "user_request": self._normalize_request(user_request),
            "aspect_ratio": aspect_ratio,
            "include_audio": include_audio,
            "style_hint": style_hint.strip().lower(),
            "top_k": top_k,
            "min_score": min_score,
            "history": history_key,
            "llm_model": OPENAI_MODEL,
            "embedding_model": OPENAI_EMBEDDING_MODEL,
            "embedding_dimensions": OPENAI_EMBEDDING_DIMENSIONS,
            "index_size": self.vector_store.count,
        }

    def _build_retrieval_query(
        self,
        user_request: str,
        *,
        aspect_ratio: str,
        include_audio: bool,
        style_hint: str,
    ) -> str:
        parts = [user_request]
        if style_hint:
            parts.append(f"style: {style_hint}")
        if include_audio:
            parts.append("with audio dialogue sfx")
        parts.append(f"aspect ratio {aspect_ratio}")
        return " ".join(parts)

    def generate(
        self,
        user_request: str,
        *,
        aspect_ratio: str = "16:9",
        include_audio: bool = True,
        style_hint: str = "",
        top_k: int = TOP_K,
        min_score: float = RETRIEVAL_MIN_SCORE,
        history: list[dict[str, str]] | None = None,
        use_cache: bool = True,
    ) -> RAGResult:
        """Полный RAG-цикл: кэш → поиск → промпт → LLM."""
        self.ensure_index()
        history = history or []

        cache_payload = self._cache_payload(
            user_request,
            aspect_ratio=aspect_ratio,
            include_audio=include_audio,
            style_hint=style_hint,
            top_k=top_k,
            min_score=min_score,
            history=history,
        )

        if use_cache:
            cached = self.cache.get(cache_payload)
            if cached is not None:
                return RAGResult(
                    answer=cached.answer,
                    sources=cached.sources,
                    from_cache=True,
                    stats=cached.stats,
                )

        retrieval_query = self._build_retrieval_query(
            user_request,
            aspect_ratio=aspect_ratio,
            include_audio=include_audio,
            style_hint=style_hint,
        )
        hits = self.vector_store.search(retrieval_query, top_k=top_k, min_score=min_score)

        user_template_preview = self.build_user_prompt(
            user_request,
            context="",
            aspect_ratio=aspect_ratio,
            include_audio=include_audio,
            style_hint=style_hint,
        )
        budget = calculate_budget(
            system_prompt=self.system_prompt,
            user_template=user_template_preview,
            history_messages=history,
        )

        trimmed_history = trim_history_to_budget(history, MAX_HISTORY_TOKENS)
        if len(trimmed_history) != len(history):
            budget = calculate_budget(
                system_prompt=self.system_prompt,
                user_template=user_template_preview,
                history_messages=trimmed_history,
            )

        context, used_hits = select_chunks_for_context(
            hits,
            budget.available_for_chunks,
        )

        user_message = self.build_user_prompt(
            user_request,
            context=context,
            aspect_ratio=aspect_ratio,
            include_audio=include_audio,
            style_hint=style_hint,
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": self.system_prompt}]
        messages.extend(trimmed_history)
        messages.append({"role": "user", "content": user_message})

        total_input_tokens = count_messages_tokens(messages)

        response = self.client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=messages,
            temperature=0.7,
        )

        answer = response.choices[0].message.content or ""
        stats = {
            "top_k": top_k,
            "min_score": min_score,
            "chunks_candidates": len(hits),
            "chunks_used": len(used_hits),
            "context_tokens": count_tokens(context),
            "history_messages": len(trimmed_history),
            "total_input_tokens": total_input_tokens,
            "input_budget": budget.max_input_tokens,
            "response_reserve": budget.response_reserve,
        }

        result = RAGResult(
            answer=answer,
            sources=used_hits,
            from_cache=False,
            stats=stats,
        )

        if use_cache:
            self.cache.set(
                cache_payload,
                CachedEntry(
                    answer=result.answer,
                    sources=result.sources,
                    stats=stats,
                ),
            )

        return result

    def get_stats(self) -> dict[str, dict[str, int | float] | dict[str, str | int | float | None]]:
        """Сводная статистика: кэш + коллекция ChromaDB."""
        return {
            "cache": self.cache.get_stats(),
            "collection": self.vector_store.get_collection_stats(),
        }

    def cache_stats(self) -> dict[str, int | float]:
        return self.cache.get_stats()

    @staticmethod
    def clear_cache() -> None:
        clear_query_cache()


def verify_rag_pipeline() -> bool:
    """Проверка инициализации всех компонентов pipeline."""
    pipeline = RAGPipeline()
    stats = pipeline.get_stats()

    assert "cache" in stats, "Статистика должна содержать cache"
    assert "collection" in stats, "Статистика должна содержать collection"
    assert stats["collection"]["collection_name"] is not None

    if pipeline.vector_store.count == 0:
        print("Индекс пуст — для полного теста: python scripts/build_index.py")
        return True

    result = pipeline.generate(
        "test pipeline: cinematic cat in garden",
        use_cache=False,
    )
    assert result.answer, "LLM должен вернуть непустой ответ"
    assert isinstance(result.sources, list), "sources должен быть списком"
    return True


if __name__ == "__main__":
    print("Проверка RAG Pipeline...")
    verify_rag_pipeline()

    pipeline = RAGPipeline()
    stats = pipeline.get_stats()
    print("OK: verify_rag_pipeline() пройдена")
    print(f"  ChromaDB чанков: {stats['collection']['chunks_count']}")
    print(f"  SQLite кэш:      {stats['cache']['size']}/{stats['cache']['max_size']}")
    print(f"  Cache hits:      {stats['cache']['hits']}")
    print(f"  Cache misses:    {stats['cache']['misses']}")

    demo = pipeline.generate(
        "ночной Токио, дождь, неон, девушка с зонтом",
        aspect_ratio="16:9",
        style_hint="cinematic",
        use_cache=True,
    )
    print(f"  Demo ответ:      {'из кэша' if demo.from_cache else 'сгенерирован'}")
    print(f"  Чанков в ответе: {demo.stats.get('chunks_used', 0)}")
