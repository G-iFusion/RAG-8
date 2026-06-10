from __future__ import annotations

from dataclasses import dataclass

from src.chunking import count_tokens
from src.config import LLM_RESPONSE_RESERVE, MAX_LLM_INPUT_TOKENS, MAX_RAG_CONTEXT_TOKENS


@dataclass
class ContextBudget:
    max_input_tokens: int
    max_rag_context_tokens: int
    response_reserve: int
    system_tokens: int
    user_template_tokens: int
    history_tokens: int
    available_for_chunks: int


def count_messages_tokens(messages: list[dict[str, str]]) -> int:
    total = 0
    for message in messages:
        total += count_tokens(message.get("role", ""))
        total += count_tokens(message.get("content", ""))
        total += 4  # служебные токены формата chat API
    return total


def calculate_budget(
    *,
    system_prompt: str,
    user_template: str,
    history_messages: list[dict[str, str]] | None = None,
    max_input_tokens: int = MAX_LLM_INPUT_TOKENS,
    max_rag_context_tokens: int = MAX_RAG_CONTEXT_TOKENS,
    response_reserve: int = LLM_RESPONSE_RESERVE,
) -> ContextBudget:
    history_messages = history_messages or []
    system_tokens = count_tokens(system_prompt)
    user_template_tokens = count_tokens(user_template)
    history_tokens = count_messages_tokens(history_messages)

    fixed = system_tokens + user_template_tokens + history_tokens + response_reserve
    remaining_input = max(0, max_input_tokens - fixed)
    available_for_chunks = min(max_rag_context_tokens, remaining_input)

    return ContextBudget(
        max_input_tokens=max_input_tokens,
        max_rag_context_tokens=max_rag_context_tokens,
        response_reserve=response_reserve,
        system_tokens=system_tokens,
        user_template_tokens=user_template_tokens,
        history_tokens=history_tokens,
        available_for_chunks=available_for_chunks,
    )


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    if count_tokens(text) <= max_tokens:
        return text

    words = text.split()
    low, high = 0, len(words)
    best = ""

    while low <= high:
        mid = (low + high) // 2
        candidate = " ".join(words[:mid])
        if count_tokens(candidate) <= max_tokens:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1

    return best.rstrip() + ("…" if best else "")


def select_chunks_for_context(
    hits: list[dict[str, str]],
    max_context_tokens: int,
) -> tuple[str, list[dict[str, str]]]:
    if max_context_tokens <= 0 or not hits:
        return "", []

    separator = "\n\n---\n\n"
    separator_tokens = count_tokens(separator)

    included: list[dict[str, str]] = []
    parts: list[str] = []
    used_tokens = 0

    for hit in hits:
        chunk_text = hit.get("text", "")
        part = f"[{hit.get('source', 'unknown')}]\n{chunk_text}"
        part_tokens = count_tokens(part)

        if not included and part_tokens > max_context_tokens:
            truncated = _truncate_to_tokens(chunk_text, max(32, max_context_tokens - 20))
            part = f"[{hit.get('source', 'unknown')}]\n{truncated}"
            included.append({**hit, "text": truncated, "truncated": "true"})
            parts.append(part)
            break

        next_total = used_tokens + part_tokens
        if included:
            next_total += separator_tokens

        if next_total > max_context_tokens:
            break

        parts.append(part)
        included.append(hit)
        used_tokens = next_total

    context = separator.join(parts)
    return context, included


def trim_history_to_budget(
    history: list[dict[str, str]],
    max_history_tokens: int,
) -> list[dict[str, str]]:
    if max_history_tokens <= 0 or not history:
        return []

    trimmed: list[dict[str, str]] = []
    used = 0

    for message in reversed(history):
        message_tokens = count_tokens(message.get("content", "")) + 4
        if used + message_tokens > max_history_tokens:
            break
        trimmed.insert(0, message)
        used += message_tokens

    return trimmed
