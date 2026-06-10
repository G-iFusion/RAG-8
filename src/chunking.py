"""
Разбиение текста на чанки для RAG.

Стратегия с приоритетом абзацев:
1. Текст делится по двойному переносу строки (абзацы).
2. Слишком длинный абзац делится по предложениям (без разрыва посередине).
3. Overlap ~20% — для перекрытия берутся целые предложения из конца предыдущего чанка.
4. Учитываются CHUNK_MIN_TOKENS и CHUNK_MAX_TOKENS.
"""

from __future__ import annotations

import re

import tiktoken

from src.config import (
    CHUNK_MAX_TOKENS,
    CHUNK_MIN_TOKENS,
    CHUNK_OVERLAP_RATIO,
    TOKEN_ENCODING,
)

_encoder: tiktoken.Encoding | None = None

SENTENCE_BOUNDARY = re.compile(
    r"(?<!\d)"  # не резать «3.1» и др.
    r"(?<=[.!?…»\"'])\s+"
    r"(?=[А-ЯA-Z«\"'])"
)
LIST_ITEM_PATTERN = re.compile(r"^(\d+\.|[-*•])\s+")
JSON_LINE_PATTERN = re.compile(r'^[\s"\d{\}\[\]:,\-]')


def get_encoder() -> tiktoken.Encoding:
    global _encoder
    if _encoder is None:
        _encoder = tiktoken.get_encoding(TOKEN_ENCODING)
    return _encoder


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(get_encoder().encode(text))


def overlap_tokens(max_tokens: int = CHUNK_MAX_TOKENS) -> int:
    return max(1, int(max_tokens * CHUNK_OVERLAP_RATIO))


def is_section_header(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 150:
        return False
    letters = [char for char in line if char.isalpha()]
    if len(letters) < 3:
        return False
    upper_count = sum(1 for char in letters if char.isupper())
    return upper_count / len(letters) >= 0.75


def is_list_block(lines: list[str]) -> bool:
    if len(lines) < 2:
        return False
    list_lines = sum(1 for line in lines if LIST_ITEM_PATTERN.match(line.strip()))
    return list_lines >= 2 and list_lines / len(lines) >= 0.5


def split_into_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []

    parts = SENTENCE_BOUNDARY.split(text)
    sentences = [part.strip() for part in parts if part.strip()]
    return sentences if sentences else [text]


def _join_units(units: list[str]) -> str:
    return "\n\n".join(units)


def _units_token_count(units: list[str]) -> int:
    if not units:
        return 0
    return count_tokens(_join_units(units))


def is_json_block(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    if lines[0].strip().startswith("{"):
        return True
    json_lines = sum(1 for line in lines if JSON_LINE_PATTERN.match(line.strip()))
    return json_lines / len(lines) >= 0.8


def _split_json_block(text: str, max_tokens: int) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return []

    packed: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for line in lines:
        line_tokens = count_tokens(line)
        if line_tokens > max_tokens:
            if current:
                packed.append("\n".join(current))
                current = []
                current_tokens = 0
            packed.append(line)
            continue

        if current and current_tokens + 1 + line_tokens > max_tokens:
            packed.append("\n".join(current))
            current = [line]
            current_tokens = line_tokens
        else:
            current.append(line)
            current_tokens += (1 if current_tokens else 0) + line_tokens

    if current:
        packed.append("\n".join(current))

    return packed


def _split_mixed_paragraph(paragraph: str, max_tokens: int) -> list[str]:
    lines = paragraph.splitlines()
    units: list[str] = []
    text_buffer: list[str] = []
    json_buffer: list[str] = []

    def flush_text() -> None:
        nonlocal text_buffer
        if not text_buffer:
            return
        block = "\n".join(text_buffer).strip()
        text_buffer = []
        if block:
            units.extend(_split_oversized_text(block, max_tokens))

    def flush_json() -> None:
        nonlocal json_buffer
        if not json_buffer:
            return
        block = "\n".join(json_buffer).strip()
        json_buffer = []
        if block:
            units.extend(_split_json_block(block, max_tokens))

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("{") or (json_buffer and JSON_LINE_PATTERN.match(stripped)):
            flush_text()
            json_buffer.append(stripped)
            continue
        if json_buffer:
            flush_json()
        text_buffer.append(stripped)

    flush_json()
    flush_text()
    return units


def _split_oversized_text(text: str, max_tokens: int) -> list[str]:
    if count_tokens(text) <= max_tokens:
        return [text]

    if is_json_block(text):
        return _split_json_block(text, max_tokens)

    if "\n" in text and any(JSON_LINE_PATTERN.match(line.strip()) for line in text.splitlines()):
        return _split_mixed_paragraph(text, max_tokens)

    if "\n" in text:
        lines = text.splitlines()
        if is_list_block(lines):
            return _split_list_lines(lines, max_tokens)

    sentences = split_into_sentences(text)
    if len(sentences) > 1:
        return _pack_units(sentences, max_tokens)

    if "\n" in text:
        return _pack_units([line.strip() for line in text.splitlines() if line.strip()], max_tokens)

    return [text]


def _split_list_lines(lines: list[str], max_tokens: int) -> list[str]:
    items: list[str] = []
    buffer: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if LIST_ITEM_PATTERN.match(stripped) and buffer:
            items.append("\n".join(buffer))
            buffer = [stripped]
        else:
            buffer.append(stripped)

    if buffer:
        items.append("\n".join(buffer))

    return _pack_units(items, max_tokens)


def _pack_units(units: list[str], max_tokens: int) -> list[str]:
    packed: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for unit in units:
        unit_tokens = count_tokens(unit)
        separator = 2 if current else 0

        if unit_tokens > max_tokens:
            if current:
                packed.append(_join_units(current))
                current = []
                current_tokens = 0
            packed.append(unit)
            continue

        if current and current_tokens + separator + unit_tokens > max_tokens:
            packed.append(_join_units(current))
            current = [unit]
            current_tokens = unit_tokens
        else:
            current.append(unit)
            current_tokens += separator + unit_tokens

    if current:
        packed.append(_join_units(current))

    return packed


def extract_semantic_units(text: str, max_tokens: int = CHUNK_MAX_TOKENS) -> list[str]:
    units: list[str] = []
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]

    for paragraph in paragraphs:
        lines = paragraph.splitlines()

        if paragraph.startswith("{") or is_json_block(paragraph):
            units.extend(_split_json_block(paragraph, max_tokens))
            continue

        if any(JSON_LINE_PATTERN.match(line.strip()) for line in lines):
            units.extend(_split_mixed_paragraph(paragraph, max_tokens))
            continue

        if len(lines) == 1:
            units.extend(_split_oversized_text(paragraph, max_tokens))
            continue

        if is_section_header(lines[0]):
            units.append(lines[0].strip())
            rest = "\n".join(lines[1:]).strip()
            if rest:
                units.extend(_split_oversized_text(rest, max_tokens))
            continue

        if is_list_block(lines):
            units.extend(_split_list_lines(lines, max_tokens))
            continue

        units.extend(_split_oversized_text(paragraph, max_tokens))

    return units


def _take_overlap_units(units: list[str], target_overlap: int) -> list[str]:
    if not units:
        return []

    tail: list[str] = []
    total = 0

    for unit in reversed(units):
        unit_tokens = count_tokens(unit)
        if tail and total + unit_tokens > target_overlap:
            sentences = split_into_sentences(unit)
            if len(sentences) > 1:
                sentence_tail: list[str] = []
                sentence_total = total
                for sentence in reversed(sentences):
                    sentence_token_count = count_tokens(sentence)
                    if sentence_tail and sentence_total + sentence_token_count > target_overlap:
                        break
                    sentence_tail.insert(0, sentence)
                    sentence_total += sentence_token_count
                if sentence_tail:
                    tail.insert(0, " ".join(sentence_tail))
            break

        tail.insert(0, unit)
        total = _units_token_count(tail)
        if total >= target_overlap:
            break

    return tail


def _merge_small_chunks(chunks: list[str], min_tokens: int, max_tokens: int) -> list[str]:
    if len(chunks) < 2:
        return chunks

    merged = list(chunks)
    index = 0
    while index < len(merged):
        tokens = count_tokens(merged[index])
        if tokens >= min_tokens:
            index += 1
            continue

        if index + 1 < len(merged):
            combined = f"{merged[index]}\n\n{merged[index + 1]}"
            if count_tokens(combined) <= max_tokens:
                merged[index] = combined
                merged.pop(index + 1)
                continue

        if index > 0:
            combined = f"{merged[index - 1]}\n\n{merged[index]}"
            if count_tokens(combined) <= max_tokens:
                merged[index - 1] = combined
                merged.pop(index)
                index -= 1
                continue

        index += 1

    return merged


def chunk_text(
    text: str,
    *,
    max_tokens: int = CHUNK_MAX_TOKENS,
    min_tokens: int = CHUNK_MIN_TOKENS,
    overlap_ratio: float = CHUNK_OVERLAP_RATIO,
) -> list[str]:
    units = extract_semantic_units(text, max_tokens=max_tokens)
    if not units:
        return []

    target_overlap = max(1, int(max_tokens * overlap_ratio))
    chunks: list[str] = []
    current_units: list[str] = []

    for unit in units:
        unit_tokens = count_tokens(unit)
        projected = _units_token_count(current_units + [unit])

        if current_units and projected > max_tokens:
            chunks.append(_join_units(current_units))
            overlap_units = _take_overlap_units(current_units, target_overlap)
            current_units = overlap_units + [unit]
        else:
            current_units.append(unit)

        if unit_tokens > max_tokens and len(current_units) == 1:
            chunks.append(_join_units(current_units))
            current_units = []

    if current_units:
        chunks.append(_join_units(current_units))

    return _merge_small_chunks(_enforce_max_tokens(chunks, max_tokens), min_tokens, max_tokens)


def _enforce_max_tokens(chunks: list[str], max_tokens: int) -> list[str]:
    enforced: list[str] = []
    for chunk in chunks:
        if count_tokens(chunk) <= max_tokens:
            enforced.append(chunk)
            continue
        if is_json_block(chunk) or any(
            JSON_LINE_PATTERN.match(line.strip()) for line in chunk.splitlines()
        ):
            enforced.extend(_split_json_block(chunk, max_tokens))
        else:
            enforced.extend(_split_oversized_text(chunk, max_tokens))
    return enforced
