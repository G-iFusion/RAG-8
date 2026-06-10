from __future__ import annotations

import json
from pathlib import Path

from src.chunking import chunk_text, count_tokens
from src.config import CHUNKS_EXPORT_PATH, DOCS_CLEAN_PATH


def load_clean_document(path: Path = DOCS_CLEAN_PATH) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    return {"source": path.name, "text": text}


def build_chunks(document_path: Path = DOCS_CLEAN_PATH) -> list[dict[str, str | int]]:
    document = load_clean_document(document_path)
    texts = chunk_text(document["text"])

    chunks: list[dict[str, str | int]] = []
    for index, text in enumerate(texts):
        chunks.append(
            {
                "id": f"{document['source']}_{index}",
                "source": document["source"],
                "index": index,
                "token_count": count_tokens(text),
                "text": text,
            }
        )
    return chunks


def load_chunks_from_jsonl(path: Path = CHUNKS_EXPORT_PATH) -> list[dict[str, str | int]]:
    if not path.exists():
        return []

    chunks: list[dict[str, str | int]] = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def get_chunks(prefer_jsonl: bool = True) -> list[dict[str, str | int]]:
    if prefer_jsonl:
        chunks = load_chunks_from_jsonl()
        if chunks:
            return chunks
    return build_chunks()


def export_chunks(
    output_path: Path = CHUNKS_EXPORT_PATH,
    document_path: Path = DOCS_CLEAN_PATH,
) -> list[dict[str, str | int]]:
    chunks = build_chunks(document_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    return chunks
