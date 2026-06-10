"""Разбиение docs_clean.txt на чанки и экспорт в data/chunks.jsonl"""

from src.chunking import count_tokens
from src.config import CHUNK_MAX_TOKENS, CHUNK_MIN_TOKENS, CHUNK_OVERLAP_RATIO
from src.ingest import export_chunks


def main() -> None:
    chunks = export_chunks()
    token_counts = [int(chunk["token_count"]) for chunk in chunks]

    print("Чанкирование завершено.")
    print(f"  Чанков: {len(chunks)}")
    print(f"  Лимит:  {CHUNK_MIN_TOKENS}–{CHUNK_MAX_TOKENS} токенов")
    print(f"  Overlap: {CHUNK_OVERLAP_RATIO * 100:.0f}% (~{int(CHUNK_MAX_TOKENS * CHUNK_OVERLAP_RATIO)} токенов)")
    if token_counts:
        print(f"  Размер чанков (токены): min={min(token_counts)}, max={max(token_counts)}, avg={sum(token_counts) // len(token_counts)}")
    print("  Файл: data/chunks.jsonl")


if __name__ == "__main__":
    main()
