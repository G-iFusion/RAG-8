"""Эмбеддинг чанков через OpenAI и сохранение в ChromaDB."""

from src.embeddings import get_embedding_config
from src.vector_store import VectorStore


def main() -> None:
    config = get_embedding_config()
    print("Индексация ChromaDB...")
    print(f"  Модель:      {config['model']}")
    print(f"  Размерность: {config['dimensions']}")

    store = VectorStore()
    count = store.rebuild(prefer_jsonl=True)

    info = store.info()
    print("\nИндекс готов.")
    print(f"  Чанков в базе: {count}")
    print(f"  Коллекция:     {info['collection']}")
    print(f"  Путь:          data/chroma_db")
    print(f"  Модель в базе: {info['stored_model']}")
    print(f"  Размерность:   {info['stored_dimensions']}")


if __name__ == "__main__":
    main()
