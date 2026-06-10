"""Предобработка data/docs.txt → data/docs_clean.txt"""

from src.preprocess import preprocess_docs


def main() -> None:
    stats = preprocess_docs()
    print("Предобработка завершена.")
    print(f"  Вход:  {stats['input_lines']} строк, {stats['input_chars']} символов")
    print(f"  Выход: {stats['output_lines']} строк, {stats['output_chars']} символов")
    print(f"  Файл:  data/docs_clean.txt")


if __name__ == "__main__":
    main()
