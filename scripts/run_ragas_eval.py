"""Запуск оценки RAG-системы через RAGAS."""

from src.rag_eval import RAGASEvaluator, load_eval_dataset


def main() -> None:
    dataset = load_eval_dataset()
    print(f"Загружено тестовых вопросов: {len(dataset)}")
    print("Сбор ответов RAG и запуск RAGAS...\n")

    evaluator = RAGASEvaluator()
    result = evaluator.run_ragas(use_cache=False)
    output_path = evaluator.save_results(result)

    print("Метрики RAGAS:")
    for metric, score in result.scores.items():
        print(f"  {metric}: {score:.4f}")

    print(f"\nОтчёт: {output_path}")


if __name__ == "__main__":
    main()
