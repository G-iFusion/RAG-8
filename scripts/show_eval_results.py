"""Вывод анализа результатов RAGAS в терминал."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.config import EVAL_RESULTS_PATH

METRIC_HINTS = {
    "faithfulness": "Насколько ответ опирается на retrieved context (0–1, выше — лучше)",
    "answer_relevancy": "Релевантность ответа вопросу (0–1, выше — лучше)",
    "context_precision": "Доля релевантных чанков в контексте (0–1, выше — лучше)",
    "context_recall": "Покрытие ground truth retrieved context (0–1, выше — лучше)",
}


def print_report(path: Path = EVAL_RESULTS_PATH) -> None:
    if not path.exists():
        print(f"Файл результатов не найден: {path}")
        print("Сначала запустите: python scripts/run_ragas_eval.py")
        sys.exit(1)

    data = json.loads(path.read_text(encoding="utf-8"))
    scores: dict[str, float] = data.get("scores", {})
    samples: list[dict] = data.get("samples", [])

    print("=" * 60)
    print("RAGAS — анализ результатов оценки RAG-8")
    print("=" * 60)
    print(f"Файл: {path}\n")

    if scores:
        print("Сводные метрики (среднее по датасету):")
        print("-" * 60)
        for metric, value in scores.items():
            hint = METRIC_HINTS.get(metric, "")
            print(f"  {metric:20s}  {value:.4f}  {hint}")
        avg = sum(scores.values()) / len(scores)
        print("-" * 60)
        print(f"  {'среднее':20s}  {avg:.4f}\n")
    else:
        print("Метрики отсутствуют — оценка могла завершиться с ошибкой.\n")

    if samples:
        print(f"Вопросов в отчёте: {len(samples)}\n")
        for index, sample in enumerate(samples, 1):
            print(f"[{index}] {sample.get('question', '—')}")
            print(f"    контекстов: {sample.get('contexts_count', 0)}")
            answer = sample.get("answer", "")
            preview = answer.replace("\n", " ")[:120]
            if len(answer) > 120:
                preview += "..."
            print(f"    ответ: {preview}")
            print()

    print("=" * 60)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else EVAL_RESULTS_PATH
    print_report(path)


if __name__ == "__main__":
    main()
