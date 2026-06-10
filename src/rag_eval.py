"""Оценка качества RAG-системы с помощью RAGAS."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from src.config import EVAL_DATASET_PATH, EVAL_RESULTS_PATH, OPENAI_MODEL
from src.rag_pipeline import RAGPipeline


@dataclass
class EvalSample:
    question: str
    ground_truth: str
    answer: str = ""
    contexts: list[str] = field(default_factory=list)


@dataclass
class EvalRunResult:
    samples: list[EvalSample]
    scores: dict[str, float]
    results_path: Path


def load_eval_dataset(path: Path = EVAL_DATASET_PATH) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Файл датасета не найден: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("eval_dataset.json должен содержать непустой список вопросов")

    for index, item in enumerate(data):
        if "question" not in item or "ground_truth" not in item:
            raise ValueError(f"Запись #{index} должна содержать question и ground_truth")

    return data


class RAGASEvaluator:
    """Сбор ответов RAG и оценка качества через RAGAS."""

    def __init__(self, pipeline: RAGPipeline | None = None) -> None:
        self.pipeline = pipeline or RAGPipeline()

    def collect_responses(
        self,
        dataset: list[dict[str, str]] | None = None,
        *,
        use_cache: bool = False,
    ) -> list[EvalSample]:
        dataset = dataset or load_eval_dataset()
        self.pipeline.ensure_index()

        samples: list[EvalSample] = []
        for item in dataset:
            question = item["question"].strip()
            result = self.pipeline.generate(question, use_cache=use_cache)
            contexts = [source.get("text", "") for source in result.sources if source.get("text")]

            samples.append(
                EvalSample(
                    question=question,
                    ground_truth=item["ground_truth"].strip(),
                    answer=result.answer.strip(),
                    contexts=contexts,
                )
            )

        return samples

    @staticmethod
    def _build_ragas_dataset(samples: list[EvalSample]):
        from datasets import Dataset

        return Dataset.from_dict(
            {
                "question": [sample.question for sample in samples],
                "answer": [sample.answer for sample in samples],
                "contexts": [sample.contexts for sample in samples],
                "ground_truth": [sample.ground_truth for sample in samples],
            }
        )

    @staticmethod
    def _configure_ragas_llm():
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper

        llm = LangchainLLMWrapper(ChatOpenAI(model=OPENAI_MODEL, temperature=0))
        embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings())
        return llm, embeddings

    @staticmethod
    def _extract_scores(evaluation) -> dict[str, float]:
        if hasattr(evaluation, "to_pandas"):
            dataframe = evaluation.to_pandas()
            numeric_columns = [
                column
                for column in dataframe.columns
                if str(dataframe[column].dtype).startswith("float")
            ]
            return {
                column: float(dataframe[column].mean())
                for column in numeric_columns
                if dataframe[column].notna().any()
            }

        if isinstance(evaluation, dict):
            return {key: float(value) for key, value in evaluation.items()}

        return {}

    def run_ragas(
        self,
        samples: list[EvalSample] | None = None,
        *,
        use_cache: bool = False,
    ) -> EvalRunResult:
        import asyncio

        samples = samples or self.collect_responses(use_cache=use_cache)
        dataset = self._build_ragas_dataset(samples)

        from ragas import aevaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
        from ragas.run_config import RunConfig

        llm, embeddings = self._configure_ragas_llm()
        run_config = RunConfig(timeout=180)

        async def _evaluate():
            return await aevaluate(
                dataset=dataset,
                metrics=[
                    faithfulness,
                    answer_relevancy,
                    context_precision,
                    context_recall,
                ],
                llm=llm,
                embeddings=embeddings,
                run_config=run_config,
                raise_exceptions=False,
            )

        evaluation = asyncio.run(_evaluate())
        scores = self._extract_scores(evaluation)
        return EvalRunResult(
            samples=samples,
            scores=scores,
            results_path=EVAL_RESULTS_PATH,
        )

    def save_results(self, result: EvalRunResult, path: Path = EVAL_RESULTS_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "scores": result.scores,
            "samples": [
                {
                    "question": sample.question,
                    "ground_truth": sample.ground_truth,
                    "answer": sample.answer,
                    "contexts_count": len(sample.contexts),
                }
                for sample in result.samples
            ],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path


def verify_rag_eval() -> bool:
    dataset = load_eval_dataset()
    assert len(dataset) == 7, "Ожидается 7 тестовых вопросов"

    evaluator = RAGASEvaluator()
    samples = evaluator.collect_responses(dataset[:1], use_cache=False)
    assert samples[0].answer, "RAG должен вернуть непустой ответ"
    assert samples[0].contexts, "RAG должен вернуть контекстные чанки"
    return True


if __name__ == "__main__":
    print("Проверка RAGAS evaluator...")
    verify_rag_eval()
    print("OK: verify_rag_eval() пройдена (1 вопрос, сбор ответов RAG)")

    print("\nДля полной оценки 7 вопросов запустите:")
    print("  python scripts/run_ragas_eval.py")
