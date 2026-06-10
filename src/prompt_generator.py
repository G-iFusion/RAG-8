"""VEO 3.1 ассистент — обёртка над RAGPipeline."""

from src.rag_pipeline import (
    DEFAULT_SYSTEM_PROMPT as SYSTEM_PROMPT,
    RAGPipeline,
    RAGResult,
)

PromptResult = RAGResult
VeoPromptAssistant = RAGPipeline

__all__ = ["PromptResult", "RAGResult", "SYSTEM_PROMPT", "VeoPromptAssistant"]
