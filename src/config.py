import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DOCS_RAW_PATH = DATA_DIR / "docs.txt"
DOCS_CLEAN_PATH = DATA_DIR / "docs_clean.txt"
CHUNKS_EXPORT_PATH = DATA_DIR / "chunks.jsonl"
KNOWLEDGE_DIR = DATA_DIR / "knowledge"
CHROMA_DIR = DATA_DIR / "chroma_db"
CACHE_DB_PATH = DATA_DIR / "rag_cache.db"
EVAL_DATASET_PATH = DATA_DIR / "eval_dataset.json"
EVAL_RESULTS_PATH = DATA_DIR / "eval_results.json"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
OPENAI_EMBEDDING_DIMENSIONS = int(os.getenv("OPENAI_EMBEDDING_DIMENSIONS", "1536"))
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "64"))

COLLECTION_NAME = "veo31_prompts"

# Чанки: 128–512 токенов, overlap 15–20%
CHUNK_MIN_TOKENS = 128
CHUNK_MAX_TOKENS = 512
CHUNK_OVERLAP_RATIO = 0.20
TOKEN_ENCODING = "cl100k_base"

TOP_K = 5

# Поиск и контекст LLM
RETRIEVAL_MIN_SCORE = float(os.getenv("RETRIEVAL_MIN_SCORE", "0.30"))
MAX_LLM_INPUT_TOKENS = int(os.getenv("MAX_LLM_INPUT_TOKENS", "6000"))
MAX_RAG_CONTEXT_TOKENS = int(os.getenv("MAX_RAG_CONTEXT_TOKENS", "2500"))
LLM_RESPONSE_RESERVE = int(os.getenv("LLM_RESPONSE_RESERVE", "1000"))
MAX_HISTORY_TOKENS = int(os.getenv("MAX_HISTORY_TOKENS", "800"))

# SQLite-кэш вопросов/ответов RAG
CACHE_ENABLED = os.getenv("CACHE_ENABLED", "true").lower() in {"1", "true", "yes", "on"}
CACHE_MAX_SIZE = int(os.getenv("CACHE_MAX_SIZE", "256"))
