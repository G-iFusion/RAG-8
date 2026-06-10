# RAG-8 — VEO 3.1 Prompt Assistant

RAG-ассистент для подготовки промптов генерации видео в **Google VEO 3.1**. Система использует **OpenAI** (эмбеддинги + GPT), **ChromaDB** для поиска по базе знаний и **Streamlit** для веб-интерфейса.

Опишите сцену на любом языке — ассистент найдёт релевантные фрагменты документации VEO 3.1 и сформирует готовый промпт на английском.

## Возможности

- Генерация промптов VEO 3.1 с учётом best practices (камера, освещение, аудио, диалоги)
- Семантический поиск по базе знаний (ChromaDB, cosine similarity)
- SQLite-кэш ответов — повторные запросы без вызова API
- Управление бюджетом токенов контекста LLM
- Оценка качества RAG через **RAGAS** (faithfulness, answer_relevancy, context_precision, context_recall)

## Архитектура

```mermaid
flowchart LR
    subgraph offline [Оффлайн: подготовка индекса]
        A[data/docs.txt] --> B[preprocess]
        B --> C[data/docs_clean.txt]
        C --> D[chunking]
        D --> E[data/chunks.jsonl]
        E --> F[embeddings + ChromaDB]
        F --> G[data/chroma_db]
    end

    subgraph online [Онлайн: запрос пользователя]
        Q[Вопрос] --> H{SQLite-кэш}
        H -->|hit| R[Ответ]
        H -->|miss| I[Embedding запроса]
        I --> J[ChromaDB top_k=5]
        J --> K[Context budget]
        K --> L[GPT-4o-mini]
        L --> R
        L --> H
    end
```

### Компоненты

| Компонент | Технология |
|---|---|
| Векторное хранилище | ChromaDB (`data/chroma_db`, коллекция `veo31_prompts`) |
| Эмбеддинги | `text-embedding-3-small`, 1536 измерений |
| LLM | `gpt-4o-mini` |
| Кэш | SQLite (`data/rag_cache.db`), LRU до 256 записей |
| UI | Streamlit (`app.py`) |

## Быстрый старт

> **Python 3.11.9** — рекомендуемая версия. Python 3.13+ и 3.14 могут вызывать конфликты зависимостей (особенно RAGAS). Подробная инструкция: [`установка python 3-11.txt`](установка%20python%203-11.txt).

### 1. Python и виртуальное окружение

```powershell
winget install Python.Python.3.11 --version 3.11.9
py -3.11 -m venv venv_py311
.\venv_py311\Scripts\activate
pip install -r requirements.txt
```

Проверка версии:

```powershell
python --version
# Python 3.11.9
```

На Windows перед запуском скриптов задайте `PYTHONPATH`:

```powershell
$env:PYTHONPATH="."
```

### 2. OpenAI API ключ

```powershell
copy .env.example .env
```

Откройте `.env` и укажите `OPENAI_API_KEY`.

### 3. Подготовка базы знаний (первый запуск)

Полный пайплайн индексации:

```powershell
python scripts/preprocess_docs.py   # data/docs.txt → data/docs_clean.txt
python scripts/chunk_docs.py        # → data/chunks.jsonl
python scripts/build_index.py       # → data/chroma_db
```

Если `data/chunks.jsonl` уже существует, достаточно только индексации:

```powershell
python scripts/build_index.py
```

### 4. Запуск ассистента

```powershell
streamlit run app.py
```

В боковой панели доступны: формат кадра (16:9 / 9:16 / 1:1), аудио/диалог, стиль, статистика кэша, пересборка индекса.

## Пайплайн обработки запроса

При промахе кэша для каждого вопроса выполняется:

1. **Embedding** — векторизация запроса (1536-dim)
2. **Поиск** — ChromaDB, `top_k=5`, порог `score ≥ 0.30`
3. **Context budget** — отбор чанков (~2500 tok), обрезка истории (~800 tok), лимит входа LLM (~6000 tok)
4. **Генерация** — system prompt + контекст + вопрос → GPT
5. **Кэширование** — ответ сохраняется в SQLite

## Структура проекта

```
RAG-8/
├── app.py                      # Streamlit UI
├── scripts/
│   ├── preprocess_docs.py      # Предобработка docs.txt
│   ├── chunk_docs.py           # Чанкирование → chunks.jsonl
│   ├── build_index.py          # Эмбеддинг + ChromaDB
│   └── run_ragas_eval.py       # Оценка RAGAS
├── src/
│   ├── config.py               # Настройки и пути
│   ├── preprocess.py           # Очистка текста (HTML, Markdown)
│   ├── chunking.py             # Чанки 128–512 tok, overlap 20%
│   ├── ingest.py               # Загрузка и экспорт чанков
│   ├── embeddings.py           # OpenAI embeddings
│   ├── vector_store.py         # ChromaDB: search, rebuild
│   ├── cache.py                # SQLite LRU-кэш
│   ├── context_budget.py       # Бюджет токенов для LLM
│   ├── rag_pipeline.py         # Центральный RAG-оркестратор
│   ├── prompt_generator.py     # Обёртка VeoPromptAssistant
│   └── rag_eval.py             # RAGAS-оценка
└── data/
    ├── docs.txt                # Исходная база знаний
    ├── docs_clean.txt          # После предобработки
    ├── chunks.jsonl            # Чанки для индексации
    ├── chroma_db/              # Векторный индекс
    ├── rag_cache.db            # Кэш ответов (создаётся автоматически)
    ├── knowledge/              # Исходные .md материалы VEO 3.1
    ├── eval_dataset.json       # 7 тестовых вопросов для RAGAS
    └── eval_results.json       # Результаты оценки (после run_ragas_eval)
```

## Скрипты

| Команда | Назначение |
|---|---|
| `python scripts/preprocess_docs.py` | Очистка `data/docs.txt` → `data/docs_clean.txt` |
| `python scripts/chunk_docs.py` | Разбиение на чанки → `data/chunks.jsonl` |
| `python scripts/build_index.py` | Эмбеддинг чанков и запись в ChromaDB |
| `streamlit run app.py` | Веб-интерфейс генерации промптов |
| `python scripts/run_ragas_eval.py` | Оценка качества RAG (7 вопросов, ~15–25 мин) |

Проверка отдельных модулей:

```powershell
python -m src.cache          # SQLite-кэш
python -m src.vector_store   # ChromaDB + тестовый поиск
```

## Переменные окружения

| Переменная | По умолчанию | Описание |
|---|---|---|
| `OPENAI_API_KEY` | — | Ключ OpenAI (**обязательно**) |
| `OPENAI_MODEL` | `gpt-4o-mini` | Модель для генерации промптов |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Модель эмбеддингов |
| `OPENAI_EMBEDDING_DIMENSIONS` | `1536` | Размерность векторов |
| `CACHE_ENABLED` | `true` | Включить SQLite-кэш |
| `CACHE_MAX_SIZE` | `256` | Максимум записей в кэше (LRU) |
| `RETRIEVAL_MIN_SCORE` | `0.30` | Минимальный score при поиске |
| `MAX_LLM_INPUT_TOKENS` | `6000` | Лимит входных токенов LLM |
| `MAX_RAG_CONTEXT_TOKENS` | `2500` | Бюджет токенов для чанков |
| `LLM_RESPONSE_RESERVE` | `1000` | Резерв под ответ модели |
| `MAX_HISTORY_TOKENS` | `800` | Бюджет истории диалога |

## Обновление базы знаний

1. Отредактируйте `data/docs.txt` или добавьте материалы в `data/knowledge/`
2. Запустите полный пайплайн:

```powershell
python scripts/preprocess_docs.py
python scripts/chunk_docs.py
python scripts/build_index.py
```

Либо нажмите **«Пересобрать индекс знаний»** в боковой панели Streamlit (пересборка из существующего `chunks.jsonl`).

> При смене модели эмбеддингов или размерности векторов индекс нужно пересобрать полностью.

## Оценка качества (RAGAS)

Датасет: `data/eval_dataset.json` — 7 вопросов по RAG и VEO 3.1.

```powershell
python scripts/run_ragas_eval.py
```

Метрики: **faithfulness**, **answer_relevancy**, **context_precision**, **context_recall**.  
Результаты сохраняются в `data/eval_results.json`.

## Зависимости

Основные: `openai`, `chromadb`, `streamlit`, `tiktoken`, `python-dotenv`.  
Для RAGAS: `ragas==0.4.3`, `langchain-openai`, `langchain-core`, `datasets`, `nest-asyncio`.

## Лицензия

Учебный / pet-проект. База знаний VEO 3.1 собрана из открытых материалов и собственных заметок.
