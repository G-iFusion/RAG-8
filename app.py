import streamlit as st

from src.config import OPENAI_API_KEY
from src.prompt_generator import VeoPromptAssistant
from src.vector_store import VectorStore

st.set_page_config(
    page_title="VEO 3.1 Prompt Assistant",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 RAG-ассистент промптов VEO 3.1")
st.caption("Генерация профессиональных промптов для Google VEO 3.1 на основе базы знаний + OpenAI")


@st.cache_resource
def get_assistant() -> VeoPromptAssistant:
    return VeoPromptAssistant()


with st.sidebar:
    st.header("Настройки")
    api_ok = bool(OPENAI_API_KEY)
    if api_ok:
        st.success("OpenAI API ключ найден")
    else:
        st.error("Добавьте OPENAI_API_KEY в файл .env")

    aspect_ratio = st.selectbox("Формат", ["16:9", "9:16", "1:1"], index=0)
    include_audio = st.checkbox("Включить аудио / диалог", value=True)
    style_hint = st.text_input(
        "Стиль (опционально)",
        placeholder="например: cyberpunk, luxury ad, documentary",
    )

    st.divider()
    st.subheader("Кэш")
    cache_stats = get_assistant().cache_stats()
    st.caption(
        f"SQLite: {cache_stats['size']}/{cache_stats['max_size']} · "
        f"попаданий: {cache_stats['hits']} · "
        f"промахов: {cache_stats['misses']} · "
        f"hit rate: {cache_stats['hit_rate_percent']}%"
    )
    if st.button("🗑️ Очистить кэш", use_container_width=True):
        VeoPromptAssistant.clear_cache()
        st.success("Кэш очищен")

    st.divider()
    if st.button("🔄 Пересобрать индекс знаний", use_container_width=True):
        with st.spinner("Индексация..."):
            count = VectorStore().rebuild()
            get_assistant.clear()
        st.success(f"Готово: {count} чанков")

    st.markdown(
        """
**Как пользоваться**
1. Опишите сцену своими словами
2. Нажмите «Сгенерировать промпт»
3. Скопируйте английский промпт в VEO 3.1
"""
    )


user_request = st.text_area(
    "Опишите желаемое видео",
    height=140,
    placeholder=(
        "Пример: девушка с зонтом идёт по ночному Токио под дождём, "
        "неоновые вывески отражаются в лужах, кинематографично"
    ),
)

col1, col2 = st.columns([1, 4])
with col1:
    generate = st.button("✨ Сгенерировать промпт", type="primary", disabled=not api_ok)

if generate:
    if not user_request.strip():
        st.warning("Введите описание сцены.")
    else:
        try:
            assistant = get_assistant()
            with st.spinner("RAG + OpenAI генерируют промпт..."):
                result = assistant.generate(
                    user_request.strip(),
                    aspect_ratio=aspect_ratio,
                    include_audio=include_audio,
                    style_hint=style_hint.strip(),
                )

            st.markdown(result.answer)
            if result.from_cache:
                st.info("Ответ получен из SQLite-кэша (без векторизации, поиска и вызова GPT).")

            with st.expander("📚 Использованные фрагменты базы знаний"):
                if result.stats:
                    st.caption(
                        f"top_k={result.stats.get('top_k')} · "
                        f"порог score≥{result.stats.get('min_score')} · "
                        f"чанков: {result.stats.get('chunks_used')}/{result.stats.get('chunks_candidates')} · "
                        f"контекст: {result.stats.get('context_tokens')} tok · "
                        f"вход LLM: ~{result.stats.get('total_input_tokens')} / {result.stats.get('input_budget')} tok"
                    )
                for hit in result.sources:
                    score = hit.get("score", "—")
                    st.markdown(
                        f"**{hit['source']}** (score: {score}, distance: {hit['distance']})"
                    )
                    st.write(hit["text"][:500] + ("..." if len(hit["text"]) > 500 else ""))
        except Exception as exc:
            st.error(f"Ошибка: {exc}")
