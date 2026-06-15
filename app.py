"""
Rutgers Unofficial Course Guide — Streamlit Web UI

Run with: streamlit run app.py

Features:
  - Chat-style interface with conversation memory (multi-turn)
  - Semantic, BM25, and Hybrid search modes
  - Metadata filtering by department, professor, and year
  - Source attribution cards for every response
  - Chunking strategy selector (Advanced)
"""

import streamlit as st
from pathlib import Path

# ─── Page config (must be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="Rutgers Unofficial Course Guide",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Lazy imports after page config ──────────────────────────────────────────
from src.retrieval import get_retriever, Retriever
from src.generation import generate_response
from src.memory import ConversationMemory
from src.embedding import CHROMA_DIR

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.source-card {
    background: #f8f9fa;
    border-left: 4px solid #cc0033;
    border-radius: 4px;
    padding: 10px 14px;
    margin: 6px 0;
    font-size: 0.87rem;
    color: #333;
}
.source-card .source-label {
    font-weight: 600;
    color: #cc0033;
    margin-bottom: 4px;
}
.source-card .source-text {
    color: #555;
    line-height: 1.5;
}
.meta-badge {
    display: inline-block;
    background: #e9ecef;
    border-radius: 12px;
    padding: 2px 10px;
    font-size: 0.78rem;
    color: #555;
    margin-right: 4px;
    margin-top: 4px;
}
.chat-header {
    border-bottom: 2px solid #cc0033;
    padding-bottom: 8px;
    margin-bottom: 16px;
}
</style>
""", unsafe_allow_html=True)

# ─── Session state ────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "memory" not in st.session_state:
    st.session_state.memory = ConversationMemory(max_turns=5)
if "retriever" not in st.session_state:
    st.session_state.retriever = None


@st.cache_resource
def load_retriever():
    """Load the ChromaDB retriever once and cache it."""
    return get_retriever(CHROMA_DIR)


def check_index_ready() -> bool:
    """Return True if the ChromaDB index exists and has documents."""
    try:
        retriever = load_retriever()
        return retriever.collection.count() > 0
    except Exception:
        return False


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🎓 Course Guide")
    st.caption("Unofficial reviews from students & Reddit r/rutgers")

    st.divider()

    # Search mode
    search_mode = st.selectbox(
        "Search Mode",
        options=["hybrid", "semantic", "bm25"],
        index=0,
        format_func=lambda x: {
            "hybrid": "🔀 Hybrid (Recommended)",
            "semantic": "🧠 Semantic only",
            "bm25": "🔑 Keyword (BM25) only",
        }[x],
        help="Hybrid combines semantic + keyword search using Reciprocal Rank Fusion.",
    )

    top_k = st.slider("Results to retrieve", min_value=3, max_value=10, value=5)

    st.divider()
    st.subheader("Filters")

    dept_options = ["All", "Computer Science", "Mathematics", "Physics and Astronomy", "Economics", "English"]
    selected_dept = st.selectbox("Department", dept_options, index=0)

    prof_input = st.text_input(
        "Professor (partial name OK)",
        placeholder="e.g. Chen, Vasquez…",
        help="Leave blank to search across all professors.",
    )

    year_options = ["All", "2024", "2023", "2022"]
    selected_year = st.selectbox("Review Year", year_options, index=0)

    use_memory = st.toggle("Conversational Memory", value=True,
                           help="Remember previous questions in this session.")

    st.divider()
    if st.button("🗑 Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.memory.clear()
        st.rerun()

    st.divider()
    st.caption("**Index status**")
    if check_index_ready():
        count = load_retriever().collection.count()
        st.success(f"✓ {count} chunks indexed")
    else:
        st.error("Index not built. Run:\n```\npython pipeline.py\n```")


# ─── Main area ────────────────────────────────────────────────────────────────
st.markdown('<div class="chat-header">', unsafe_allow_html=True)
col1, col2 = st.columns([7, 3])
with col1:
    st.title("🎓 Rutgers Unofficial Course Guide")
    st.caption(
        "Ask anything about Rutgers courses and professors. "
        "All answers are grounded in student reviews and Reddit posts."
    )
with col2:
    if search_mode == "hybrid":
        st.info("🔀 Hybrid search active", icon="ℹ️")
    elif search_mode == "semantic":
        st.info("🧠 Semantic search active", icon="ℹ️")
    else:
        st.info("🔑 Keyword search active", icon="ℹ️")
st.markdown("</div>", unsafe_allow_html=True)

# ─── Chat history ─────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander(f"📚 Sources ({len(msg['sources'])} retrieved)", expanded=False):
                for src in msg["sources"]:
                    label = src["label"]
                    text = src["text"]
                    rating = src.get("rating", 0)
                    difficulty = src.get("difficulty", 0)

                    badges = ""
                    if rating:
                        badges += f'<span class="meta-badge">⭐ {rating:.1f}/5</span>'
                    if difficulty:
                        badges += f'<span class="meta-badge">💪 Difficulty {difficulty:.1f}/5</span>'
                    if src.get("method"):
                        badges += f'<span class="meta-badge">🔍 {src["method"]}</span>'

                    st.markdown(f"""
<div class="source-card">
  <div class="source-label">📖 {label}</div>
  {badges}
  <div class="source-text" style="margin-top:6px">{text[:280]}{"…" if len(text) > 280 else ""}</div>
</div>
""", unsafe_allow_html=True)

# ─── Input and response ───────────────────────────────────────────────────────
example_queries = [
    "Who is the best professor for intro CS at Rutgers?",
    "How hard is CS 214 Systems Programming?",
    "Should I take Calc 1 with Dr. Kim or Prof. Reyes?",
    "What do students think about Physics 201?",
    "Is CS 417 OS worth the pain?",
]

if not st.session_state.messages:
    st.markdown("**Try asking:**")
    cols = st.columns(len(example_queries))
    for col, query in zip(cols, example_queries):
        if col.button(query, use_container_width=True, key=f"ex_{query[:15]}"):
            st.session_state["_prefill"] = query
            st.rerun()

# Handle prefilled query from example buttons
prefill = st.session_state.pop("_prefill", "")

user_input = st.chat_input("Ask about any Rutgers course or professor…")
if prefill and not user_input:
    user_input = prefill

if user_input:
    if not check_index_ready():
        st.error("The index hasn't been built yet. Run `python pipeline.py` first.")
        st.stop()

    # Append user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Build metadata filters
    filters = {}
    if selected_dept != "All":
        filters["department"] = selected_dept
    if selected_year != "All":
        filters["year"] = selected_year

    # Professor name filter — partial match via BM25 augmentation
    # (ChromaDB equality filter requires exact match; we handle partial in search)
    prof_filter_note = ""
    if prof_input.strip():
        filters["professor"] = prof_input.strip()
        prof_filter_note = f" (filtered to professor: {prof_input.strip()})"

    with st.chat_message("assistant"):
        with st.spinner("Searching reviews and generating answer…"):
            try:
                retriever = load_retriever()
                memory = st.session_state.memory if use_memory else None

                results = retriever.search(
                    user_input,
                    top_k=top_k,
                    mode=search_mode,
                    filters=filters if filters else None,
                )

                if not results:
                    answer = (
                        "I couldn't find relevant reviews for your query"
                        + prof_filter_note
                        + ". Try broadening your search or removing filters."
                    )
                    sources_for_display = []
                else:
                    gen = generate_response(
                        user_input,
                        results,
                        memory=memory,
                    )
                    answer = gen.answer_with_sources
                    sources_for_display = [
                        {
                            "label": r.display_source,
                            "text": r.text,
                            "rating": r.rating,
                            "difficulty": r.difficulty,
                            "method": r.retrieval_method,
                        }
                        for r in results
                    ]

                    if use_memory:
                        st.session_state.memory.add_turn(
                            user_query=user_input,
                            assistant_response=answer,
                            sources=[r.display_source for r in results],
                        )

                st.markdown(answer)

                if sources_for_display:
                    with st.expander(f"📚 Sources ({len(sources_for_display)} retrieved)", expanded=False):
                        for src in sources_for_display:
                            label = src["label"]
                            text = src["text"]
                            rating = src.get("rating", 0)
                            difficulty = src.get("difficulty", 0)

                            badges = ""
                            if rating:
                                badges += f'<span class="meta-badge">⭐ {rating:.1f}/5</span>'
                            if difficulty:
                                badges += f'<span class="meta-badge">💪 Difficulty {difficulty:.1f}/5</span>'
                            if src.get("method"):
                                badges += f'<span class="meta-badge">🔍 {src["method"]}</span>'

                            st.markdown(f"""
<div class="source-card">
  <div class="source-label">📖 {label}</div>
  {badges}
  <div class="source-text" style="margin-top:6px">{text[:280]}{"…" if len(text) > 280 else ""}</div>
</div>
""", unsafe_allow_html=True)

            except EnvironmentError as e:
                answer = f"⚠️ **Configuration error:** {e}"
                sources_for_display = []
                st.error(answer)
            except Exception as e:
                answer = f"⚠️ **Error:** {e}"
                sources_for_display = []
                st.error(answer)

    # Persist to session history
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources_for_display,
    })
