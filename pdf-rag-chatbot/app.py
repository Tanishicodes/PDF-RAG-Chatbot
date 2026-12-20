"""Streamlit front end for the PDF RAG chatbot. Run with:  streamlit run app.py"""
import streamlit as st

import config
from pdf_processor import PDFProcessingError, file_hash, process_pdf
from rag_chain import NOT_FOUND, RAGChatbot, RAGError, make_llm
from vector_store import VectorStoreManager, load_embeddings

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1100px;}
    .hero {background: linear-gradient(120deg, #4f46e5, #7c3aed); color: white;
           padding: 1.4rem 1.8rem; border-radius: 16px; margin-bottom: 1.2rem;}
    .hero h1 {margin: 0; font-size: 1.9rem; color: white;}
    .hero p {margin: .3rem 0 0 0; opacity: .9;}
    div[data-testid="stMetric"] {background: rgba(124,58,237,.08); padding: .7rem 1rem;
           border-radius: 12px; border: 1px solid rgba(124,58,237,.2);}
    .src {font-size: .85rem; padding: .5rem .7rem; margin-bottom: .4rem; border-radius: 8px;
          background: rgba(124,58,237,.07); border-left: 3px solid #7c3aed;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading embedding model (first run downloads ~90 MB)…")
def get_embeddings():
    return load_embeddings()


def init_state():
    st.session_state.setdefault("manager", None)
    st.session_state.setdefault("docs", {})      # file_hash -> {"name", "pages", "chunks"}
    st.session_state.setdefault("failed", {})    # file_hash -> (name, error message)
    st.session_state.setdefault("messages", [])  # {"role", "content", "sources"?}


def sync_documents(uploaded_files) -> None:
    """Make the vector store match the files currently in the uploader (add new, drop removed)."""
    manager: VectorStoreManager = st.session_state.manager
    current = {}
    for f in uploaded_files or []:
        data = f.getvalue()
        current[file_hash(data)] = (f.name, data)

    for h in list(st.session_state.docs):
        if h not in current:
            manager.remove_file(h)
            del st.session_state.docs[h]
    for h in list(st.session_state.failed):
        if h not in current:
            del st.session_state.failed[h]

    new_files = [h for h in current if h not in st.session_state.docs and h not in st.session_state.failed]
    for h in new_files:
        name, data = current[h]
        with st.spinner(f"Reading and indexing {name}…"):
            try:
                pdf = process_pdf(data, name)
                manager.add_pdf(pdf)
                st.session_state.docs[h] = {"name": name, "pages": pdf.num_pages, "chunks": len(pdf.chunks)}
            except PDFProcessingError as exc:
                st.session_state.failed[h] = (name, str(exc))
            except Exception as exc:
                st.session_state.failed[h] = (name, f"Unexpected error while indexing: {exc}")


def render_sources(sources) -> None:
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)})"):
        for s in sources:
            st.markdown(
                f'<div class="src"><b>[{s.index}] {s.filename}</b> — page {s.page} '
                f'<span style="opacity:.6">(similarity {s.score:.2f})</span><br>{s.snippet}</div>',
                unsafe_allow_html=True,
            )


init_state()

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    env_key = config.get_env_api_key()
    typed_key = st.text_input(
        "Groq API key", type="password", placeholder="gsk_…",
        help="Leave empty to use GROQ_API_KEY from your .env file. Typed keys stay in memory only.",
    )
    api_key = typed_key.strip() or env_key
    if api_key:
        st.success("API key loaded" + (" (from .env)" if not typed_key.strip() else ""))
    else:
        st.warning("No API key found. Add one to .env or paste it above.")

    models = list(dict.fromkeys([config.DEFAULT_GROQ_MODEL] + config.GROQ_MODELS))
    model = st.selectbox("Groq model", models)

    st.divider()
    st.header("📂 Documents")
    uploaded = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)

# ----------------------------------------------------------------------------- main
st.markdown(
    '<div class="hero"><h1>📄 PDF RAG Chatbot</h1>'
    "<p>Ask questions about your PDFs. Answers come only from your documents, with page-level citations.</p></div>",
    unsafe_allow_html=True,
)

try:
    embeddings = get_embeddings()
except Exception as exc:
    st.error(
        "Could not load the embedding model. The first run needs an internet connection to download it.\n\n"
        f"Details: {exc}"
    )
    st.stop()

if st.session_state.manager is None:
    st.session_state.manager = VectorStoreManager(embeddings)

sync_documents(uploaded)

docs = st.session_state.docs
c1, c2, c3, c4 = st.columns(4)
c1.metric("Documents", len(docs))
c2.metric("Pages", sum(d["pages"] for d in docs.values()))
c3.metric("Chunks indexed", sum(d["chunks"] for d in docs.values()))
c4.metric("Messages", len(st.session_state.messages))

with st.sidebar:
    for d in docs.values():
        st.caption(f"✅ **{d['name']}** — {d['pages']} pages, {d['chunks']} chunks")
    for name, msg in st.session_state.failed.values():
        st.error(f"**{name}**: {msg}")
    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if not docs:
    st.info("👈 Upload one or more PDFs in the sidebar to get started.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources"))

question = st.chat_input("Ask a question about your documents…", disabled=not docs)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not api_key:
            st.error("Missing Groq API key. Add GROQ_API_KEY to your .env file or paste it in the sidebar.")
            st.session_state.messages.pop()
        else:
            history = [(m["role"], m["content"]) for m in st.session_state.messages[:-1]
                       if m["content"] != NOT_FOUND or m["role"] == "user"]
            try:
                with st.spinner("Searching documents and thinking…"):
                    bot = RAGChatbot(st.session_state.manager, make_llm(api_key, model))
                    result = bot.ask(question, history)
                st.markdown(result.answer)
                render_sources(result.sources)
                st.session_state.messages.append(
                    {"role": "assistant", "content": result.answer, "sources": result.sources}
                )
            except RAGError as exc:
                st.error(str(exc))
                st.session_state.messages.pop()
            except Exception as exc:
                st.error(f"Unexpected error: {exc}")
                st.session_state.messages.pop()
