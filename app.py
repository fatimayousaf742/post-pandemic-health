"""Streamlit UI for the post-pandemic health RAG assistant."""

import os
from pathlib import Path

import streamlit as st
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from src import config
from src.loader import load_pdf, split_documents
from src.rag_engine import PROMPT, RAGEngine, format_docs

st.set_page_config(
    page_title="Post-Pandemic Health Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

DOCS_DIR = config.DATA_DIR / "health_docs"
RETRIEVAL_K = 3

WELCOME_MESSAGE = (
    "Hello! I am your Post-Pandemic Health Assistant. Ask me anything about "
    "Long COVID recovery, mental health support, immunity, or wellness guidelines."
)

AVATARS = {"user": "🧑", "assistant": "🩺"}

st.markdown(
    """
    <style>
    .block-container {max-width: 920px; padding-top: 1.5rem;}
    .stChatMessage {border: 1px solid rgba(49, 51, 63, 0.12);
                    border-radius: 12px; padding: 0.5rem 1rem;}
    .stChatMessage p, .stChatMessage li, .stChatMessage span {font-size: 1.1rem;}
    .stMarkdown, .stMarkdown p, .stChatMessage p, .stChatMessage li,
    .stChatMessage span {font-weight: 400 !important;
        color: rgba(49, 51, 63, 1) !important;}
    .stHeading, .stHeading h1, .stHeading h2, .stHeading h3,
    .stHeading h4, .stHeading h5, .stHeading h6,
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
    .stMarkdown h4, .stMarkdown h5, .stMarkdown h6 {font-weight: 400 !important;
        color: rgba(49, 51, 63, 1) !important;}
    .stCaptionContainer, .stCaptionContainer p {color: rgba(49, 51, 63, 1) !important;
        font-weight: 400 !important; font-size: 1rem !important;}
    [data-testid="stSidebar"] {font-size: 1.05rem;}
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label {font-weight: 400 !important;
        color: rgba(49, 51, 63, 1) !important;}
    [data-testid="stSidebar"] .stCaptionContainer,
    [data-testid="stSidebar"] .stCaptionContainer p {color: rgba(49, 51, 63, 1) !important;
        font-weight: 400 !important; font-size: 1rem !important;}
    [data-testid="stSidebar"] .stHeading h1, [data-testid="stSidebar"] .stHeading h2,
    [data-testid="stSidebar"] .stHeading h3 {font-weight: 400 !important;
        color: rgba(49, 51, 63, 1) !important;}
    [data-testid="stChatInput"] {max-width: 100%;}
    [data-testid="stChatInput"] textarea {font-size: 1.05rem !important;
        font-weight: 400 !important; color: rgba(49, 51, 63, 1) !important;}
    [data-testid="stChatInput"] textarea::placeholder,
    .stTextInput input::placeholder, .stTextArea textarea::placeholder,
    .stFileUploader input::placeholder {color: rgba(49, 51, 63, 0.6) !important;
        font-weight: 400 !important;}
    </style>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": WELCOME_MESSAGE}]

if "chain_cache" not in st.session_state:
    st.session_state.chain_cache = {}


def load_and_chunk_documents(directory: Path = DOCS_DIR) -> list[Document]:
    """Load every PDF/TXT in the docs directory and return chunked documents."""
    directory.mkdir(parents=True, exist_ok=True)
    raw_documents: list[Document] = []
    for file_path in sorted(directory.iterdir()):
        if not file_path.is_file():
            continue
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            raw_documents.extend(load_pdf(file_path))
        elif suffix == ".txt":
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            raw_documents.append(
                Document(page_content=text, metadata={"source": str(file_path)})
            )
    return split_documents(raw_documents)


@st.cache_resource(show_spinner=False)
def get_engine(api_key: str, model: str) -> RAGEngine:
    """Return a cached RAG engine bound to the given API key and model."""
    return RAGEngine(api_key=api_key, model=model)


def build_chain(engine: RAGEngine, k: int = RETRIEVAL_K):
    """Build the retrieval + generation chain used for streaming answers."""
    retriever = engine.vector_store.as_retriever(
        search_type=config.SEARCH_TYPE, search_kwargs={"k": k}
    )
    return (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | PROMPT
        | engine.llm
        | StrOutputParser()
    )


def get_chain(engine: RAGEngine, k: int = RETRIEVAL_K):
    """Return a session-cached chain, invalidated after a re-index."""
    key = (engine.model, k)
    if key not in st.session_state.chain_cache:
        st.session_state.chain_cache[key] = build_chain(engine, k)
    return st.session_state.chain_cache[key]


def reset_chain_cache() -> None:
    """Drop cached chains so they point at the rebuilt vector store."""
    st.session_state.chain_cache = {}


def sources_to_dicts(sources: list[Document]) -> list[dict]:
    """Convert Chroma documents into JSON-friendly source records."""
    return [
        {
            "content": doc.page_content,
            "source": doc.metadata.get("source"),
            "page": doc.metadata.get("page"),
        }
        for doc in sources
    ]


def render_sources(sources: list[dict]) -> None:
    """Render the top-k retrieved chunks inside a collapsible drawer."""
    if not sources:
        return
    with st.expander("📚 View Retrieved Sources (Top 3)"):
        for index, source in enumerate(sources, start=1):
            file_name = Path(str(source.get("source", "unknown"))).name
            page = source.get("page")
            page_label = f" · Page {page}" if page is not None else ""
            st.markdown(f"**Source {index}** — `{file_name}`{page_label}")
            st.write(source.get("content"))


with st.sidebar:
    st.title("🩺 Post-Pandemic Health AI Assistant")
    st.caption(
        "Upload health documents, rebuild the vector index, and ask questions "
        "grounded in your knowledge base."
    )

    api_key = os.environ.get(config.GROQ_API_KEY_ENV, "")

    st.divider()
    st.subheader("API Status")
    if api_key:
        st.success("✓ GROQ API key configured")
    else:
        st.warning("✗ GROQ API key missing — add it to the .env file")

    st.divider()
    st.subheader("Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload PDF/TXT health documents",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key="doc_uploader",
    )
    if uploaded_files:
        saved_names = []
        for uploaded in uploaded_files:
            file_name = os.path.basename(uploaded.name)
            DOCS_DIR.mkdir(parents=True, exist_ok=True)
            (DOCS_DIR / file_name).write_bytes(uploaded.getvalue())
            saved_names.append(file_name)
        
        st.success(f"Saved to {DOCS_DIR.name}/: {', '.join(saved_names)}")

    rebuild = st.button("🔄 Re-build Vector Database", use_container_width=True)

    st.divider()
    st.subheader("Chat Settings")
    model = st.selectbox(
        "Groq model",
        config.GROQ_MODELS,
        index=config.GROQ_MODELS.index(config.GROQ_MODEL),
    )
    if st.button("🗑 Clear chat", use_container_width=True):
        st.session_state.messages = [{"role": "assistant", "content": WELCOME_MESSAGE}]
        st.rerun()

if not api_key:
    st.info("Add your GROQ API key to the .env file to start chatting.")
    st.stop()

engine = get_engine(api_key, model)

if rebuild:
    with st.spinner("Loading and chunking documents..."):
        docs = load_and_chunk_documents()
    if not docs:
        st.warning("No documents found in data/health_docs/. Upload some first.")
    else:
        with st.spinner("Embedding and indexing into ChromaDB..."):
            count = engine.build_index(docs)
        reset_chain_cache()
        st.success(f"Vector database rebuilt with {count} chunks.")
        st.toast("Knowledge base updated!")

try:
    collection_size = engine.collection_size()
except Exception:
    collection_size = 0

st.markdown("## 🩺 Post-Pandemic Health Assistant")
st.caption(
    "Retrieval-augmented answers grounded in your health documents "
    "(ChromaDB + HuggingFace embeddings + Groq)."
)

if collection_size == 0:
    st.info(
        "The knowledge base is empty. Upload PDF/TXT documents and click "
        "**Re-build Vector Database** in the sidebar."
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        st.markdown(message["content"])
        render_sources(message.get("sources"))

def run_rag_query(user_query: str) -> None:
    """Append a user message and stream a RAG answer for it."""
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(user_query)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        sources = []
        if collection_size == 0:
            response = (
                "The knowledge base is empty. Upload health documents and click "
                "**Re-build Vector Database** in the sidebar first."
            )
            st.markdown(response)
        else:
            try:
                sources = engine.retrieve(user_query, k=RETRIEVAL_K)
                response = st.write_stream(
                    get_chain(engine, RETRIEVAL_K).stream(user_query)
                )
                render_sources(sources_to_dicts(sources))
            except Exception as exc:
                response = f"Something went wrong while answering: {exc}"
                st.error(response)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response,
                "sources": sources_to_dicts(sources),
            }
        )


if user_query := st.chat_input("Ask about post-pandemic health guidance..."):
    run_rag_query(user_query)