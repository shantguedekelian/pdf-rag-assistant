"""Streamlit UI only: collects input, calls pdfqa.pipeline, renders results."""

import os
from pathlib import Path

import pymupdf
import streamlit as st
from chromadb.api.models.Collection import Collection

from pdfqa import store
from pdfqa.config import Config, list_demo_pdfs, load_config
from pdfqa.embed import SentenceTransformerEmbedder
from pdfqa.generate import GeminiLLM, GenerationError, QuotaExceededError
from pdfqa.ingest import NoExtractableTextError, page_count
from pdfqa.limits import RateLimiter, RateLimitError, UploadTooLargeError, check_upload
from pdfqa.pipeline import Answer, ask, index_pdf

st.set_page_config(page_title="PDF Q&A", page_icon="📄")


def _load_streamlit_secrets() -> None:
    """On Streamlit Cloud, copy secrets into env vars (a local .env is used otherwise)."""
    try:
        for key in ("GEMINI_API_KEY", "GEMINI_MODEL", "EMBEDDING_MODEL"):
            if key in st.secrets:
                os.environ.setdefault(key, str(st.secrets[key]))
    except Exception:  # no secrets file locally
        pass


_load_streamlit_secrets()


@st.cache_resource
def get_config() -> Config:
    return load_config()


@st.cache_resource
def get_embedder() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder()


@st.cache_resource
def get_demo_collection(pdf_path: str) -> Collection:
    """Demo PDFs are public and read-only, so one collection is shared across sessions."""
    config = get_config()
    return index_pdf(
        Path(pdf_path),
        get_embedder(),
        chunk_size=config.chunk_size,
        overlap=config.overlap,
        name=f"demo-{Path(pdf_path).stem}",
    )


def init_state(config: Config) -> None:
    if "limiter" not in st.session_state:
        st.session_state.limiter = RateLimiter(
            config.max_questions_per_session, config.rate_window_seconds
        )
        st.session_state.collection = None
        st.session_state.upload_collection_name = None
        st.session_state.doc_name = None
        st.session_state.loaded_upload_id = None
        st.session_state.history = []


def clear_upload() -> None:
    """Drop this session's uploaded document from memory."""
    name = st.session_state.upload_collection_name
    if name:
        store.delete_collection(name)
    st.session_state.upload_collection_name = None


def load_demo(config: Config) -> None:
    pdfs = list_demo_pdfs(config)
    if not pdfs:
        st.sidebar.warning("No demo PDFs found.")
        return
    choice = st.sidebar.selectbox("Demo document", pdfs, format_func=lambda p: p.name)
    if st.sidebar.button("Load demo document"):
        with st.spinner("Indexing demo document..."):
            clear_upload()
            st.session_state.collection = get_demo_collection(str(choice))
            st.session_state.doc_name = choice.name
            st.session_state.history = []


def load_upload(config: Config) -> None:
    file = st.sidebar.file_uploader("Upload a PDF", type="pdf")
    if file is None or file.file_id == st.session_state.loaded_upload_id:
        return
    st.session_state.loaded_upload_id = file.file_id
    data = file.getvalue()
    try:
        check_upload(len(data), page_count(data), config)
        with st.spinner("Reading and indexing your PDF..."):
            clear_upload()
            name = f"upload-{file.file_id}"
            st.session_state.collection = index_pdf(
                data,
                get_embedder(),
                source_file=file.name,
                chunk_size=config.chunk_size,
                overlap=config.overlap,
                name=name,
            )
            st.session_state.upload_collection_name = name
            st.session_state.doc_name = file.name
            st.session_state.history = []
    except UploadTooLargeError as e:
        st.sidebar.error(str(e))
    except NoExtractableTextError as e:
        st.sidebar.error(str(e))
    except pymupdf.FileDataError:
        st.sidebar.error("Could not read this file as a PDF.")


def render_answer(answer: Answer) -> None:
    st.markdown(answer.text)
    if answer.cited_pages:
        st.caption("Cited pages: " + ", ".join(str(p) for p in answer.cited_pages))
    with st.expander(f"Retrieved passages ({len(answer.sources)})"):
        for r in answer.sources:
            st.markdown(f"**p. {r.chunk.page}** · similarity {r.score:.2f}")
            st.text(r.chunk.text)


def answer_question(question: str, config: Config) -> bool:
    """Ask and store the answer. Returns False (after showing a message) on failure."""
    try:
        st.session_state.limiter.check()
        llm = GeminiLLM()
        answer = ask(
            question, st.session_state.collection, get_embedder(), llm, top_k=config.top_k
        )
        st.session_state.history.append(answer)
        return True
    except RateLimitError as e:
        st.warning(str(e))
    except QuotaExceededError:
        st.error("Daily quota reached. Try demo mode or come back later.")
    except GenerationError as e:
        st.error(f"The model returned no answer: {e}")
    except ValueError as e:  # e.g. GEMINI_MODEL not set
        st.error(f"Configuration problem: {e}")
    return False


def main() -> None:
    config = get_config()
    init_state(config)

    st.title("📄 PDF Q&A")
    st.caption("Ask a question about a PDF. Answers are grounded in the text and cite pages.")

    mode = st.sidebar.radio("Mode", ["Demo", "Upload"])
    if mode == "Demo":
        load_demo(config)
    else:
        load_upload(config)
    st.sidebar.info(
        "Uploads are processed in memory and removed when you replace the document "
        "or the session ends. Text is sent to a free-tier Gemini API, so do not upload "
        "sensitive documents."
    )

    if st.session_state.collection is None:
        st.info("Load a demo document or upload a PDF in the sidebar to begin.")
        return

    st.subheader(st.session_state.doc_name)
    for past in st.session_state.history:
        with st.chat_message("user"):
            st.write(past.question)
        with st.chat_message("assistant"):
            render_answer(past)

    question = st.chat_input("Ask about this document")
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"), st.spinner("Thinking..."):
            ok = answer_question(question, config)
        if ok:  # rerun redraws history; skip it on failure so the error message stays visible
            st.rerun()


main()
