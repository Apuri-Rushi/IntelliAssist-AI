"""IntelliAssist AI - Streamlit entry point.

Run with:  streamlit run app.py

Implemented: document upload, text extraction, preprocessing and chunking (Phase 1).
Not yet implemented: embeddings, semantic search, RAG chat, summaries, insights.
Uploaded files are processed in memory and are not written to disk.
"""

from typing import List, Optional, Tuple

import streamlit as st

from config.settings import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_UPLOAD_MB,
    SUPPORTED_EXTENSIONS,
    get_settings,
)
from core.document_loader import DocumentLoadError, validate_file
from core.document_processor import ProcessedDocument, ProcessingReport, process_files

APP_NAME = "IntelliAssist AI"
TAGLINE = "Smart Document AI Assistant"
TEXT_PREVIEW_CHARS = 3000
CHUNK_PREVIEW_CHARS = 120

st.set_page_config(page_title=APP_NAME, page_icon="📄", layout="wide")

settings = get_settings()
report: Optional[ProcessingReport] = st.session_state.get("report")


def _format_size(size: int) -> str:
    return f"{size / 1024:.1f} KB" if size < 1024 * 1024 else f"{size / 1024 / 1024:.1f} MB"


def render_document(item: ProcessedDocument, key: str) -> None:
    """Extraction summary, text preview and chunk browser for one document."""
    doc = item.document
    details = [doc.file_type.upper()]
    if doc.page_count is not None:
        details.append(f"{len(doc.records)}/{doc.page_count} pages with text")
    details += [f"{doc.char_count:,} characters", f"{len(item.chunks)} chunks"]

    with st.expander(f"📄 {doc.source}", expanded=False):
        st.caption(" · ".join(details))
        for warning in doc.warnings:
            st.warning(warning)

        text_tab, chunks_tab = st.tabs(["Extracted text", "Chunks"])
        with text_tab:
            preview = doc.text[:TEXT_PREVIEW_CHARS]
            if len(doc.text) > TEXT_PREVIEW_CHARS:
                preview += f"\n\n… ({len(doc.text) - TEXT_PREVIEW_CHARS:,} more characters)"
            st.text_area("Preview", preview, height=260, disabled=True, key=f"text_{key}",
                         label_visibility="collapsed")
        with chunks_tab:
            if not item.chunks:
                st.info("No chunks were produced for this document.")
                return
            st.dataframe(
                [
                    {
                        "chunk_index": c["metadata"]["chunk_index"],
                        "page": c["metadata"]["page"],
                        "characters": len(c["text"]),
                        "preview": c["text"][:CHUNK_PREVIEW_CHARS].replace("\n", " "),
                    }
                    for c in item.chunks
                ],
                hide_index=True,
                width="stretch",
            )
            selected = st.number_input(
                "Inspect chunk", min_value=0, max_value=len(item.chunks) - 1, value=0,
                step=1, key=f"chunk_{key}",
            )
            chunk = item.chunks[int(selected)]
            st.json(chunk["metadata"])
            st.text_area("Chunk text", chunk["text"], height=200, disabled=True,
                         key=f"chunk_text_{key}_{selected}")


# --- Sidebar ---------------------------------------------------------------
with st.sidebar:
    st.title(f"📄 {APP_NAME}")
    st.caption(TAGLINE)

    page = st.radio(
        "Navigation",
        ["Documents", "Chat", "Summarise", "Insights"],
        help="Chat, Summarise and Insights become functional in later phases.",
    )

    st.divider()
    st.subheader("Upload")
    uploaded = st.file_uploader(
        f"PDF, TXT or DOCX · max {MAX_UPLOAD_MB} MB each",
        type=list(SUPPORTED_EXTENSIONS),
        accept_multiple_files=True,
    ) or []

    valid_uploads = []
    for f in uploaded:
        try:
            validate_file(f.name, f.size)
            valid_uploads.append(f)
            st.caption(f"✅ {f.name} ({_format_size(f.size)})")
        except DocumentLoadError as exc:
            st.caption(f"❌ {exc}")
    upload_signature: List[Tuple[str, int]] = sorted((f.name, f.size) for f in valid_uploads)

    process_clicked = st.button(
        "Process Documents", type="primary", disabled=not valid_uploads, width="stretch"
    )
    status_box = st.container()

# --- Processing ------------------------------------------------------------
if process_clicked:
    with st.status(f"Processing {len(valid_uploads)} document(s)…", expanded=True) as status:
        report = process_files((f.name, f.getvalue()) for f in valid_uploads)
        st.session_state["report"] = report
        st.session_state["processed_files"] = upload_signature
        for doc in report.documents:
            st.write(f"✅ {doc.source}: {doc.document.char_count:,} characters, {len(doc.chunks)} chunks")
        for name, _ in report.errors:
            st.write(f"❌ {name}")
        status.update(
            label=f"Processed {len(report.documents)} of {len(valid_uploads)} document(s)",
            state="complete" if report.documents else "error",
            expanded=False,
        )

# --- Main area -------------------------------------------------------------
st.title(APP_NAME)
st.markdown(
    "Upload your **PDF, TXT or DOCX** documents and ask questions about them. "
    "IntelliAssist AI will use semantic search and retrieval-augmented generation "
    "(RAG) with Google Gemini to provide context-aware answers with source "
    "citations, summaries, and sentiment and intent insights."
)
st.caption(
    "Project status: Phase 1. Document upload, text extraction and chunking work; "
    "search and question answering are not implemented yet."
)

if page == "Documents":
    if report is None:
        st.info("Upload documents in the sidebar and click **Process Documents**.")
    else:
        if upload_signature != st.session_state.get("processed_files"):
            st.warning("The uploaded files have changed. Click **Process Documents** to update the results.")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Documents processed", len(report.documents))
        c2.metric("Total characters", f"{report.total_chars:,}")
        c3.metric("Total chunks", report.total_chunks)
        c4.metric("Failed", len(report.errors))
        st.caption(f"Chunk size {CHUNK_SIZE} characters, overlap {CHUNK_OVERLAP}.")

        for name, message in report.errors:
            st.error(message)
        for i, item in enumerate(report.documents):
            render_document(item, key=str(i))

elif page == "Chat":
    st.subheader("Chat")
    st.info("The RAG chatbot is not implemented yet. Questions cannot be answered in this phase.")
    st.chat_input("Ask a question about your documents…", disabled=True)

else:
    st.info(f"**{page}** will be implemented in a later phase.")

# --- Status ----------------------------------------------------------------
with status_box:
    st.divider()
    st.subheader("Status")
    if settings.has_api_key:
        st.success("Gemini API key: configured")
    else:
        st.warning("Gemini API key: not set (see .env.example)")
    if settings.gemini_model:
        st.info(f"Model: {settings.gemini_model}")
    else:
        st.warning("Gemini model: not set")
    if report and report.documents:
        st.success(f"Documents processed: {len(report.documents)} · chunks: {report.total_chunks}")
    else:
        st.info("Documents processed: 0")
    st.info("Embeddings and search: not implemented yet")
