"""IntelliAssist AI - Streamlit entry point.

Run with:  streamlit run app.py

Phase 0: UI shell only. No AI functionality is wired up yet.
"""

import streamlit as st

from config.settings import SUPPORTED_EXTENSIONS, get_settings

APP_NAME = "IntelliAssist AI"
TAGLINE = "Smart Document AI Assistant"

st.set_page_config(page_title=APP_NAME, page_icon="📄", layout="wide")

settings = get_settings()

# --- Sidebar ---------------------------------------------------------------
with st.sidebar:
    st.title(f"📄 {APP_NAME}")
    st.caption(TAGLINE)

    page = st.radio(
        "Navigation",
        ["Chat with documents", "Summarise", "Insights"],
        help="Sections become functional in later phases.",
    )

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
    st.info("Document pipeline: not implemented yet (Phase 0)")

# --- Main area -------------------------------------------------------------
st.title(APP_NAME)
st.markdown(
    "Upload your **PDF, TXT or DOCX** documents and ask questions about them. "
    "IntelliAssist AI will use semantic search and retrieval-augmented generation "
    "(RAG) with Google Gemini to provide context-aware answers with source "
    "citations, summaries, and sentiment and intent insights."
)
st.caption(
    "Project status: Phase 0 (foundation). The interface below is a placeholder; "
    "no documents are processed and no answers are generated yet."
)

if page != "Chat with documents":
    st.info(f"**{page}** will be implemented in a later phase.")
    st.stop()

upload_col, chat_col = st.columns([1, 2], gap="large")

with upload_col:
    st.subheader("Documents")
    st.file_uploader(
        "Upload documents",
        type=list(SUPPORTED_EXTENSIONS),
        accept_multiple_files=True,
        disabled=True,
        help="Document upload is enabled in Phase 1.",
    )
    st.caption("Upload is disabled until document processing is implemented.")

with chat_col:
    st.subheader("Chat")
    st.info("The RAG chatbot is not implemented yet. Questions cannot be answered in this phase.")
    st.chat_input("Ask a question about your documents…", disabled=True)
