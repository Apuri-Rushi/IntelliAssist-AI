# IntelliAssist AI – Smart Document AI Assistant

> **Status: Phase 2 – semantic search.** Document processing (PDF/TXT/DOCX), embeddings,
> a persistent FAISS vector index and semantic search work. **The Gemini-powered RAG
> chatbot, summarisation and sentiment/intent analysis are not implemented yet.** See
> [Development phases](#development-phases).

## Overview

IntelliAssist AI is an AI-powered assistant that lets users upload their own documents
(PDF, TXT, DOCX) and ask questions about them. It combines NLP, vector embeddings and a
Retrieval-Augmented Generation (RAG) architecture to produce context-aware answers with
source citations, along with document summaries and sentiment/intent insights.

This is the Major Capstone Project for the LaunchED Global Artificial Intelligence internship.

## Problem statement

Students and businesses struggle to manage and search information spread across PDFs,
notes and documents. Existing AI tools are often expensive or lack understanding of a
user's own custom documents.

## Proposed solution

A locally run web application in which a user:

1. Uploads documents (PDF / TXT / DOCX).
2. The system extracts and cleans the text, splits it into chunks, embeds each chunk and
   indexes it in a FAISS vector store.
3. For each question, the most relevant chunks are retrieved by semantic search and
   passed to Google Gemini, which answers **only from the retrieved context** and cites
   its sources.
4. Additional tools provide document summarisation, sentiment analysis and query intent
   classification, with conversation history kept for the session.

## Technology stack

| Layer | Technology |
|---|---|
| Language | Python 3.10.11 |
| Frontend | Streamlit |
| LLM | Google Gemini API (`google-genai`) |
| Orchestration | LangChain |
| Embeddings | Sentence Transformers (CPU-compatible models) |
| Vector database | FAISS (`faiss-cpu`) |
| Document parsing | PyPDF, python-docx |
| Configuration | python-dotenv |

No GPU is required. Embedding models are chosen to run on CPU.

## Architecture

```
            ┌────────────────────────── Streamlit UI (app.py) ──────────────────────────┐
            │  upload  │  chat + citations  │  summarise  │  insights  │  status         │
            └────┬─────────────┬──────────────────┬─────────────┬──────────────────────┘
                 │             │                  │             │
   core/document_loader   core/rag_pipeline   features/      features/sentiment
                 │             │   ▲           summarizer     features/intent
   core/text_splitter          │   │                │             │
                 │             ▼   │                └──── core/llm (Gemini) ◄──┘
   core/embeddings ──► core/vector_store (FAISS, data/vector_store/)
                                     utils/chat_history (session conversation log)
                    config/settings  (env vars, paths – no hard-coded secrets)
```

### Document processing (Phase 1)

```
uploaded bytes ─► validate (type, size) ─► load_pdf / load_txt / load_docx ─► clean_text
              ─► records  {"text", "metadata": {source, file_type, page}}
              ─► RecursiveCharacterTextSplitter (1000 chars, 150 overlap)
              ─► chunks   {"text", "metadata": {source, file_type, page, chunk_index}}
```

- **PDF:** one record per page with its original page number. Blank or scanned pages
  are skipped and listed in a warning. Corrupted and password-protected files give a
  clear error.
- **TXT:** UTF-8 (with or without a BOM) and UTF-16 with a BOM, with fallback to
  Windows-1252 and then Latin-1. Empty and binary files are rejected.
- **DOCX:** paragraphs and tables in document order. Table rows become
  `cell | cell`.
- Uploads are processed **in memory** and are not saved to disk. The limit is 20 MB
  per file.
- Chunk size and overlap are set in `config/settings.py` and can be overridden per call.

### Embeddings and semantic search (Phase 2)

```
chunks ─► Embedder (all-MiniLM-L6-v2, CPU, batched, L2-normalised, 384-dim)
       ─► VectorStore: faiss.IndexFlatIP  +  aligned metadata list (entries[i] ↔ vector i)
       ─► save: data/vector_store/index.faiss + metadata.json (atomic, checksummed)

query ─► validate ─► embed ─► FAISS top-k ─► {text, source, page, chunk_index, cosine score}
```

- **Model:** `sentence-transformers/all-MiniLM-L6-v2`. It is loaded lazily, once per
  process. The first use downloads it (~90 MB) to the Hugging Face cache, and later
  runs work offline.
- **Similarity:** vectors are normalised, so the FAISS inner product is the cosine
  similarity. Search is exact rather than approximate.
- **Multiple documents:** each document gets a content-based `doc_id`.
  - Re-indexing identical content is skipped without re-embedding.
  - A changed file with the same name replaces its old version.
  - Documents can be removed individually, and the index is rebuilt to keep vectors
    and metadata aligned.
- **Persistence:** the metadata is stored as JSON, never pickle.
  - Before FAISS reads the index file, the loader checks the format version, model
    name, dimension, entry count, entry schema and the SHA-256 of the index file.
  - Corrupted or mismatched files are rejected with a "rebuild the index" message.
- **Privacy:** original files are never saved. The index **does** store chunk text so
  that results can be shown; use **Clear index** in the app to delete it.
  `data/vector_store/` is git-ignored.

### Project structure

```
IntelliAssist-AI/
├── app.py                  # Streamlit entry point
├── requirements.txt
├── .env.example            # template for local secrets (copy to .env)
├── config/settings.py      # environment-based settings
├── .streamlit/config.toml  # Streamlit server settings (upload size limit)
├── core/                   # loading, chunking, processing, embeddings, vector store, retriever, LLM, RAG
├── evaluation/             # retrieval test set, evaluation script and results
├── features/               # summariser, sentiment, intent
├── utils/chat_history.py   # conversation history
├── data/uploads/           # uploaded files (git-ignored)
├── data/vector_store/      # FAISS index (git-ignored)
├── docs/reference/         # project brief & submission guidelines (local only)
├── sample_documents/       # sample documents for testing/demo
└── tests/
```

## Installation (Windows)

Prerequisites: Python 3.10.x and Git.

```powershell
git clone <your-repository-url> IntelliAssist-AI
cd IntelliAssist-AI

py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Environment configuration

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set:

| Variable | Description |
|---|---|
| `GEMINI_API_KEY` | Your Google Gemini API key (from Google AI Studio). |
| `GEMINI_MODEL` | The Gemini model name to use. |

`.env` is git-ignored. Never commit it or paste the key into code. The application never
displays the key; the sidebar only shows whether it is configured.

## Running locally

```powershell
streamlit run app.py
```

Then open http://localhost:8501, upload documents in the sidebar and click
**Process Documents**. The **Documents** page shows totals, a preview of the
extracted text and a browser for the chunks and their metadata. On the
**Semantic Search** page, click **Index processed documents**, then search in natural
language.

Evaluate retrieval on the reference PDFs (they must be in `docs/reference/`):

```powershell
python -m evaluation.evaluate_retrieval
```

The results are written to
[evaluation/retrieval_results.md](evaluation/retrieval_results.md).

Run the tests:

```powershell
python -m unittest discover -s tests -t . -v
```

## Planned features

- [x] Document upload (PDF / TXT / DOCX)
- [x] Text extraction and preprocessing
- [x] Chunking with source/page metadata
- [x] Embedding generation (Sentence Transformers, CPU)
- [x] FAISS vector store with persistence
- [x] Semantic search with similarity scores
- [ ] RAG chatbot using Gemini
- [ ] Context-aware answers with source citations
- [ ] Document summarisation
- [ ] Sentiment analysis
- [ ] Intent classification
- [ ] Conversation history
- [x] Streamlit interface shell

## Development phases

| Phase | Scope | Status |
|---|---|---|
| 0 | Project foundation: structure, config, security, UI shell, README | ✅ Done |
| 1 | Document upload, text extraction, preprocessing and chunking | ✅ Done |
| 2 | Embeddings and FAISS vector store, semantic search | ✅ Done |
| 3 | Gemini integration, RAG chatbot, citations, conversation history | Planned |
| 4 | Document summarisation | Planned |
| 5 | Sentiment and intent analysis | Planned |
| 6 | Testing, evaluation, deployment (Streamlit Cloud / Render) | Planned |

## Project deliverables

GitHub repository · PPT presentation · demo video · evaluation report · final project report.
