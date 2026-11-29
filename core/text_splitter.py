"""Split document records into overlapping chunks, preserving metadata.

Uses LangChain's ``RecursiveCharacterTextSplitter``, which prefers to break on
paragraph, then line, then word boundaries. Each chunk keeps every metadata
field of its source record and adds ``chunk_index`` (0-based, sequential across
all pages of the same source file)::

    {"text": "...", "metadata": {"source": "a.pdf", "file_type": "pdf",
                                 "page": 3, "chunk_index": 7}}
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, TypedDict

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import CHUNK_OVERLAP, CHUNK_SIZE
from core.document_loader import DocumentRecord


class Chunk(TypedDict):
    text: str
    metadata: Dict[str, Any]


def make_splitter(chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> RecursiveCharacterTextSplitter:
    """Build a character-based splitter, validating the configuration."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )


def split_records(
    records: Iterable[DocumentRecord],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    splitter: Optional[RecursiveCharacterTextSplitter] = None,
) -> List[Chunk]:
    """Chunk records in order. Empty or whitespace-only text yields no chunks.

    Chunks never span two records, so each chunk maps to exactly one PDF page.
    """
    splitter = splitter or make_splitter(chunk_size, chunk_overlap)
    chunks: List[Chunk] = []
    next_index: Dict[str, int] = {}

    for record in records:
        text = record.get("text") or ""
        if not text.strip():
            continue
        metadata = dict(record.get("metadata") or {})
        source = str(metadata.get("source", ""))
        for piece in splitter.split_text(text):
            piece = piece.strip()
            if not piece:
                continue
            index = next_index.get(source, 0)
            next_index[source] = index + 1
            chunks.append({"text": piece, "metadata": {**metadata, "chunk_index": index}})
    return chunks
