"""Semantic retrieval: index Phase 1 chunks and search them by meaning.

Workflow for a query: validate -> embed (normalised) -> FAISS inner-product
search -> top-k chunks with text, metadata and cosine similarity score.
This module performs retrieval only; it does not generate answers.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

from config.settings import DEFAULT_TOP_K, MAX_TOP_K
from core.embeddings import Embedder, ProgressCallback
from core.text_splitter import Chunk
from core.vector_store import SearchResult, VectorStore, compute_doc_id

MIN_QUERY_CHARS = 2
MAX_QUERY_CHARS = 1000


class InvalidQueryError(ValueError):
    """The search query or parameters are invalid. The message is user-facing."""


def validate_query(query: object, top_k: object = DEFAULT_TOP_K) -> str:
    """Return the stripped query, or raise :class:`InvalidQueryError`."""
    if not isinstance(query, str):
        raise InvalidQueryError("Query must be text.")
    query = query.strip()
    if len(query) < MIN_QUERY_CHARS:
        raise InvalidQueryError("Please enter a search query (at least 2 characters).")
    if len(query) > MAX_QUERY_CHARS:
        raise InvalidQueryError(f"Query is too long (maximum {MAX_QUERY_CHARS} characters).")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
        raise InvalidQueryError(f"top_k must be an integer between 1 and {MAX_TOP_K}.")
    return query


class SemanticRetriever:
    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        if embedder.dimension != store.dimension:
            raise ValueError("Embedder and vector store dimensions differ.")
        self.embedder = embedder
        self.store = store

    def index_chunks(
        self, chunks: Iterable[Chunk], progress: Optional[ProgressCallback] = None
    ) -> Dict[str, str]:
        """Embed and index chunks, grouped by source document.

        Documents whose content is already indexed are skipped without being
        re-embedded. Returns ``{source: "added" | "replaced" | "duplicate"}``.
        """
        by_source: Dict[str, List[Chunk]] = {}
        for chunk in chunks:
            by_source.setdefault(chunk["metadata"]["source"], []).append(chunk)

        to_embed = {s: c for s, c in by_source.items() if not self.store.has_document(compute_doc_id(c))}
        statuses = {s: "duplicate" for s in by_source if s not in to_embed}
        total = sum(len(c) for c in to_embed.values())
        done = 0
        for source, doc_chunks in to_embed.items():
            offset = done

            def report(n: int, _total: int, offset: int = offset) -> None:
                if progress:
                    progress(offset + n, total)

            vectors = self.embedder.embed_texts([c["text"] for c in doc_chunks], progress=report)
            statuses[source] = self.store.add_document(doc_chunks, vectors)
            done += len(doc_chunks)
        return {s: statuses[s] for s in by_source}  # preserve input order

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> List[SearchResult]:
        """Top-k chunks most similar to ``query``. Returns [] if the index is empty."""
        query = validate_query(query, top_k)
        if len(self.store) == 0:
            return []
        return self.store.search(self.embedder.embed_query(query), top_k)
