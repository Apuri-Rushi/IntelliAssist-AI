"""FAISS vector store for document chunks, with safe local persistence.

FAISS only stores vectors. This module keeps a parallel list of entries
(chunk text + metadata) where ``entries[i]`` always describes FAISS vector
``i``; every mutation re-checks that alignment.

Index: ``faiss.IndexFlatIP`` (exact search). Vectors are L2-normalised, so the
inner-product score is the cosine similarity (-1 to 1, higher = more similar).

Persistence (``data/vector_store/`` by default):

- ``index.faiss``   - the FAISS index, via ``faiss.serialize_index``.
- ``metadata.json`` - entries plus format version, model name, dimension,
  vector count and the SHA-256 of ``index.faiss``.

Both files are written atomically (temp file + ``os.replace``). On load, the
metadata is validated and the index checksum verified *before* the index is
deserialised, so mismatched, truncated or tampered files are rejected rather
than silently loaded. JSON is used instead of pickle so loading metadata
cannot execute code.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import faiss
import numpy as np

from config.settings import DEFAULT_TOP_K, EMBEDDING_DIMENSION, EMBEDDING_MODEL_NAME, VECTOR_STORE_DIR

INDEX_FILE = "index.faiss"
METADATA_FILE = "metadata.json"
FORMAT_VERSION = 1
REQUIRED_METADATA = ("source", "file_type", "page", "chunk_index")


class VectorStoreError(Exception):
    """Invalid input or unusable saved index. The message is user-facing."""


class IndexNotFoundError(VectorStoreError):
    """No saved index exists at the given location."""


@dataclass(frozen=True)
class SearchResult:
    rank: int  # 1-based
    score: float  # cosine similarity
    text: str
    metadata: Dict[str, Any]


def compute_doc_id(chunks: Sequence[Dict[str, Any]]) -> str:
    """Deterministic content-based id: identical chunk texts -> identical id."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk["text"].encode("utf-8"))
        digest.update(b"\x1f")
    return digest.hexdigest()[:16]


class VectorStore:
    def __init__(self, dimension: int = EMBEDDING_DIMENSION, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.dimension = dimension
        self.model_name = model_name
        self._index = faiss.IndexFlatIP(dimension)
        self._entries: List[Dict[str, Any]] = []

    # --- Inspection ---------------------------------------------------------

    def __len__(self) -> int:
        return int(self._index.ntotal)

    @property
    def documents(self) -> List[Dict[str, Any]]:
        """Indexed documents in insertion order: source, doc_id, file_type, chunks."""
        docs: Dict[str, Dict[str, Any]] = {}
        for entry in self._entries:
            meta = entry["metadata"]
            doc = docs.setdefault(
                meta["doc_id"],
                {"source": meta["source"], "doc_id": meta["doc_id"], "file_type": meta["file_type"], "chunks": 0},
            )
            doc["chunks"] += 1
        return list(docs.values())

    def has_document(self, doc_id: str) -> bool:
        return any(e["metadata"]["doc_id"] == doc_id for e in self._entries)

    def source_for(self, doc_id: str) -> str:
        return next(e["metadata"]["source"] for e in self._entries if e["metadata"]["doc_id"] == doc_id)

    # --- Mutation -----------------------------------------------------------

    def add_document(self, chunks: Sequence[Dict[str, Any]], vectors: np.ndarray) -> str:
        """Add all chunks of one document.

        Returns:
            ``"added"``; ``"duplicate"`` if identical content is already indexed
            (nothing changes); or ``"replaced"`` if a different version of the
            same source file was indexed (the old one is removed first).
        """
        chunks = list(chunks)
        if not chunks:
            raise VectorStoreError("No chunks to add.")
        for i, chunk in enumerate(chunks):
            _validate_entry(chunk, f"chunk {i}")
        sources = {c["metadata"]["source"] for c in chunks}
        if len(sources) != 1:
            raise VectorStoreError("add_document() expects chunks from exactly one source document.")
        vectors = self._check_vectors(vectors, rows=len(chunks))

        doc_id = compute_doc_id(chunks)
        if self.has_document(doc_id):
            return "duplicate"
        source = sources.pop()
        status = "added"
        if any(e["metadata"]["source"] == source for e in self._entries):
            self.remove_document(source)
            status = "replaced"

        self._index.add(vectors)
        self._entries.extend(
            {"text": c["text"], "metadata": {**c["metadata"], "doc_id": doc_id}} for c in chunks
        )
        self._check_alignment()
        return status

    def remove_document(self, source: str) -> int:
        """Remove every chunk of ``source`` and rebuild the index. Returns chunks removed."""
        keep = [e["metadata"]["source"] != source for e in self._entries]
        removed = keep.count(False)
        if removed == 0:
            return 0
        vectors = self._index.reconstruct_n(0, len(self)) if len(self) else np.empty((0, self.dimension))
        index = faiss.IndexFlatIP(self.dimension)
        remaining = np.ascontiguousarray(vectors[np.array(keep, dtype=bool)], dtype=np.float32)
        if len(remaining):
            index.add(remaining)
        self._index = index
        self._entries = [e for e, k in zip(self._entries, keep) if k]
        self._check_alignment()
        return removed

    def clear(self) -> None:
        self._index = faiss.IndexFlatIP(self.dimension)
        self._entries = []

    # --- Search -------------------------------------------------------------

    def search(self, query_vector: np.ndarray, top_k: int = DEFAULT_TOP_K) -> List[SearchResult]:
        """Return up to ``top_k`` most similar chunks, best first. Empty index -> []."""
        if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or top_k < 1:
            raise VectorStoreError("top_k must be a positive integer.")
        query = self._check_vectors(np.asarray(query_vector).reshape(1, -1), rows=1)
        if len(self) == 0:
            return []
        scores, ids = self._index.search(query, min(int(top_k), len(self)))
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            entry = self._entries[idx]
            results.append(SearchResult(len(results) + 1, float(score), entry["text"], dict(entry["metadata"])))
        return results

    # --- Persistence --------------------------------------------------------

    def save(self, directory: Optional[Path] = None) -> None:
        """Atomically write ``index.faiss`` and ``metadata.json`` to ``directory``."""
        self._check_alignment()
        directory = Path(directory or VECTOR_STORE_DIR)
        directory.mkdir(parents=True, exist_ok=True)
        index_bytes = faiss.serialize_index(self._index).tobytes()
        metadata = {
            "format_version": FORMAT_VERSION,
            "model_name": self.model_name,
            "dimension": self.dimension,
            "count": len(self),
            "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
            "entries": self._entries,
        }
        _atomic_write(directory / INDEX_FILE, index_bytes)
        _atomic_write(directory / METADATA_FILE, json.dumps(metadata, ensure_ascii=False).encode("utf-8"))

    @classmethod
    def load(
        cls,
        directory: Optional[Path] = None,
        model_name: str = EMBEDDING_MODEL_NAME,
        dimension: int = EMBEDDING_DIMENSION,
    ) -> "VectorStore":
        """Load and fully validate a saved index.

        Raises:
            IndexNotFoundError: neither file exists.
            VectorStoreError: files are incomplete, corrupted, mismatched, or
                were built with a different embedding model/dimension.
        """
        directory = Path(directory or VECTOR_STORE_DIR)
        index_path, meta_path = directory / INDEX_FILE, directory / METADATA_FILE
        if not index_path.exists() and not meta_path.exists():
            raise IndexNotFoundError("No saved index found.")
        if not (index_path.exists() and meta_path.exists()):
            raise VectorStoreError("Saved index is incomplete (one of its two files is missing). Rebuild the index.")

        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise VectorStoreError("Index metadata file is corrupted. Rebuild the index.") from exc
        if not isinstance(metadata, dict) or metadata.get("format_version") != FORMAT_VERSION:
            raise VectorStoreError("Index metadata has an unsupported format. Rebuild the index.")
        if metadata.get("model_name") != model_name or metadata.get("dimension") != dimension:
            raise VectorStoreError(
                f"Saved index was built with '{metadata.get('model_name')}' "
                f"({metadata.get('dimension')} dims), not '{model_name}' ({dimension} dims). Rebuild the index."
            )
        entries, count = metadata.get("entries"), metadata.get("count")
        if not isinstance(entries, list) or not isinstance(count, int) or len(entries) != count:
            raise VectorStoreError("Index metadata entry count is inconsistent. Rebuild the index.")
        for i, entry in enumerate(entries):
            _validate_entry(entry, f"saved entry {i}", require_doc_id=True)

        index_bytes = index_path.read_bytes()
        if hashlib.sha256(index_bytes).hexdigest() != metadata.get("index_sha256"):
            raise VectorStoreError(
                "Index file does not match its metadata (corrupted or partially written). Rebuild the index."
            )
        try:
            index = faiss.deserialize_index(np.frombuffer(index_bytes, dtype=np.uint8))
        except Exception as exc:
            raise VectorStoreError("Index file could not be read. Rebuild the index.") from exc
        if index.d != dimension or index.ntotal != count or index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise VectorStoreError("Index file does not match its metadata. Rebuild the index.")

        store = cls(dimension, model_name)
        store._index, store._entries = index, entries
        store._check_alignment()
        return store

    @staticmethod
    def delete_saved(directory: Optional[Path] = None) -> None:
        for name in (INDEX_FILE, METADATA_FILE):
            path = Path(directory or VECTOR_STORE_DIR) / name
            if path.exists():
                path.unlink()

    # --- Internal checks ----------------------------------------------------

    def _check_vectors(self, vectors: np.ndarray, rows: int) -> np.ndarray:
        vectors = np.asarray(vectors)
        if vectors.ndim != 2 or vectors.shape != (rows, self.dimension):
            raise VectorStoreError(
                f"Expected vectors of shape ({rows}, {self.dimension}), got {vectors.shape}."
            )
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if not np.all(np.isfinite(vectors)):
            raise VectorStoreError("Vectors contain NaN or infinite values.")
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3):
            raise VectorStoreError("Vectors must be L2-normalised for cosine similarity.")
        return vectors

    def _check_alignment(self) -> None:
        if self._index.ntotal != len(self._entries):
            raise VectorStoreError(
                f"Internal error: {self._index.ntotal} vectors but {len(self._entries)} metadata entries."
            )


def _validate_entry(entry: Any, label: str, require_doc_id: bool = False) -> None:
    if not isinstance(entry, dict) or not isinstance(entry.get("text"), str) or not entry["text"].strip():
        raise VectorStoreError(f"Invalid {label}: missing text.")
    meta = entry.get("metadata")
    required = REQUIRED_METADATA + (("doc_id",) if require_doc_id else ())
    if not isinstance(meta, dict) or any(k not in meta for k in required):
        raise VectorStoreError(f"Invalid {label}: metadata must include {', '.join(required)}.")
    if not isinstance(meta["source"], str) or not isinstance(meta["chunk_index"], int):
        raise VectorStoreError(f"Invalid {label}: bad source or chunk_index.")
    if meta["page"] is not None and not isinstance(meta["page"], int):
        raise VectorStoreError(f"Invalid {label}: page must be an integer or null.")


def _atomic_write(path: Path, data: bytes) -> None:
    """Write to a temp file in the same directory, then atomically replace ``path``."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
