"""Text embeddings with Sentence Transformers (CPU).

The model is loaded lazily on first use and reused afterwards. All vectors are
returned as L2-normalised ``float32`` NumPy arrays, so the inner product of two
vectors equals their cosine similarity.

The first load downloads the model (~90 MB) from Hugging Face into the local
cache; later loads work offline.
"""

from __future__ import annotations

import threading
from functools import lru_cache
from typing import Any, Callable, Optional, Sequence

import numpy as np

from config.settings import EMBEDDING_BATCH_SIZE, EMBEDDING_DIMENSION, EMBEDDING_MODEL_NAME

ProgressCallback = Callable[[int, int], None]  # (texts_done, texts_total)


class EmbeddingError(Exception):
    """Embedding failed (model unavailable, bad input or unexpected output). User-facing."""


class Embedder:
    """Lazy, reusable wrapper around a Sentence Transformers model.

    Args:
        model_name: Hugging Face model id.
        dimension: expected embedding size; output is validated against it.
        batch_size: texts per forward pass.
        model: an already-loaded model (or a test double with an ``encode``
            method). When given, nothing is downloaded or loaded.
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        dimension: int = EMBEDDING_DIMENSION,
        batch_size: int = EMBEDDING_BATCH_SIZE,
        model: Optional[Any] = None,
    ) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self.batch_size = batch_size
        self._model = model
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model(self) -> Any:
        """The underlying model, loaded on first access (thread-safe)."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._model = self._load()
        return self._model

    def _load(self) -> Any:
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.model_name, device="cpu")
        except Exception as exc:
            raise EmbeddingError(
                f"Could not load the embedding model '{self.model_name}'. The first run needs "
                f"an internet connection to download it ({type(exc).__name__})."
            ) from exc

        get_dim = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        if get_dim() != self.dimension:
            raise EmbeddingError(
                f"Model '{self.model_name}' produces {get_dim()}-dimensional vectors; "
                f"expected {self.dimension}."
            )
        return model

    def embed_texts(
        self, texts: Sequence[str], progress: Optional[ProgressCallback] = None
    ) -> np.ndarray:
        """Embed texts in batches. Returns an ``(n, dimension)`` float32 array.

        Raises:
            EmbeddingError: if ``texts`` is empty or contains an empty/non-string item.
        """
        if isinstance(texts, str):
            raise EmbeddingError("Expected a sequence of texts, got a single string.")
        texts = list(texts)
        if not texts:
            raise EmbeddingError("No texts to embed.")
        for i, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise EmbeddingError(f"Text at position {i} is empty or not a string.")

        # Encode in groups so callers can show progress; each group is batched internally.
        group = self.batch_size * 4
        parts = []
        for start in range(0, len(texts), group):
            parts.append(self._encode(texts[start:start + group]))
            if progress:
                progress(min(start + group, len(texts)), len(texts))
        return self._validate(np.vstack(parts), len(texts))

    def embed_query(self, query: str) -> np.ndarray:
        """Embed one query. Returns a ``(dimension,)`` float32 array."""
        if not isinstance(query, str) or not query.strip():
            raise EmbeddingError("Query is empty.")
        return self._validate(self._encode([query.strip()]), 1)[0]

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        try:
            return np.asarray(
                self.model.encode(
                    list(texts),
                    batch_size=self.batch_size,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
            )
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Embedding failed ({type(exc).__name__}).") from exc

    def _validate(self, vectors: np.ndarray, expected_rows: int) -> np.ndarray:
        """Check shape and values, and guarantee float32 unit vectors."""
        if vectors.ndim != 2 or vectors.shape != (expected_rows, self.dimension):
            raise EmbeddingError(
                f"Unexpected embedding shape {vectors.shape}; "
                f"expected ({expected_rows}, {self.dimension})."
            )
        vectors = vectors.astype(np.float32, copy=False)
        if not np.all(np.isfinite(vectors)):
            raise EmbeddingError("Embedding contains NaN or infinite values.")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise EmbeddingError("Embedding model returned a zero vector.")
        return np.ascontiguousarray(vectors / norms, dtype=np.float32)


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Process-wide shared embedder, so the model is loaded at most once."""
    return Embedder()
