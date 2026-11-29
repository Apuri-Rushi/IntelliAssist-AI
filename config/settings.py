"""Centralised, secret-safe application settings.

Values are read from environment variables, optionally populated from a local
`.env` file. The API key is never printed: it is excluded from ``repr`` and
only exposed through :meth:`Settings.require_api_key`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"

SUPPORTED_EXTENSIONS = ("pdf", "txt", "docx")
# Keep in sync with server.maxUploadSize in .streamlit/config.toml
MAX_UPLOAD_MB = 20

# Text chunking defaults (characters). Overridable per call.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Embeddings (CPU). Vectors are L2-normalised so inner product == cosine similarity.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
EMBEDDING_BATCH_SIZE = 32

# Semantic search
DEFAULT_TOP_K = 5
MAX_TOP_K = 20

# Values copied verbatim from .env.example are treated as "not configured".
_PLACEHOLDERS = {"", "your_api_key_here", "your_selected_model"}


def _clean(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    value = value.strip()
    return None if value in _PLACEHOLDERS else value


@dataclass(frozen=True)
class Settings:
    gemini_model: Optional[str]
    _gemini_api_key: Optional[str] = field(default=None, repr=False)

    @property
    def has_api_key(self) -> bool:
        return self._gemini_api_key is not None

    @property
    def is_configured(self) -> bool:
        return self.has_api_key and self.gemini_model is not None

    def require_api_key(self) -> str:
        """Return the API key, or raise if it is missing. Never log the result."""
        if self._gemini_api_key is None:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        return self._gemini_api_key


def load_settings(env_file: Optional[Path] = None) -> Settings:
    """Load settings from the environment (and `.env`, if present).

    Existing environment variables take precedence over `.env` values.
    """
    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)
    return Settings(
        gemini_model=_clean(os.getenv("GEMINI_MODEL")),
        _gemini_api_key=_clean(os.getenv("GEMINI_API_KEY")),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings for application use."""
    return load_settings()
