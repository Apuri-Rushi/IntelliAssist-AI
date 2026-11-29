"""Batch document processing: load -> preprocess -> chunk.

Used by the Streamlit app and the tests so that both exercise the same code.
Each file is processed independently: one failing file is reported in
``ProcessingReport.errors`` and does not stop the others.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Tuple

from config.settings import CHUNK_OVERLAP, CHUNK_SIZE
from core.document_loader import DocumentLoadError, LoadedDocument, load_document
from core.text_splitter import Chunk, make_splitter, split_records


@dataclass
class ProcessedDocument:
    document: LoadedDocument
    chunks: List[Chunk]

    @property
    def source(self) -> str:
        return self.document.source


@dataclass
class ProcessingReport:
    documents: List[ProcessedDocument] = field(default_factory=list)
    errors: List[Tuple[str, str]] = field(default_factory=list)  # (filename, message)

    @property
    def total_chars(self) -> int:
        return sum(d.document.char_count for d in self.documents)

    @property
    def total_chunks(self) -> int:
        return sum(len(d.chunks) for d in self.documents)

    @property
    def all_chunks(self) -> List[Chunk]:
        return [c for d in self.documents for c in d.chunks]


def process_files(
    files: Iterable[Tuple[str, bytes]],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> ProcessingReport:
    """Load and chunk ``(filename, content)`` pairs entirely in memory."""
    splitter = make_splitter(chunk_size, chunk_overlap)
    report = ProcessingReport()
    for filename, data in files:
        try:
            document = load_document(data, filename)
        except DocumentLoadError as exc:
            report.errors.append((filename, str(exc)))
            continue
        except Exception as exc:  # unexpected: report it rather than crash the batch
            report.errors.append(
                (filename, f"Unexpected error while reading '{filename}' ({type(exc).__name__}).")
            )
            continue
        report.documents.append(ProcessedDocument(document, split_records(document.records, splitter=splitter)))
    return report
