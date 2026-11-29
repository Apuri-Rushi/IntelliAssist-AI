"""Load PDF, TXT and DOCX files and extract preprocessed text with metadata.

All loaders work on in-memory bytes (nothing is written to disk) and return a
:class:`LoadedDocument` whose ``records`` share one structure::

    {"text": "...", "metadata": {"source": "file.pdf", "file_type": "pdf", "page": 1}}

PDFs produce one record per page that has text (``page`` is the 1-based page
number). TXT and DOCX produce a single record with ``page=None``.

Problems that prevent loading raise :class:`DocumentLoadError` with a message
that is safe to show users. Partial problems (e.g. unreadable PDF pages) are
reported in ``LoadedDocument.warnings`` rather than silently ignored.
"""

from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, TypedDict

from config.settings import MAX_UPLOAD_MB, SUPPORTED_EXTENSIONS


class DocumentLoadError(Exception):
    """A document could not be loaded. The message is user-facing."""


class DocumentMetadata(TypedDict):
    source: str
    file_type: str
    page: Optional[int]


class DocumentRecord(TypedDict):
    text: str
    metadata: DocumentMetadata


@dataclass
class LoadedDocument:
    """The result of loading one file."""

    source: str
    file_type: str
    records: List[DocumentRecord]
    warnings: List[str] = field(default_factory=list)
    page_count: Optional[int] = None  # total PDF pages, including empty ones

    @property
    def text(self) -> str:
        return "\n\n".join(r["text"] for r in self.records)

    @property
    def char_count(self) -> int:
        return sum(len(r["text"]) for r in self.records)


# --- Validation ---------------------------------------------------------------

def get_extension(filename: str) -> str:
    """Lower-case extension without the dot: 'Report.PDF' -> 'pdf'."""
    return Path(filename).suffix.lower().lstrip(".")


def validate_file(filename: str, size_bytes: int, max_mb: float = MAX_UPLOAD_MB) -> None:
    """Check extension and size before reading the content.

    Raises:
        DocumentLoadError: if the file type is unsupported, the file is empty,
            or it exceeds ``max_mb``.
    """
    name = Path(filename).name
    if get_extension(name) not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(f".{e}" for e in SUPPORTED_EXTENSIONS)
        raise DocumentLoadError(f"'{name}': unsupported file type. Allowed types: {allowed}.")
    if size_bytes == 0:
        raise DocumentLoadError(f"'{name}' is empty (0 bytes).")
    if size_bytes > max_mb * 1024 * 1024:
        raise DocumentLoadError(
            f"'{name}' is {size_bytes / 1024 / 1024:.1f} MB, above the {max_mb:g} MB limit."
        )


# --- Preprocessing ------------------------------------------------------------

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]")


def clean_text(text: str) -> str:
    """Normalise extracted text without changing its meaning.

    - Unicode NFKC normalisation (e.g. PDF ligatures 'ﬁ' -> 'fi', non-breaking
      spaces -> spaces).
    - Unified line endings; form feeds become line breaks.
    - Control characters removed.
    - Runs of spaces/tabs collapsed; spaces around line breaks trimmed.
    - At most one blank line between paragraphs.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _record(text: str, source: str, file_type: str, page: Optional[int] = None) -> DocumentRecord:
    return {"text": text, "metadata": {"source": source, "file_type": file_type, "page": page}}


# --- Format loaders -----------------------------------------------------------

def load_pdf(data: bytes, source: str) -> LoadedDocument:
    """Extract text page by page, keeping original page numbers."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:
        raise DocumentLoadError(
            f"'{source}' is not a valid PDF or is corrupted ({type(exc).__name__})."
        ) from exc

    if reader.is_encrypted:
        try:
            decrypted = bool(reader.decrypt(""))  # PDFs with only an owner password open with ""
        except Exception:  # unsupported algorithm or missing crypto backend
            decrypted = False
        if not decrypted:
            raise DocumentLoadError(
                f"'{source}' is password-protected. Remove the password and upload it again."
            )

    try:
        pages = list(reader.pages)
    except Exception as exc:
        raise DocumentLoadError(f"'{source}': the PDF page structure is corrupted.") from exc
    if not pages:
        raise DocumentLoadError(f"'{source}' contains no pages.")

    records: List[DocumentRecord] = []
    empty: List[int] = []
    failed: List[int] = []
    for number, page in enumerate(pages, start=1):
        try:
            text = clean_text(page.extract_text() or "")
        except Exception:
            failed.append(number)
            continue
        if text:
            records.append(_record(text, source, "pdf", number))
        else:
            empty.append(number)

    warnings: List[str] = []
    if failed:
        warnings.append(f"Text could not be extracted from page(s) {_ranges(failed)}.")
    if empty and records:
        warnings.append(
            f"Page(s) {_ranges(empty)} contain no extractable text "
            "(blank or scanned images; OCR is not supported)."
        )
    if not records:
        raise DocumentLoadError(
            f"No extractable text found in '{source}'. It may be a scanned/image-only "
            "PDF; OCR is not supported."
        )
    return LoadedDocument(source, "pdf", records, warnings, page_count=len(pages))


def load_txt(data: bytes, source: str) -> LoadedDocument:
    """Decode a text file: UTF-8 (with or without BOM), UTF-16 (with BOM),
    then Windows-1252, then Latin-1 as a last resort."""
    warnings: List[str] = []
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            raw = data.decode("utf-16")
        except UnicodeDecodeError as exc:
            raise DocumentLoadError(f"'{source}' has a UTF-16 marker but invalid content.") from exc
    else:
        if b"\x00" in data:
            raise DocumentLoadError(f"'{source}' appears to be a binary file, not plain text.")
        try:
            raw = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                raw = data.decode("cp1252")
                warnings.append("File is not UTF-8; decoded as Windows-1252.")
            except UnicodeDecodeError:
                raw = data.decode("latin-1")
                warnings.append("File encoding not recognised; decoded as Latin-1. "
                                "Some characters may display incorrectly.")

    text = clean_text(raw)
    if not text:
        raise DocumentLoadError(f"'{source}' contains no text.")
    return LoadedDocument(source, "txt", [_record(text, source, "txt")], warnings)


def load_docx(data: bytes, source: str) -> LoadedDocument:
    """Extract paragraphs and tables in document order.

    Table rows are rendered as ``cell | cell | cell``. Headers, footers,
    text boxes and embedded images are not extracted.
    """
    import docx
    from docx.table import Table

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:  # BadZipFile, PackageNotFoundError, KeyError, ...
        raise DocumentLoadError(
            f"'{source}' is not a valid DOCX file or is corrupted. "
            "(Legacy .doc files are not supported; save as .docx.)"
        ) from exc

    blocks: List[str] = []
    for item in document.iter_inner_content():
        if isinstance(item, Table):
            blocks.extend(_table_rows(item))
        elif item.text.strip():
            blocks.append(item.text)

    text = clean_text("\n".join(blocks))
    if not text:
        raise DocumentLoadError(f"'{source}' contains no text.")
    return LoadedDocument(source, "docx", [_record(text, source, "docx")])


def _table_rows(table) -> List[str]:
    rows: List[str] = []
    for row in table.rows:
        cells: List[str] = []
        for cell in row.cells:
            value = " ".join(cell.text.split())
            # Merged cells are returned once per grid column; keep one copy.
            if value and (not cells or cells[-1] != value):
                cells.append(value)
        if cells:
            rows.append(" | ".join(cells))
    return rows


_LOADERS = {"pdf": load_pdf, "txt": load_txt, "docx": load_docx}


def load_document(data: bytes, filename: str) -> LoadedDocument:
    """Validate and load a document from raw bytes, choosing the loader by extension.

    Raises:
        DocumentLoadError: for any validation or extraction failure.
    """
    source = Path(filename).name
    validate_file(source, len(data))
    return _LOADERS[get_extension(source)](data, source)


def _ranges(numbers: List[int]) -> str:
    """Compress page numbers for messages: [1, 2, 3, 7] -> '1-3, 7'."""
    parts: List[str] = []
    start = prev = numbers[0]
    for n in numbers[1:]:
        if n == prev + 1:
            prev = n
            continue
        parts.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = n
    parts.append(f"{start}-{prev}" if start != prev else str(start))
    return ", ".join(parts)
