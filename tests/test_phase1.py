"""Phase 1 tests: document loading, preprocessing, chunking and batch processing.

All test documents are generated in memory; no files on disk are required.
Run with:  python -m unittest discover -s tests -t . -v
"""

import io
import unittest
from typing import List

import docx
from pypdf import PdfReader, PdfWriter

from config.settings import CHUNK_OVERLAP, CHUNK_SIZE
from core.document_loader import (
    DocumentLoadError,
    clean_text,
    load_document,
    validate_file,
)
from core.document_processor import process_files
from core.text_splitter import make_splitter, split_records


# --- Test document builders --------------------------------------------------

def make_pdf(pages: List[str]) -> bytes:
    """Build a minimal valid PDF with one text page per entry ('' = blank page)."""
    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    n = len(pages)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(n))}] /Count {n} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>".encode()
        )
        ops = " ".join(f"({esc(line)}) Tj T*" for line in text.split("\n")) if text else ""
        stream = f"BT /F1 12 Tf 14 TL 72 720 Td {ops} ET".encode() if text else b""
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def encrypt_pdf(data: bytes, user_password: str) -> bytes:
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(data)))
    writer.encrypt(user_password=user_password, owner_password="owner-pass", algorithm="RC4-128")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def make_docx(paragraphs: List[str], table: List[List[str]] = None, trailing: str = None) -> bytes:
    document = docx.Document()
    for p in paragraphs:
        document.add_paragraph(p)
    if table:
        t = document.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for c, value in enumerate(row):
                t.cell(r, c).text = value
    if trailing:
        document.add_paragraph(trailing)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def numbered_text(words: int) -> str:
    return " ".join(f"word{i:04d}" for i in range(words))


# --- PDF ---------------------------------------------------------------------

class PdfLoaderTests(unittest.TestCase):
    def test_valid_pdf_extraction(self):
        doc = load_document(make_pdf(["Hello IntelliAssist PDF"]), "single.pdf")
        self.assertEqual(doc.file_type, "pdf")
        self.assertEqual(len(doc.records), 1)
        self.assertIn("Hello IntelliAssist PDF", doc.records[0]["text"])

    def test_multi_page_pdf_extraction(self):
        doc = load_document(make_pdf(["Alpha page", "Beta page", "Gamma page"]), "multi.pdf")
        self.assertEqual(doc.page_count, 3)
        self.assertEqual([r["text"] for r in doc.records], ["Alpha page", "Beta page", "Gamma page"])

    def test_pdf_page_metadata(self):
        doc = load_document(make_pdf(["First", "Second"]), "meta.pdf")
        self.assertEqual(
            [r["metadata"] for r in doc.records],
            [
                {"source": "meta.pdf", "file_type": "pdf", "page": 1},
                {"source": "meta.pdf", "file_type": "pdf", "page": 2},
            ],
        )

    def test_empty_pages_are_skipped_and_reported(self):
        doc = load_document(make_pdf(["Page one", "", "Page three"]), "gaps.pdf")
        self.assertEqual([r["metadata"]["page"] for r in doc.records], [1, 3])
        self.assertEqual(doc.page_count, 3)
        self.assertTrue(any("2" in w for w in doc.warnings))

    def test_pdf_without_text_raises(self):
        with self.assertRaisesRegex(DocumentLoadError, "No extractable text"):
            load_document(make_pdf(["", ""]), "scanned.pdf")

    def test_corrupted_pdf_raises(self):
        with self.assertRaisesRegex(DocumentLoadError, "not a valid PDF"):
            load_document(b"this is definitely not a pdf", "broken.pdf")

    def test_password_protected_pdf_raises(self):
        data = encrypt_pdf(make_pdf(["Secret content"]), user_password="secret")
        with self.assertRaisesRegex(DocumentLoadError, "password-protected"):
            load_document(data, "locked.pdf")

    def test_owner_password_only_pdf_is_readable(self):
        data = encrypt_pdf(make_pdf(["Readable content"]), user_password="")
        doc = load_document(data, "restricted.pdf")
        self.assertIn("Readable content", doc.text)


# --- TXT ---------------------------------------------------------------------

class TxtLoaderTests(unittest.TestCase):
    def test_valid_utf8_txt(self):
        doc = load_document("Hello — café ✓\nSecond line".encode("utf-8"), "notes.txt")
        self.assertEqual(doc.records[0]["text"], "Hello — café ✓\nSecond line")
        self.assertEqual(doc.records[0]["metadata"], {"source": "notes.txt", "file_type": "txt", "page": None})
        self.assertEqual(doc.warnings, [])

    def test_utf8_bom_is_removed(self):
        doc = load_document(b"\xef\xbb\xbfBOM text", "bom.txt")
        self.assertEqual(doc.text, "BOM text")

    def test_utf16_with_bom(self):
        doc = load_document("UTF-16 text".encode("utf-16"), "utf16.txt")
        self.assertEqual(doc.text, "UTF-16 text")

    def test_cp1252_fallback(self):
        doc = load_document("Smart “quotes” café".encode("cp1252"), "legacy.txt")
        self.assertEqual(doc.text, "Smart “quotes” café")
        self.assertTrue(doc.warnings)

    def test_empty_txt_raises(self):
        with self.assertRaisesRegex(DocumentLoadError, "empty"):
            load_document(b"", "empty.txt")

    def test_whitespace_only_txt_raises(self):
        with self.assertRaisesRegex(DocumentLoadError, "no text"):
            load_document(b"  \n\t\r\n  ", "blank.txt")

    def test_binary_file_with_txt_extension_raises(self):
        with self.assertRaisesRegex(DocumentLoadError, "binary"):
            load_document(b"\x89PNG\r\n\x1a\n\x00\x00\x00", "image.txt")


# --- DOCX --------------------------------------------------------------------

class DocxLoaderTests(unittest.TestCase):
    def test_valid_docx_extraction(self):
        doc = load_document(make_docx(["First paragraph.", "", "Second paragraph."]), "report.docx")
        self.assertEqual(doc.text, "First paragraph.\nSecond paragraph.")
        self.assertEqual(doc.records[0]["metadata"], {"source": "report.docx", "file_type": "docx", "page": None})

    def test_docx_table_extraction_in_document_order(self):
        data = make_docx(
            ["Intro before table."],
            table=[["Name", "Score"], ["Asha", "91"]],
            trailing="Text after table.",
        )
        text = load_document(data, "table.docx").text
        self.assertEqual(text, "Intro before table.\nName | Score\nAsha | 91\nText after table.")

    def test_empty_docx_raises(self):
        with self.assertRaisesRegex(DocumentLoadError, "no text"):
            load_document(make_docx([]), "empty.docx")

    def test_invalid_docx_raises(self):
        with self.assertRaisesRegex(DocumentLoadError, "not a valid DOCX"):
            load_document(b"plain bytes, not a zip", "fake.docx")


# --- Validation / invalid files ----------------------------------------------

class ValidationTests(unittest.TestCase):
    def test_unsupported_extension(self):
        with self.assertRaisesRegex(DocumentLoadError, "unsupported file type"):
            load_document(b"data", "slides.pptx")

    def test_extension_is_case_insensitive(self):
        self.assertEqual(load_document(b"Upper case", "NOTES.TXT").file_type, "txt")

    def test_size_limit(self):
        with self.assertRaisesRegex(DocumentLoadError, "limit"):
            validate_file("big.pdf", 2 * 1024 * 1024, max_mb=1)
        validate_file("ok.pdf", 1024, max_mb=1)  # no exception

    def test_path_components_are_stripped_from_source(self):
        doc = load_document(b"text", "../../secret/dir/notes.txt")
        self.assertEqual(doc.records[0]["metadata"]["source"], "notes.txt")


# --- Preprocessing -------------------------------------------------------------

class CleanTextTests(unittest.TestCase):
    def test_normalisation(self):
        raw = "  ﬁrst  line \r\n\r\n\r\n\r\nnext\tline\x00\x07  "
        self.assertEqual(clean_text(raw), "first line\n\nnext line")

    def test_paragraph_breaks_kept(self):
        self.assertEqual(clean_text("a\n\nb\nc"), "a\n\nb\nc")


# --- Chunking --------------------------------------------------------------------

class ChunkingTests(unittest.TestCase):
    def record(self, text, source="doc.pdf", page=1, file_type="pdf"):
        return {"text": text, "metadata": {"source": source, "file_type": file_type, "page": page}}

    def test_default_configuration(self):
        splitter = make_splitter()
        self.assertEqual((CHUNK_SIZE, CHUNK_OVERLAP), (1000, 150))
        self.assertEqual(splitter._chunk_size, 1000)
        self.assertEqual(splitter._chunk_overlap, 150)

    def test_chunk_generation_respects_size(self):
        chunks = split_records([self.record(numbered_text(600))])  # ~5,400 chars
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(c["text"]) <= CHUNK_SIZE for c in chunks))

    def test_short_text_is_single_chunk(self):
        chunks = split_records([self.record("short text")])
        self.assertEqual([c["text"] for c in chunks], ["short text"])

    def test_chunk_overlap(self):
        chunks = split_records([self.record(numbered_text(200))], chunk_size=200, chunk_overlap=60)
        self.assertGreater(len(chunks), 2)
        for previous, current in zip(chunks, chunks[1:]):
            prev_words, cur_words = previous["text"].split(), current["text"].split()
            shared = [w for w in cur_words if w in set(prev_words)]
            self.assertTrue(shared, "consecutive chunks should share text")
            self.assertEqual(shared, cur_words[: len(shared)], "overlap must be at the start of the next chunk")
            self.assertEqual(shared, prev_words[-len(shared):], "overlap must come from the end of the previous chunk")
            self.assertLessEqual(len(" ".join(shared)), 60)

    def test_no_overlap_when_disabled(self):
        chunks = split_records([self.record(numbered_text(200))], chunk_size=200, chunk_overlap=0)
        words = [w for c in chunks for w in c["text"].split()]
        self.assertEqual(words, numbered_text(200).split())

    def test_metadata_preserved_and_chunk_index_added(self):
        records = [
            self.record(numbered_text(150), page=1),
            self.record(numbered_text(150), page=2),
            self.record("other file", source="b.txt", page=None, file_type="txt"),
        ]
        chunks = split_records(records, chunk_size=300, chunk_overlap=50)
        a_chunks = [c for c in chunks if c["metadata"]["source"] == "doc.pdf"]
        self.assertEqual([c["metadata"]["chunk_index"] for c in a_chunks], list(range(len(a_chunks))))
        self.assertEqual({c["metadata"]["page"] for c in a_chunks}, {1, 2})
        for c in a_chunks:
            self.assertEqual(c["metadata"]["file_type"], "pdf")
        b_chunk = chunks[-1]
        self.assertEqual(b_chunk["metadata"], {"source": "b.txt", "file_type": "txt", "page": None, "chunk_index": 0})
        # Original records are not mutated
        self.assertNotIn("chunk_index", records[0]["metadata"])

    def test_extra_metadata_is_kept(self):
        record = self.record("text")
        record["metadata"]["author"] = "someone"
        self.assertEqual(split_records([record])[0]["metadata"]["author"], "someone")

    def test_empty_text_produces_no_chunks(self):
        self.assertEqual(split_records([]), [])
        self.assertEqual(split_records([self.record(""), self.record("   \n\n ")]), [])

    def test_no_empty_chunks(self):
        text = "para one\n\n\n\n" + "\n\n".join(["x" * 50] * 30)
        chunks = split_records([self.record(text)], chunk_size=120, chunk_overlap=20)
        self.assertTrue(all(c["text"].strip() for c in chunks))

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            make_splitter(100, 100)
        with self.assertRaises(ValueError):
            make_splitter(0, 0)


# --- Batch processing ------------------------------------------------------------

class ProcessFilesTests(unittest.TestCase):
    def test_multiple_documents(self):
        files = [
            ("guide.pdf", make_pdf(["PDF page one text", "PDF page two text"])),
            ("notes.txt", numbered_text(400).encode()),
            ("report.docx", make_docx(["DOCX body"], table=[["k", "v"]])),
        ]
        report = process_files(files)
        self.assertEqual(report.errors, [])
        self.assertEqual([d.source for d in report.documents], ["guide.pdf", "notes.txt", "report.docx"])
        self.assertEqual(report.total_chars, sum(d.document.char_count for d in report.documents))
        self.assertEqual(report.total_chunks, len(report.all_chunks))
        self.assertGreater(len(report.documents[1].chunks), 1)  # 3,600-char TXT is split
        pdf_pages = [c["metadata"]["page"] for c in report.documents[0].chunks]
        self.assertEqual(pdf_pages, [1, 2])

    def test_failures_do_not_stop_other_files(self):
        files = [
            ("good.txt", b"good content"),
            ("bad.pdf", b"garbage"),
            ("empty.txt", b""),
            ("unsupported.exe", b"MZ"),
        ]
        report = process_files(files)
        self.assertEqual([d.source for d in report.documents], ["good.txt"])
        self.assertEqual([name for name, _ in report.errors], ["bad.pdf", "empty.txt", "unsupported.exe"])
        self.assertTrue(all(message for _, message in report.errors))

    def test_custom_chunk_configuration(self):
        report = process_files([("n.txt", numbered_text(100).encode())], chunk_size=100, chunk_overlap=10)
        self.assertTrue(all(len(c["text"]) <= 100 for c in report.all_chunks))


# --- Streamlit integration ------------------------------------------------------

class AppResultsTest(unittest.TestCase):
    def test_app_displays_processing_results(self):
        from streamlit.testing.v1 import AppTest

        from config.settings import PROJECT_ROOT

        report = process_files([
            ("guide.pdf", make_pdf(["Alpha", "Beta"])),
            ("bad.pdf", b"garbage"),
        ])
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
        at.session_state["report"] = report
        at.run(timeout=30)
        self.assertFalse(at.exception)
        metrics = {m.label: m.value for m in at.metric}
        self.assertEqual(metrics["Documents processed"], "1")
        self.assertEqual(metrics["Total chunks"], "2")
        self.assertEqual(metrics["Failed"], "1")
        self.assertTrue(any("not a valid PDF" in e.value for e in at.error))
        self.assertEqual(len(at.expander), 1)


if __name__ == "__main__":
    unittest.main()
