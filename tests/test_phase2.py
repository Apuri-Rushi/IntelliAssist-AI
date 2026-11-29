"""Phase 2 tests: embeddings, FAISS vector store, persistence and semantic search.

Unit tests use a deterministic fake embedding model and synthetic vectors, so
they need no internet access and never download a model. A separate
integration test uses the real model only if it is already in the local cache.

Run with:  python -m unittest discover -s tests -t . -v
"""

import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path
from typing import List
from unittest import mock

import numpy as np

from config.settings import EMBEDDING_DIMENSION, EMBEDDING_MODEL_NAME, PROJECT_ROOT
from core.embeddings import Embedder, EmbeddingError
from core.retriever import InvalidQueryError, SemanticRetriever, validate_query
from core.vector_store import (
    INDEX_FILE,
    METADATA_FILE,
    IndexNotFoundError,
    VectorStore,
    VectorStoreError,
    compute_doc_id,
)

DIM = EMBEDDING_DIMENSION


# --- Test doubles and helpers -------------------------------------------------

class FakeModel:
    """Deterministic bag-of-words hashing 'embedding' with the real model's interface."""

    def __init__(self, dim: int = DIM, scale: float = 1.0):
        self.dim, self.scale = dim, scale
        self.calls = 0
        self.texts_encoded = 0

    def get_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True,
               show_progress_bar=False):
        self.calls += 1
        self.texts_encoded += len(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                out[i, int(hashlib.md5(word.encode()).hexdigest(), 16) % (self.dim - 1)] += 1.0
            out[i, -1] = 0.01  # never a zero vector
        return out * self.scale  # deliberately not normalised when scale != 1


def unit_vectors(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, DIM)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def make_chunks(source: str, texts: List[str], file_type: str = "pdf", page_start: int = 1) -> List[dict]:
    return [
        {"text": t, "metadata": {"source": source, "file_type": file_type,
                                 "page": (page_start + i) if file_type == "pdf" else None, "chunk_index": i}}
        for i, t in enumerate(texts)
    ]


def fake_retriever(store: VectorStore = None):
    model = FakeModel()
    return SemanticRetriever(Embedder(model=model), store or VectorStore()), model


# --- 1-5: Embeddings ------------------------------------------------------------

class EmbeddingModelLoadingTests(unittest.TestCase):
    def test_model_is_loaded_lazily_once_on_cpu(self):
        with mock.patch("sentence_transformers.SentenceTransformer", return_value=FakeModel()) as cls:
            embedder = Embedder()
            self.assertFalse(embedder.is_loaded)
            cls.assert_not_called()
            embedder.embed_query("first")
            embedder.embed_texts(["second", "third"])
            cls.assert_called_once_with(EMBEDDING_MODEL_NAME, device="cpu")
            self.assertTrue(embedder.is_loaded)

    def test_load_failure_is_reported_clearly(self):
        with mock.patch("sentence_transformers.SentenceTransformer", side_effect=OSError("offline")):
            with self.assertRaisesRegex(EmbeddingError, "Could not load the embedding model"):
                Embedder().embed_query("hello")

    def test_wrong_model_dimension_is_rejected(self):
        with mock.patch("sentence_transformers.SentenceTransformer", return_value=FakeModel(dim=768)):
            with self.assertRaisesRegex(EmbeddingError, "768"):
                Embedder().embed_query("hello")

    def test_shared_embedder_is_reused(self):
        from core.embeddings import get_embedder
        self.assertIs(get_embedder(), get_embedder())


class EmbeddingOutputTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.embedder = Embedder(model=self.model)

    def test_dimensions_and_dtype(self):
        vectors = self.embedder.embed_texts(["alpha", "beta", "gamma"])
        self.assertEqual(vectors.shape, (3, 384))
        self.assertEqual(vectors.dtype, np.float32)
        query = self.embedder.embed_query("alpha")
        self.assertEqual(query.shape, (384,))

    def test_batch_generation_and_progress(self):
        embedder = Embedder(model=self.model, batch_size=32)  # groups of 128 texts
        seen = []
        vectors = embedder.embed_texts([f"text {i}" for i in range(300)], progress=lambda d, t: seen.append((d, t)))
        self.assertEqual(vectors.shape, (300, 384))
        self.assertEqual(self.model.calls, 3)
        self.assertEqual(seen, [(128, 300), (256, 300), (300, 300)])

    def test_empty_input_is_rejected(self):
        for bad in ([], [""], ["ok", "   "], [None], "a single string"):
            with self.subTest(bad=bad), self.assertRaises(EmbeddingError):
                self.embedder.embed_texts(bad)
        for bad in ("", "   ", None):
            with self.subTest(query=bad), self.assertRaises(EmbeddingError):
                self.embedder.embed_query(bad)
        self.assertEqual(self.model.calls, 0)

    def test_embeddings_are_normalised(self):
        embedder = Embedder(model=FakeModel(scale=7.5))  # model output not unit length
        norms = np.linalg.norm(embedder.embed_texts(["one two", "three"]), axis=1)
        np.testing.assert_allclose(norms, 1.0, rtol=1e-5)
        self.assertAlmostEqual(float(np.linalg.norm(embedder.embed_query("one"))), 1.0, places=5)

    def test_invalid_model_output_is_rejected(self):
        wrong_shape = mock.Mock(encode=mock.Mock(return_value=np.ones((1, 10), dtype=np.float32)))
        with self.assertRaisesRegex(EmbeddingError, "shape"):
            Embedder(model=wrong_shape).embed_query("x")
        nan = np.full((1, DIM), np.nan, dtype=np.float32)
        with self.assertRaisesRegex(EmbeddingError, "NaN"):
            Embedder(model=mock.Mock(encode=mock.Mock(return_value=nan))).embed_query("x")


# --- 6-12, 16, 18: Vector store -------------------------------------------------

class VectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.store = VectorStore()
        self.chunks = make_chunks("a.pdf", [f"chunk number {i}" for i in range(10)])
        self.vectors = unit_vectors(10)

    def test_index_creation(self):
        self.assertEqual(len(self.store), 0)
        self.assertEqual(self.store.dimension, 384)
        self.assertEqual(self.store.documents, [])

    def test_adding_vectors(self):
        self.assertEqual(self.store.add_document(self.chunks, self.vectors), "added")
        self.assertEqual(len(self.store), 10)
        self.assertEqual(self.store.documents[0]["chunks"], 10)

    def test_similarity_search_returns_best_match_first(self):
        self.store.add_document(self.chunks, self.vectors)
        results = self.store.search(self.vectors[4], top_k=5)
        self.assertEqual(results[0].text, "chunk number 4")
        self.assertAlmostEqual(results[0].score, 1.0, places=5)
        scores = [r.score for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual([r.rank for r in results], [1, 2, 3, 4, 5])

    def test_top_k(self):
        self.store.add_document(self.chunks, self.vectors)
        self.assertEqual(len(self.store.search(self.vectors[0], top_k=3)), 3)
        self.assertEqual(len(self.store.search(self.vectors[0], top_k=50)), 10)  # capped at index size
        for bad in (0, -1, 2.5, True):
            with self.subTest(top_k=bad), self.assertRaises(VectorStoreError):
                self.store.search(self.vectors[0], top_k=bad)

    def test_metadata_preserved(self):
        self.store.add_document(self.chunks, self.vectors)
        result = self.store.search(self.vectors[7], top_k=1)[0]
        expected = {**self.chunks[7]["metadata"], "doc_id": compute_doc_id(self.chunks)}
        self.assertEqual(result.metadata, expected)
        self.assertEqual(result.metadata["page"], 8)
        result.metadata["source"] = "mutated"  # results are copies
        self.assertEqual(self.store.search(self.vectors[7], top_k=1)[0].metadata["source"], "a.pdf")

    def test_multiple_documents(self):
        other = make_chunks("b.txt", ["text one", "text two"], file_type="txt")
        self.store.add_document(self.chunks, self.vectors)
        self.store.add_document(other, unit_vectors(2, seed=1))
        self.assertEqual([d["source"] for d in self.store.documents], ["a.pdf", "b.txt"])
        self.assertEqual(len(self.store), 12)
        hit = self.store.search(unit_vectors(2, seed=1)[1], top_k=1)[0]
        self.assertEqual((hit.metadata["source"], hit.metadata["page"], hit.text), ("b.txt", None, "text two"))

    def test_duplicate_and_replacement_handling(self):
        self.store.add_document(self.chunks, self.vectors)
        self.assertEqual(self.store.add_document(self.chunks, self.vectors), "duplicate")
        self.assertEqual(len(self.store), 10)
        renamed = make_chunks("copy-of-a.pdf", [c["text"] for c in self.chunks])
        self.assertEqual(self.store.add_document(renamed, self.vectors), "duplicate")  # same content
        updated = make_chunks("a.pdf", ["new version"])
        self.assertEqual(self.store.add_document(updated, unit_vectors(1, seed=5)), "replaced")
        self.assertEqual(len(self.store), 1)
        self.assertEqual(self.store.search(unit_vectors(1, seed=5)[0], top_k=1)[0].text, "new version")

    def test_remove_document_keeps_alignment(self):
        other = make_chunks("b.pdf", [f"b text {i}" for i in range(4)])
        b_vectors = unit_vectors(4, seed=2)
        self.store.add_document(self.chunks, self.vectors)
        self.store.add_document(other, b_vectors)
        self.assertEqual(self.store.remove_document("a.pdf"), 10)
        self.assertEqual(self.store.remove_document("missing.pdf"), 0)
        self.assertEqual(len(self.store), 4)
        for i, vector in enumerate(b_vectors):  # each vector still maps to its own text
            hit = self.store.search(vector, top_k=1)[0]
            self.assertEqual((hit.text, hit.metadata["chunk_index"]), (f"b text {i}", i))
        self.store.remove_document("b.pdf")
        self.assertEqual(len(self.store), 0)

    def test_misaligned_input_is_rejected(self):
        with self.assertRaisesRegex(VectorStoreError, "shape"):
            self.store.add_document(self.chunks, unit_vectors(9))  # 10 chunks, 9 vectors
        with self.assertRaisesRegex(VectorStoreError, "shape"):
            self.store.add_document(self.chunks, np.ones((10, 128), dtype=np.float32))
        with self.assertRaisesRegex(VectorStoreError, "normalised"):
            self.store.add_document(self.chunks, self.vectors * 3)
        with self.assertRaisesRegex(VectorStoreError, "exactly one source"):
            self.store.add_document(self.chunks + make_chunks("z.pdf", ["z"]), unit_vectors(11))
        bad_meta = [{"text": "x", "metadata": {"source": "x.pdf"}}]
        with self.assertRaisesRegex(VectorStoreError, "metadata"):
            self.store.add_document(bad_meta, unit_vectors(1))
        self.assertEqual(len(self.store), 0)  # nothing partially added

    def test_empty_index_handling(self):
        self.assertEqual(self.store.search(self.vectors[0]), [])
        with self.assertRaises(VectorStoreError):
            self.store.search(np.ones(10, dtype=np.float32))  # wrong dimension still validated


# --- 13-15: Persistence --------------------------------------------------------

class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.store = VectorStore()
        self.a_vectors = unit_vectors(3)
        self.store.add_document(make_chunks("a.pdf", ["one", "two", "three"]), self.a_vectors)
        self.store.add_document(make_chunks("b.docx", ["docx text"], file_type="docx"), unit_vectors(1, 9))

    def tearDown(self):
        self.tmp.cleanup()

    def test_save_writes_both_files_atomically(self):
        self.store.save(self.dir)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), [INDEX_FILE, METADATA_FILE])  # no temp files left
        meta = json.loads((self.dir / METADATA_FILE).read_text(encoding="utf-8"))
        self.assertEqual((meta["count"], meta["dimension"], meta["model_name"]), (4, 384, EMBEDDING_MODEL_NAME))
        self.assertNotIn("GEMINI", (self.dir / METADATA_FILE).read_text(encoding="utf-8"))

    def test_load_restores_vectors_and_metadata(self):
        self.store.save(self.dir)
        loaded = VectorStore.load(self.dir)
        self.assertEqual(len(loaded), 4)
        self.assertEqual(loaded.documents, self.store.documents)
        for i, vector in enumerate(self.a_vectors):
            before, after = self.store.search(vector, 2), loaded.search(vector, 2)
            self.assertEqual([(r.text, r.metadata) for r in before], [(r.text, r.metadata) for r in after])
            self.assertAlmostEqual(after[0].score, before[0].score, places=5)

    def test_empty_store_round_trip(self):
        VectorStore().save(self.dir)
        self.assertEqual(len(VectorStore.load(self.dir)), 0)

    def test_missing_index(self):
        with self.assertRaises(IndexNotFoundError):
            VectorStore.load(self.dir)
        self.store.save(self.dir)
        (self.dir / INDEX_FILE).unlink()
        with self.assertRaisesRegex(VectorStoreError, "incomplete"):
            VectorStore.load(self.dir)

    def test_corrupted_index_file(self):
        self.store.save(self.dir)
        path = self.dir / INDEX_FILE
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0xFF
        path.write_bytes(bytes(data))
        with self.assertRaisesRegex(VectorStoreError, "does not match"):
            VectorStore.load(self.dir)
        path.write_bytes(b"")  # truncated
        with self.assertRaisesRegex(VectorStoreError, "does not match"):
            VectorStore.load(self.dir)

    def test_corrupted_or_mismatched_metadata(self):
        self.store.save(self.dir)
        meta_path = self.dir / METADATA_FILE
        original = json.loads(meta_path.read_text(encoding="utf-8"))

        def write(meta):
            meta_path.write_text(json.dumps(meta), encoding="utf-8")

        meta_path.write_text("{ not json", encoding="utf-8")
        with self.assertRaisesRegex(VectorStoreError, "corrupted"):
            VectorStore.load(self.dir)

        write({**original, "entries": original["entries"][:-1]})  # one entry dropped
        with self.assertRaisesRegex(VectorStoreError, "count"):
            VectorStore.load(self.dir)

        write({**original, "count": 3, "entries": original["entries"][:-1]})  # consistent but wrong vs index
        with self.assertRaisesRegex(VectorStoreError, "does not match"):
            VectorStore.load(self.dir)

        broken = json.loads(json.dumps(original))
        del broken["entries"][0]["metadata"]["source"]
        write(broken)
        with self.assertRaisesRegex(VectorStoreError, "metadata must include"):
            VectorStore.load(self.dir)

        write({**original, "model_name": "some-other-model"})
        with self.assertRaisesRegex(VectorStoreError, "Rebuild"):
            VectorStore.load(self.dir)

        write({**original, "format_version": 99})
        with self.assertRaisesRegex(VectorStoreError, "format"):
            VectorStore.load(self.dir)

    def test_delete_saved(self):
        self.store.save(self.dir)
        VectorStore.delete_saved(self.dir)
        self.assertEqual(list(self.dir.iterdir()), [])
        VectorStore.delete_saved(self.dir)  # idempotent


# --- 17 + retrieval workflow ----------------------------------------------------

class QueryValidationTests(unittest.TestCase):
    def test_invalid_queries(self):
        for bad in ("", "   ", "a", "x" * 1001, None, 42):
            with self.subTest(query=bad), self.assertRaises(InvalidQueryError):
                validate_query(bad)

    def test_invalid_top_k(self):
        for bad in (0, 21, -3, 2.0, True, "5"):
            with self.subTest(top_k=bad), self.assertRaises(InvalidQueryError):
                validate_query("valid query", bad)

    def test_valid_query_is_stripped(self):
        self.assertEqual(validate_query("  what is RAG?  ", 5), "what is RAG?")


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.retriever, self.model = fake_retriever()
        self.chunks = (
            make_chunks("guide.pdf", ["submission deadline is october", "record a demo video in mp4"])
            + make_chunks("notes.txt", ["faiss stores embedding vectors"], file_type="txt")
        )

    def test_index_and_search_end_to_end(self):
        statuses = self.retriever.index_chunks(self.chunks)
        self.assertEqual(statuses, {"guide.pdf": "added", "notes.txt": "added"})
        top = self.retriever.search("when is the deadline", top_k=1)[0]
        self.assertEqual((top.metadata["source"], top.metadata["page"]), ("guide.pdf", 1))
        top = self.retriever.search("vectors in faiss", top_k=2)[0]
        self.assertEqual(top.metadata["source"], "notes.txt")
        self.assertGreater(top.score, 0)

    def test_duplicates_are_not_re_embedded(self):
        self.retriever.index_chunks(self.chunks)
        encoded = self.model.texts_encoded
        statuses = self.retriever.index_chunks(self.chunks)
        self.assertEqual(set(statuses.values()), {"duplicate"})
        self.assertEqual(self.model.texts_encoded, encoded)
        self.assertEqual(len(self.retriever.store), 3)

    def test_progress_covers_all_new_chunks(self):
        seen = []
        self.retriever.index_chunks(self.chunks, progress=lambda d, t: seen.append((d, t)))
        self.assertEqual(seen[-1], (3, 3))

    def test_empty_index_search_does_not_embed(self):
        self.assertEqual(self.retriever.search("anything here"), [])
        self.assertEqual(self.model.calls, 0)

    def test_invalid_query_raises(self):
        self.retriever.index_chunks(self.chunks)
        with self.assertRaises(InvalidQueryError):
            self.retriever.search("  ")

    def test_phase1_chunks_are_indexable(self):
        from core.document_processor import process_files
        from tests.test_phase1 import make_pdf

        report = process_files([
            ("guide.pdf", make_pdf(["Upload the project to Google Drive", "Deadline is the tenth of October"])),
            ("notes.txt", b"FAISS is a library for vector similarity search"),
        ])
        statuses = self.retriever.index_chunks(report.all_chunks)
        self.assertEqual(statuses, {"guide.pdf": "added", "notes.txt": "added"})
        top = self.retriever.search("deadline october", top_k=1)[0]
        self.assertEqual((top.metadata["source"], top.metadata["page"], top.metadata["chunk_index"]),
                         ("guide.pdf", 2, 1))


# --- Streamlit integration ------------------------------------------------------

class SemanticSearchAppTests(unittest.TestCase):
    def setUp(self):
        from streamlit.testing.v1 import AppTest

        self.tmp = tempfile.TemporaryDirectory()
        patches = [
            mock.patch("core.vector_store.VECTOR_STORE_DIR", Path(self.tmp.name)),
            mock.patch("core.embeddings.get_embedder", return_value=Embedder(model=FakeModel())),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.tmp.cleanup)
        self.at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)

    def open_search_page(self):
        self.at.run()
        self.at.sidebar.radio[0].set_value("Semantic Search").run()
        self.assertFalse(self.at.exception)

    def test_empty_index_disables_search(self):
        self.open_search_page()
        self.assertTrue(any("index is empty" in i.value for i in self.at.info))

    def test_index_then_search(self):
        from core.document_processor import process_files
        from tests.test_phase1 import make_pdf

        self.at.session_state["report"] = process_files([
            ("guide.pdf", make_pdf(["Upload to Google Drive", "Submission deadline is in October"])),
        ])
        self.open_search_page()
        next(b for b in self.at.button if b.label == "Index processed documents").click().run()
        self.assertFalse(self.at.exception)
        metrics = {m.label: m.value for m in self.at.metric}
        self.assertEqual(metrics["Indexed chunks"], "2")
        self.assertTrue((Path(self.tmp.name) / INDEX_FILE).exists())  # persisted to patched dir

        self.at.text_input[0].set_value("When is the submission deadline?")
        self.at.slider[0].set_value(1)
        next(b for b in self.at.button if b.label == "Search").click().run()
        self.assertFalse(self.at.exception)
        results = [m.value for m in self.at.markdown if m.value.startswith("**#")]
        self.assertEqual(len(results), 1)
        self.assertIn("guide.pdf", results[0])
        self.assertIn("page 2", results[0])
        self.assertTrue(any("Cosine similarity" in c.value for c in self.at.caption))

    def test_invalid_query_shows_warning(self):
        store = VectorStore()
        store.add_document(make_chunks("a.pdf", ["some text"]), unit_vectors(1))
        self.at.session_state["vector_store"] = store
        self.open_search_page()
        self.at.text_input[0].set_value(" ")
        next(b for b in self.at.button if b.label == "Search").click().run()
        self.assertTrue(any("at least 2 characters" in w.value for w in self.at.warning))


# --- Real model integration (only if cached locally; never downloads) -------------

class RealModelIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu", local_files_only=True)
        except Exception as exc:  # not cached, offline, or library problem
            raise unittest.SkipTest(f"Embedding model not available locally: {type(exc).__name__}")
        cls.embedder = Embedder(model=model)

    def test_real_embeddings_dimension_and_norm(self):
        vectors = self.embedder.embed_texts(["Retrieval augmented generation", "FAISS vector index"])
        self.assertEqual(vectors.shape, (2, 384))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)

    def test_real_semantic_ranking(self):
        retriever = SemanticRetriever(self.embedder, VectorStore())
        retriever.index_chunks(make_chunks("doc.pdf", [
            "Bananas are a yellow fruit rich in potassium.",
            "Projects must be submitted before the tenth of October.",
            "The football match ended in a draw.",
        ]))
        top = retriever.search("What is the due date for handing in my work?", top_k=3)
        self.assertEqual(top[0].metadata["page"], 2)
        self.assertGreater(top[0].score, top[1].score)


if __name__ == "__main__":
    unittest.main()
