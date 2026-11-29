"""Evaluate semantic retrieval on the reference PDFs.

Usage (from the project root):

    python -m evaluation.evaluate_retrieval [--top-k 3]

Runs the real Phase 1 + Phase 2 pipeline (extraction, chunking, embeddings,
FAISS) on docs/reference/*.pdf using an in-memory index (nothing is saved),
asks every question in retrieval_testset.json and writes
evaluation/retrieval_results.md.

Metrics, per question, over the top-k results:
- document hit: a result comes from the expected document;
- page hit: a result comes from the expected document and an expected page;
- chunk hit: a result additionally contains the expected answer text;
- rank: position of the first correct chunk (for hit@1 and MRR).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from config.settings import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL_NAME, PROJECT_ROOT
from core.document_processor import process_files
from core.embeddings import get_embedder
from core.retriever import SemanticRetriever
from core.vector_store import SearchResult, VectorStore

EVAL_DIR = Path(__file__).resolve().parent
TESTSET = EVAL_DIR / "retrieval_testset.json"
RESULTS = EVAL_DIR / "retrieval_results.md"
REFERENCE_DIR = PROJECT_ROOT / "docs" / "reference"


def is_correct_chunk(result: SearchResult, source: str, expected: List[Dict[str, Any]]) -> bool:
    meta = result.metadata
    return meta["source"] == source and any(
        meta["page"] == e["page"] and e["contains"] in result.text for e in expected
    )


def evaluate(top_k: int, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> Dict[str, Any]:
    testset = json.loads(TESTSET.read_text(encoding="utf-8"))
    paths = [REFERENCE_DIR / name for name in testset["documents"].values()]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"Reference PDFs not found in {REFERENCE_DIR}: {missing}")

    report = process_files([(p.name, p.read_bytes()) for p in paths], chunk_size, chunk_overlap)
    if report.errors:
        raise SystemExit(f"Document processing failed: {report.errors}")

    started = time.perf_counter()
    retriever = SemanticRetriever(get_embedder(), VectorStore())
    retriever.index_chunks(report.all_chunks)
    index_seconds = time.perf_counter() - started

    rows = []
    search_seconds = 0.0
    for q in testset["questions"]:
        source = testset["documents"][q["source"]]
        expected_pages = {e["page"] for e in q["expected"]}
        t = time.perf_counter()
        results = retriever.search(q["question"], top_k=top_k)
        search_seconds += time.perf_counter() - t
        rank = next((r.rank for r in results if is_correct_chunk(r, source, q["expected"])), None)
        rows.append({
            "id": q["id"],
            "question": q["question"],
            "expected": f"{q['source']} p{'/'.join(map(str, sorted(expected_pages)))}",
            "doc_hit": any(r.metadata["source"] == source for r in results),
            "page_hit": any(r.metadata["source"] == source and r.metadata["page"] in expected_pages for r in results),
            "rank": rank,
            "top": [
                f"{'brief' if r.metadata['source'] == testset['documents']['brief'] else 'guidelines'}"
                f" p{r.metadata['page']} ({r.score:.3f})"
                for r in results
            ],
        })

    n = len(rows)
    return {
        "rows": rows,
        "n": n,
        "top_k": top_k,
        "chunks": report.total_chunks,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "doc_hits": sum(r["doc_hit"] for r in rows),
        "page_hits": sum(r["page_hit"] for r in rows),
        "chunk_hits": sum(r["rank"] is not None for r in rows),
        "hit_at_1": sum(r["rank"] == 1 for r in rows),
        "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
        "index_seconds": index_seconds,
        "avg_search_ms": search_seconds / n * 1000,
    }


def to_markdown(m: Dict[str, Any]) -> str:
    k, n = m["top_k"], m["n"]
    pct = lambda x: f"{x}/{n} ({x / n:.0%})"  # noqa: E731
    lines = [
        "# Semantic retrieval evaluation",
        "",
        f"- Test set: `evaluation/retrieval_testset.json` ({n} questions, answers present verbatim in the documents)",
        f"- Corpus: the 2 reference PDFs, {m['chunks']} chunks (chunk size {m['chunk_size']}, overlap {m['chunk_overlap']})",
        f"- Model: `{EMBEDDING_MODEL_NAME}` (384-dim, normalised), FAISS `IndexFlatIP` (exact cosine search)",
        f"- Evaluated at top-{k}. Retrieval only; no answers are generated.",
        "",
        "## Summary",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Correct document in top-{k} | {pct(m['doc_hits'])} |",
        f"| Correct document and page in top-{k} | {pct(m['page_hits'])} |",
        f"| Expected chunk in top-{k} | {pct(m['chunk_hits'])} |",
        f"| Expected chunk ranked first | {pct(m['hit_at_1'])} |",
        f"| Mean reciprocal rank (expected chunk) | {m['mrr']:.3f} |",
        "",
        "## Per question",
        "",
        f"| ID | Question | Expected | Doc | Page | Chunk rank | Top-{k} results (doc, page, cosine) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in m["rows"]:
        lines.append(
            f"| {r['id']} | {r['question']} | {r['expected']} | {'✅' if r['doc_hit'] else '❌'} | "
            f"{'✅' if r['page_hit'] else '❌'} | {r['rank'] or '❌ not in top-' + str(k)} | {'; '.join(r['top'])} |"
        )
    misses = [r for r in m["rows"] if r["rank"] is None]
    lines += ["", "## Misses", ""]
    lines += [f"- **{r['id']}**: {r['question']}" for r in misses] or ["None at this top-k."]
    lines += [
        "",
        "## Caveats",
        "",
        f"- This is a small set ({n} questions over 2 short documents, {m['chunks']} chunks). With so few "
        "chunks, a random top-3 would already include the right document often, so the chunk-level "
        "metrics are the meaningful ones. The results do not generalise to large or different corpora.",
        "- The questions were written by the developer, not independent annotators.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP)
    parser.add_argument("--no-save", action="store_true", help="print only; do not overwrite retrieval_results.md")
    args = parser.parse_args()
    metrics = evaluate(args.top_k, args.chunk_size, args.chunk_overlap)
    markdown = to_markdown(metrics)
    if not args.no_save:
        RESULTS.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Indexing {metrics['chunks']} chunks: {metrics['index_seconds']:.2f}s (includes model load); "
          f"average search: {metrics['avg_search_ms']:.1f} ms")


if __name__ == "__main__":
    main()
