# Semantic retrieval evaluation

- Test set: `evaluation/retrieval_testset.json` (17 questions, answers present verbatim in the documents)
- Corpus: the 2 reference PDFs, 9 chunks (chunk size 1000, overlap 150)
- Model: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, normalised), FAISS `IndexFlatIP` (exact cosine search)
- Evaluated at top-3. Retrieval only; no answers are generated.

## Summary

| Metric | Result |
|---|---|
| Correct document in top-3 | 16/17 (94%) |
| Correct document and page in top-3 | 15/17 (88%) |
| Expected chunk in top-3 | 15/17 (88%) |
| Expected chunk ranked first | 11/17 (65%) |
| Mean reciprocal rank (expected chunk) | 0.735 |

## Per question

| ID | Question | Expected | Doc | Page | Chunk rank | Top-3 results (doc, page, cosine) |
|---|---|---|---|---|---|---|
| B1 | Which vector database options are suggested for the project? | brief p1 | ✅ | ✅ | 3 | brief p2 (0.371); guidelines p2 (0.261); brief p1 (0.233) |
| B2 | Which platforms can the application be deployed on? | brief p1 | ✅ | ❌ | ❌ not in top-3 | brief p2 (0.197); guidelines p2 (0.155); guidelines p1 (0.125) |
| B3 | What kinds of files can users upload to the assistant? | brief p1 | ✅ | ✅ | 1 | brief p1 (0.327); guidelines p1 (0.325); guidelines p2 (0.302) |
| B4 | What problem does IntelliAssist AI try to solve? | brief p1 | ✅ | ✅ | 1 | brief p1 (0.516); brief p2 (0.316); guidelines p2 (0.265) |
| B5 | What do I have to hand in at the end of the project? | brief p2 | ❌ | ❌ | ❌ not in top-3 | guidelines p1 (0.459); guidelines p1 (0.452); guidelines p2 (0.451) |
| B6 | What skills will I gain by completing this project? | brief p2 | ✅ | ✅ | 3 | guidelines p1 (0.382); guidelines p2 (0.370); brief p2 (0.355) |
| B7 | What are the steps for building the system? | brief p2 | ✅ | ✅ | 1 | brief p2 (0.324); guidelines p2 (0.296); guidelines p1 (0.285) |
| G1 | What is the last date to submit the capstone project? | guidelines p4 | ✅ | ✅ | 3 | guidelines p1 (0.552); guidelines p2 (0.393); guidelines p4 (0.393) |
| G2 | In which file format should the demonstration video be saved? | guidelines p3 | ✅ | ✅ | 1 | guidelines p3 (0.448); guidelines p1 (0.424); guidelines p2 (0.363) |
| G3 | What personal details should I mention when introducing myself in the video? | guidelines p1/2 | ✅ | ✅ | 1 | guidelines p1 (0.566); guidelines p3 (0.392); guidelines p2 (0.350) |
| G4 | Who should I tag in my LinkedIn post? | guidelines p3 | ✅ | ✅ | 1 | guidelines p3 (0.338); guidelines p3 (0.263); guidelines p2 (0.173) |
| G5 | How can I contact the support team? | guidelines p4 | ✅ | ✅ | 1 | guidelines p4 (0.270); guidelines p1 (0.157); brief p2 (0.146) |
| G6 | What sharing setting should the Google Drive project folder use? | guidelines p1 | ✅ | ✅ | 1 | guidelines p1 (0.461); guidelines p4 (0.421); guidelines p3 (0.266) |
| G7 | Can I explain the project in Hindi instead of English? | guidelines p2 | ✅ | ✅ | 2 | guidelines p1 (0.480); guidelines p2 (0.476); guidelines p2 (0.423) |
| G8 | What links must be included in the final submission form? | guidelines p4 | ✅ | ✅ | 1 | guidelines p4 (0.345); guidelines p1 (0.312); guidelines p3 (0.290) |
| G9 | How long should the demonstration video be? | guidelines p1/2 | ✅ | ✅ | 1 | guidelines p1 (0.521); guidelines p3 (0.412); guidelines p4 (0.337) |
| G10 | What should I do after writing the Google review? | guidelines p3 | ✅ | ✅ | 1 | guidelines p3 (0.574); guidelines p4 (0.330); guidelines p1 (0.290) |

## Misses

- **B2**: Which platforms can the application be deployed on?
- **B5**: What do I have to hand in at the end of the project?

## Caveats

- This is a small set (17 questions over 2 short documents, 9 chunks). With so few chunks, a random top-3 would already include the right document often, so the chunk-level metrics are the meaningful ones. The results do not generalise to large or different corpora.
- The questions were written by the developer, not independent annotators.
