# Architecture & Evaluation Notes

## Grounding Policy
1. **Primary Knowledge Source:** Only the two provided James M. Fiore textbooks (`source_type="primary_textbook"`) serve as primary authority.
2. **Optional Reference Pack:** Any PDF placed in `data/books/reference/` or tagged as `reference_pack` receives a lower RRF and reranker multiplier (`0.85x` vs `1.15x`) and is presented strictly as a *Supplementary Note*.
3. **Zero Hallucination Gate:** Queries whose top retrieved chunks lack sufficient semantic similarity and electronics keyword overlap are rejected with an explicit "not present in the provided textbooks" response.

## Retrieval Pipeline
- **Candidate Generation:** Retrieves Top 20 from FAISS (`IndexFlatIP` on L2-normalized `BAAI/bge-small-en-v1.5` embeddings) and Top 20 from `BM25Okapi`.
- **Fusion:** Reciprocal Rank Fusion (`rrf_k=60`) with `0.55` dense weight and `0.45` BM25 weight -> **Top 15** candidates.
- **Reranking:** Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) reranks Top 15 -> **Top 5** chunks.

## Running the Vector vs Hybrid Benchmark
Once your textbook PDFs are indexed in `vector_db/`, run:

```bash
python -m docs.benchmark_retrieval
```

This compares `mode="vector"` (Baseline) against `mode="hybrid"` (Improved) across conceptual, formula-heavy, and numerical electronics queries.
