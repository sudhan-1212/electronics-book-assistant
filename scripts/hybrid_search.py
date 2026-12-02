"""Hybrid retrieval engine combining FAISS dense vectors, BM25 lexical search, and reranking.

Pipeline:
1. Dense search via FAISS (cosine similarity on normalized SentenceTransformer embeddings)
2. Lexical search via BM25Okapi (electronics-aware tokenization)
3. Reciprocal Rank Fusion (RRF) + primary-textbook preference -> Top 15 candidates
4. Cross-Encoder / multi-signal reranking -> Top 5 chunks + calibrated confidence score
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from scripts.build_index import tokenize_electronics
from scripts.config import (
    BM25_INDEX_PATH,
    CHUNKS_META_PATH,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANKER_MODEL,
    FAISS_INDEX_PATH,
    INDEX_MANIFEST_PATH,
    RetrievalConfig,
    get_logger,
)

logger = get_logger(__name__)

# Common English stopwords excluded from confidence lexical overlap checks
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "calculate", "compute",
        "determine", "do", "does", "explain", "find", "for", "from", "how", "in",
        "is", "it", "of", "on", "or", "the", "to", "what", "when", "where",
        "which", "who", "why", "with",
    }
)


@dataclass
class SearchResult:
    """A single retrieved textbook chunk with citation metadata and score breakdown."""

    chunk_id: str
    book_title: str
    source_file: str
    source_type: str
    chapter: str
    page_number: int
    text: str
    snippet: str
    vector_score: float
    bm25_score: float
    rrf_score: float
    rerank_score: float
    rank: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize search result to JSON-compatible dict."""
        return asdict(self)


@dataclass
class RetrievalResponse:
    """Full retrieval output including Top 5 chunks, confidence, and timing."""

    query: str
    mode: str  # "hybrid" or "vector"
    results: list[SearchResult]
    candidate_count: int
    confidence_score: float
    confidence_label: str
    is_grounded: bool
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize retrieval response."""
        return {
            "query": self.query,
            "mode": self.mode,
            "candidate_count": self.candidate_count,
            "confidence_score": self.confidence_score,
            "confidence_label": self.confidence_label,
            "is_grounded": self.is_grounded,
            "latency_ms": self.latency_ms,
            "results": [r.to_dict() for r in self.results],
        }


@lru_cache(maxsize=4)
def _get_embedding_model(model_name: str) -> SentenceTransformer:
    """Cache SentenceTransformer model instance across queries."""
    logger.info("Loading embedding model into memory: %s", model_name)
    return SentenceTransformer(model_name)


@lru_cache(maxsize=2)
def _get_reranker_model(model_name: str) -> CrossEncoder | None:
    """Lazy-load and cache CrossEncoder reranker with graceful offline fallback."""
    try:
        logger.info("Loading CrossEncoder reranker: %s", model_name)
        return CrossEncoder(model_name, max_length=512)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "CrossEncoder '%s' unavailable (%s). Using fast multi-signal reranker.",
            model_name,
            exc,
        )
        return None


def make_snippet(text: str, query: str, max_chars: int = 240) -> str:
    """Extract a concise, readable supporting snippet centered around query terms."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned

    query_terms = [
        t for t in tokenize_electronics(query) if t not in STOPWORDS and len(t) > 1
    ]
    lowered = cleaned.lower()
    best_pos = 0
    for term in query_terms:
        idx = lowered.find(term)
        if idx != -1:
            best_pos = max(0, idx - max_chars // 3)
            break

    end_pos = min(len(cleaned), best_pos + max_chars)
    snippet = cleaned[best_pos:end_pos].strip()
    if best_pos > 0:
        snippet = "..." + snippet
    if end_pos < len(cleaned):
        snippet = snippet + "..."
    return snippet


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid mapping logits into (0, 1)."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class HybridRetriever:
    """FAISS + BM25 Hybrid Retriever with Top-15 -> Rerank -> Top-5 pipeline."""

    def __init__(
        self,
        config: RetrievalConfig | None = None,
        faiss_path: Path = FAISS_INDEX_PATH,
        bm25_path: Path = BM25_INDEX_PATH,
        meta_path: Path = CHUNKS_META_PATH,
        manifest_path: Path = INDEX_MANIFEST_PATH,
    ) -> None:
        self.config = config or RetrievalConfig()
        self.faiss_path = faiss_path
        self.bm25_path = bm25_path
        self.meta_path = meta_path
        self.manifest_path = manifest_path

        self.faiss_index: faiss.Index | None = None
        self.bm25_index: BM25Okapi | None = None
        self.chunks_meta: list[dict[str, Any]] = []
        self.manifest: dict[str, Any] = {}
        self._loaded = False

    @property
    def is_ready(self) -> bool:
        """Check whether all required index artifacts exist on disk."""
        return (
            self.faiss_path.exists()
            and self.bm25_path.exists()
            and self.meta_path.exists()
        )

    def load(self, force_reload: bool = False) -> None:
        """Load FAISS index, BM25 index, and chunk metadata into memory."""
        if self._loaded and not force_reload:
            return
        if not self.is_ready:
            raise FileNotFoundError(
                "Search indices not found. Please build the index from textbook PDFs first."
            )

        self.faiss_index = faiss.read_index(str(self.faiss_path))
        with self.bm25_path.open("rb") as handle:
            self.bm25_index = pickle.load(handle)
        self.chunks_meta = json.loads(self.meta_path.read_text(encoding="utf-8"))

        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            model_from_manifest = self.manifest.get("embedding_model")
            if model_from_manifest and model_from_manifest != self.config.embedding_model:
                self.config = RetrievalConfig(
                    embedding_model=model_from_manifest,
                    reranker_model=self.config.reranker_model,
                    top_k_candidates=self.config.top_k_candidates,
                    top_k_final=self.config.top_k_final,
                    vector_weight=self.config.vector_weight,
                    bm25_weight=self.config.bm25_weight,
                    rrf_k=self.config.rrf_k,
                    min_confidence=self.config.min_confidence,
                    use_cross_encoder=self.config.use_cross_encoder,
                )

        self._loaded = True
        logger.info(
            "Loaded indices: %d chunks, model=%s",
            len(self.chunks_meta),
            self.config.embedding_model,
        )

    def _encode_query(self, query: str) -> np.ndarray:
        """Encode user query with BGE instruction prefix when applicable."""
        model_name = self.config.embedding_model or DEFAULT_EMBEDDING_MODEL
        model = _get_embedding_model(model_name)
        formatted_query = query
        if "bge" in model_name.lower():
            formatted_query = (
                f"Represent this sentence for searching relevant passages: {query}"
            )
        vec = model.encode(
            [formatted_query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        faiss.normalize_L2(vec)
        return vec

    def _vector_candidates(
        self, query: str, top_k: int
    ) -> dict[int, float]:
        """Run FAISS cosine similarity search and return {chunk_idx: score}."""
        assert self.faiss_index is not None
        query_vec = self._encode_query(query)
        k = min(top_k, len(self.chunks_meta))
        scores, indices = self.faiss_index.search(query_vec, k)
        results: dict[int, float] = {}
        for idx, score in zip(indices[0], scores[0]):
            if idx >= 0:
                results[int(idx)] = float(max(0.0, score))
        return results

    def _bm25_candidates(self, query: str, top_k: int) -> dict[int, float]:
        """Run BM25 lexical search and return {chunk_idx: score}."""
        assert self.bm25_index is not None
        tokens = tokenize_electronics(query)
        if not tokens:
            return {}
        raw_scores = self.bm25_index.get_scores(tokens)
        if len(raw_scores) == 0:
            return {}
        k = min(top_k, len(raw_scores))
        top_indices = np.argpartition(raw_scores, -k)[-k:]
        top_indices = top_indices[np.argsort(raw_scores[top_indices])[::-1]]
        return {
            int(idx): float(raw_scores[idx])
            for idx in top_indices
            if raw_scores[idx] > 0.0
        }

    def _rerank_candidates(
        self,
        query: str,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Rerank Top 15 candidates using CrossEncoder (or fast multi-signal fallback)."""
        if not candidates:
            return []

        cross_encoder = (
            _get_reranker_model(self.config.reranker_model)
            if self.config.use_cross_encoder
            else None
        )

        query_terms = set(
            t for t in tokenize_electronics(query) if t not in STOPWORDS and len(t) > 1
        )

        if cross_encoder is not None:
            pairs = [(query, c["meta"]["text"]) for c in candidates]
            raw_logits = cross_encoder.predict(pairs, show_progress_bar=False)
            for cand, logit in zip(candidates, raw_logits):
                ce_prob = _sigmoid(float(logit))
                # Primary textbooks get priority over optional Reference Pack
                source_boost = (
                    1.05 if cand["meta"].get("source_type") == "primary_textbook" else 0.85
                )
                cand["rerank_score"] = min(
                    1.0,
                    (0.65 * ce_prob + 0.25 * cand["vector_score"] + 0.10 * cand["norm_bm25"])
                    * source_boost,
                )
        else:
            for cand in candidates:
                chunk_terms = set(tokenize_electronics(cand["meta"]["text"]))
                lexical_overlap = (
                    len(query_terms & chunk_terms) / len(query_terms)
                    if query_terms
                    else 0.0
                )
                source_boost = (
                    1.05 if cand["meta"].get("source_type") == "primary_textbook" else 0.85
                )
                cand["rerank_score"] = min(
                    1.0,
                    (
                        0.45 * cand["vector_score"]
                        + 0.30 * cand["norm_bm25"]
                        + 0.25 * lexical_overlap
                    )
                    * source_boost,
                )

        candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
        return candidates

    def _compute_confidence(
        self, query: str, top_results: list[SearchResult]
    ) -> tuple[float, str, bool]:
        """Compute calibrated confidence score [0, 1] and grounding sufficiency."""
        if not top_results:
            return 0.0, "Not Found", False

        top = top_results[0]
        query_terms = {
            t for t in tokenize_electronics(query) if t not in STOPWORDS and len(t) > 1
        }
        combined_top_text = " ".join(r.text for r in top_results[:3])
        chunk_terms = set(tokenize_electronics(combined_top_text))
        term_coverage = (
            len(query_terms & chunk_terms) / len(query_terms)
            if query_terms
            else 0.5
        )

        # Combine semantic similarity, reranker strength, and lexical term coverage
        raw_conf = (
            0.45 * top.rerank_score
            + 0.35 * min(1.0, top.vector_score)
            + 0.20 * term_coverage
        )
        # Penalize if no primary textbook chunk is present in Top 5
        has_primary = any(r.source_type == "primary_textbook" for r in top_results)
        if not has_primary:
            raw_conf *= 0.70

        confidence = round(max(0.0, min(1.0, raw_conf)), 3)

        # Strict grounding check: reject off-topic queries with zero lexical overlap
        # unless semantic similarity is very strong (paraphrased electronics query).
        semantic_or_lexical_match = (
            (term_coverage > 0.0 and top.vector_score >= 0.40)
            or top.vector_score >= 0.68
            or term_coverage >= 0.50
        )
        is_grounded = (
            confidence >= self.config.min_confidence
            and semantic_or_lexical_match
            and has_primary
        )

        if not is_grounded:
            return confidence, "Not Found in Textbooks", False
        if confidence >= 0.70:
            return confidence, "High", True
        if confidence >= 0.45:
            return confidence, "Medium", True
        return confidence, "Low", True

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k_candidates: int | None = None,
        top_k_final: int | None = None,
    ) -> RetrievalResponse:
        """Retrieve relevant textbook chunks using Hybrid (FAISS+BM25+Rerank) or Vector baseline."""
        self.load()
        start = time.perf_counter()

        k_cand = top_k_candidates or self.config.top_k_candidates
        k_final = top_k_final or self.config.top_k_final

        if mode == "vector":
            vec_scores = self._vector_candidates(query, top_k=k_final)
            ordered = sorted(vec_scores.items(), key=lambda item: item[1], reverse=True)
            final_results: list[SearchResult] = []
            for rank_idx, (chunk_idx, vec_score) in enumerate(ordered[:k_final], start=1):
                meta = self.chunks_meta[chunk_idx]
                final_results.append(
                    SearchResult(
                        chunk_id=meta["chunk_id"],
                        book_title=meta["book_title"],
                        source_file=meta["source_file"],
                        source_type=meta["source_type"],
                        chapter=meta["chapter"],
                        page_number=int(meta["page_number"]),
                        text=meta["text"],
                        snippet=make_snippet(meta["text"], query),
                        vector_score=round(vec_score, 4),
                        bm25_score=0.0,
                        rrf_score=round(vec_score, 4),
                        rerank_score=round(vec_score, 4),
                        rank=rank_idx,
                    )
                )
            confidence, label, is_grounded = self._compute_confidence(query, final_results)
            return RetrievalResponse(
                query=query,
                mode="vector",
                results=final_results,
                candidate_count=len(ordered),
                confidence_score=confidence,
                confidence_label=label,
                is_grounded=is_grounded,
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        # Hybrid search: gather candidates from both FAISS and BM25
        pool_k = max(k_cand + 5, 20)
        vec_scores = self._vector_candidates(query, top_k=pool_k)
        bm25_scores = self._bm25_candidates(query, top_k=pool_k)

        vec_ranks = {
            idx: rank
            for rank, (idx, _) in enumerate(
                sorted(vec_scores.items(), key=lambda x: x[1], reverse=True), start=1
            )
        }
        bm25_ranks = {
            idx: rank
            for rank, (idx, _) in enumerate(
                sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True), start=1
            )
        }

        max_bm25 = max(bm25_scores.values(), default=1.0) or 1.0
        candidate_ids = set(vec_scores.keys()) | set(bm25_scores.keys())
        fused: list[dict[str, Any]] = []

        for idx in candidate_ids:
            meta = self.chunks_meta[idx]
            v_score = vec_scores.get(idx, 0.0)
            b_score = bm25_scores.get(idx, 0.0)
            norm_bm25 = b_score / max_bm25

            rrf = 0.0
            if idx in vec_ranks:
                rrf += self.config.vector_weight / (self.config.rrf_k + vec_ranks[idx])
            if idx in bm25_ranks:
                rrf += self.config.bm25_weight / (self.config.rrf_k + bm25_ranks[idx])

            # Ensure primary Fiore textbooks rank ahead of optional reference pack on ties
            source_mult = 1.15 if meta.get("source_type") == "primary_textbook" else 0.85
            combined_rrf = rrf * source_mult

            fused.append(
                {
                    "idx": idx,
                    "meta": meta,
                    "vector_score": v_score,
                    "bm25_score": b_score,
                    "norm_bm25": norm_bm25,
                    "rrf_score": combined_rrf,
                    "rerank_score": combined_rrf,
                }
            )

        fused.sort(key=lambda c: c["rrf_score"], reverse=True)
        top_15 = fused[:k_cand]

        reranked = self._rerank_candidates(query, top_15)
        top_5 = reranked[:k_final]

        results = [
            SearchResult(
                chunk_id=item["meta"]["chunk_id"],
                book_title=item["meta"]["book_title"],
                source_file=item["meta"]["source_file"],
                source_type=item["meta"]["source_type"],
                chapter=item["meta"]["chapter"],
                page_number=int(item["meta"]["page_number"]),
                text=item["meta"]["text"],
                snippet=make_snippet(item["meta"]["text"], query),
                vector_score=round(item["vector_score"], 4),
                bm25_score=round(item["bm25_score"], 4),
                rrf_score=round(item["rrf_score"], 5),
                rerank_score=round(item["rerank_score"], 4),
                rank=rank_idx,
            )
            for rank_idx, item in enumerate(top_5, start=1)
        ]

        confidence, label, is_grounded = self._compute_confidence(query, results)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        return RetrievalResponse(
            query=query,
            mode="hybrid",
            results=results,
            candidate_count=len(top_15),
            confidence_score=confidence,
            confidence_label=label,
            is_grounded=is_grounded,
            latency_ms=latency_ms,
        )


def main() -> None:
    """CLI entrypoint for quick retrieval testing."""
    parser = argparse.ArgumentParser(description="Query the hybrid textbook search engine.")
    parser.add_argument("query", type=str, help="Question to search for.")
    parser.add_argument("--mode", choices=["hybrid", "vector"], default="hybrid")
    args = parser.parse_args()

    retriever = HybridRetriever()
    response = retriever.search(args.query, mode=args.mode)
    print(json.dumps(response.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
