"""Build and cache FAISS dense vector index and BM25 lexical index.

Caches per-chunk embeddings keyed by (embedding_model, content_hash) so
re-indexing after partial PDF updates never recomputes unchanged vectors.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from scripts.chunk_text import TextChunk, build_and_save_chunks, load_chunks
from scripts.config import (
    BM25_INDEX_PATH,
    BOOKS_DIR,
    CHUNKS_META_PATH,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDINGS_CACHE_PATH,
    FAISS_INDEX_PATH,
    INDEX_MANIFEST_PATH,
    ensure_directories,
    get_logger,
)
from scripts.extract_text import extract_all_books

logger = get_logger(__name__)

# Matches electronics tokens including units, alphanumeric symbols, and hyphenated terms
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[.\-_/][a-z0-9]+)*|[ωµ]")


def tokenize_electronics(text: str) -> list[str]:
    """Tokenize text while preserving electronics symbols, units, and identifiers."""
    normalized = (
        text.lower()
        .replace("ω", " ohm ")
        .replace("Ω", " ohm ")
        .replace("µ", "u")
        .replace("μ", "u")
    )
    return TOKEN_PATTERN.findall(normalized)


@dataclass
class IndexBuildSummary:
    """Summary metadata produced after building or loading search indices."""

    embedding_model: str
    total_chunks: int
    total_books: int
    primary_books: list[str]
    reference_books: list[str]
    embedding_dim: int
    cache_hits: int
    newly_encoded: int
    build_seconds: float
    built_at: str
    books_detail: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary to dictionary."""
        return asdict(self)


def _load_embedding_cache(
    cache_path: Path, expected_model: str
) -> dict[str, np.ndarray]:
    """Load cached chunk embeddings if the cache matches the active embedding model."""
    if not cache_path.exists():
        return {}
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            cached_model = str(data["model_name"].item())
            if cached_model != expected_model:
                logger.info(
                    "Embedding cache model mismatch (%s != %s); ignoring stale cache.",
                    cached_model,
                    expected_model,
                )
                return {}
            hashes = data["hashes"]
            vectors = data["vectors"]
            return {str(h): vectors[idx] for idx, h in enumerate(hashes)}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load embedding cache (%s); starting fresh.", exc)
        return {}


def _save_embedding_cache(
    cache_path: Path,
    model_name: str,
    cache_map: dict[str, np.ndarray],
) -> None:
    """Persist chunk embedding cache compressed to disk."""
    if not cache_map:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    hashes = np.array(list(cache_map.keys()), dtype=str)
    vectors = np.vstack(list(cache_map.values())).astype(np.float32)
    np.savez_compressed(
        cache_path,
        model_name=np.array(model_name),
        hashes=hashes,
        vectors=vectors,
    )
    logger.info("Saved %d embeddings to cache at %s", len(cache_map), cache_path)


def encode_chunks_with_cache(
    chunks: Sequence[TextChunk],
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    cache_path: Path = EMBEDDINGS_CACHE_PATH,
    batch_size: int = 64,
    force: bool = False,
) -> tuple[np.ndarray, int, int]:
    """Encode chunks into L2-normalized float32 vectors, reusing cached embeddings."""
    if not chunks:
        raise ValueError("Cannot build embeddings from an empty chunk list.")

    cache_map: dict[str, np.ndarray] = (
        {} if force else _load_embedding_cache(cache_path, model_name)
    )

    missing_indices: list[int] = []
    missing_texts: list[str] = []
    ordered_vectors: list[np.ndarray | None] = [None] * len(chunks)
    cache_hits = 0

    for idx, chunk in enumerate(chunks):
        cached_vec = cache_map.get(chunk.content_hash)
        if cached_vec is not None:
            ordered_vectors[idx] = cached_vec
            cache_hits += 1
        else:
            missing_indices.append(idx)
            missing_texts.append(chunk.text)

    newly_encoded = len(missing_texts)
    if newly_encoded > 0:
        logger.info(
            "Encoding %d new/updated chunks with %s (cache hits: %d)...",
            newly_encoded,
            model_name,
            cache_hits,
        )
        model = SentenceTransformer(model_name)
        encoded = model.encode(
            missing_texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        for pos, chunk_idx in enumerate(missing_indices):
            vec = encoded[pos]
            ordered_vectors[chunk_idx] = vec
            cache_map[chunks[chunk_idx].content_hash] = vec

        _save_embedding_cache(cache_path, model_name, cache_map)
    else:
        logger.info("All %d chunk embeddings loaded from cache.", cache_hits)

    matrix = np.vstack([v for v in ordered_vectors if v is not None]).astype(np.float32)
    faiss.normalize_L2(matrix)
    return matrix, cache_hits, newly_encoded


def build_indices(
    chunks: Sequence[TextChunk] | None = None,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    force: bool = False,
) -> IndexBuildSummary:
    """Build and persist FAISS index, BM25 index, metadata, and manifest."""
    ensure_directories()
    start = time.perf_counter()

    if chunks is None:
        chunks = load_chunks()
    if not chunks:
        raise ValueError(
            "No text chunks available. Place PDFs in data/books/ and run extraction first."
        )

    embeddings, cache_hits, newly_encoded = encode_chunks_with_cache(
        chunks,
        model_name=embedding_model,
        cache_path=EMBEDDINGS_CACHE_PATH,
        force=force,
    )

    dim = int(embeddings.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, str(FAISS_INDEX_PATH))
    logger.info("Wrote FAISS IndexFlatIP (%d vectors, dim=%d) to %s", len(chunks), dim, FAISS_INDEX_PATH)

    tokenized_corpus = [tokenize_electronics(c.text) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    with BM25_INDEX_PATH.open("wb") as handle:
        pickle.dump(bm25, handle, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Wrote BM25Okapi index to %s", BM25_INDEX_PATH)

    meta_payload = [c.to_dict() for c in chunks]
    CHUNKS_META_PATH.write_text(
        json.dumps(meta_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    books_stats: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        entry = books_stats.setdefault(
            chunk.book_title,
            {
                "book_title": chunk.book_title,
                "source_file": chunk.source_file,
                "source_type": chunk.source_type,
                "pages": set(),
                "chunks": 0,
            },
        )
        entry["pages"].add(chunk.page_number)
        entry["chunks"] += 1

    books_detail = [
        {
            "book_title": info["book_title"],
            "source_file": info["source_file"],
            "source_type": info["source_type"],
            "indexed_pages": len(info["pages"]),
            "chunks": info["chunks"],
        }
        for info in books_stats.values()
    ]
    primary_books = [
        b["book_title"] for b in books_detail if b["source_type"] == "primary_textbook"
    ]
    reference_books = [
        b["book_title"] for b in books_detail if b["source_type"] == "reference_pack"
    ]

    summary = IndexBuildSummary(
        embedding_model=embedding_model,
        total_chunks=len(chunks),
        total_books=len(books_detail),
        primary_books=primary_books,
        reference_books=reference_books,
        embedding_dim=dim,
        cache_hits=cache_hits,
        newly_encoded=newly_encoded,
        build_seconds=round(time.perf_counter() - start, 3),
        built_at=datetime.now(timezone.utc).isoformat(),
        books_detail=books_detail,
    )
    INDEX_MANIFEST_PATH.write_text(
        json.dumps(summary.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Index build complete in %.2fs.", summary.build_seconds)
    return summary


def build_full_pipeline(
    books_dir: Path = BOOKS_DIR,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    force: bool = False,
) -> IndexBuildSummary:
    """Run PDF extraction -> recursive chunking -> FAISS & BM25 indexing."""
    pages = extract_all_books(books_dir=books_dir, force=force)
    if not pages:
        raise ValueError(
            f"No readable textbook PDFs found in '{books_dir}'. Please upload or copy PDFs first."
        )
    chunks = build_and_save_chunks(
        pages=pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        force=force,
    )
    return build_indices(chunks=chunks, embedding_model=embedding_model, force=force)


def load_index_manifest(path: Path = INDEX_MANIFEST_PATH) -> dict[str, Any] | None:
    """Load index manifest JSON if indices have been built."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to read index manifest: %s", exc)
        return None


def main() -> None:
    """CLI entrypoint to run the full extraction, chunking, and index pipeline."""
    parser = argparse.ArgumentParser(description="Build FAISS + BM25 textbook indices.")
    parser.add_argument("--books-dir", type=Path, default=BOOKS_DIR)
    parser.add_argument("--model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--force", action="store_true", help="Rebuild ignoring caches.")
    args = parser.parse_args()

    summary = build_full_pipeline(
        books_dir=args.books_dir,
        embedding_model=args.model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        force=args.force,
    )
    print(json.dumps(summary.to_dict(), indent=2))


if __name__ == "__main__":
    main()
