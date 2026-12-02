"""Central configuration and logging utilities for Electronics Book Assistant."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
BOOKS_DIR: Path = DATA_DIR / "books"
REFERENCE_DIR: Path = BOOKS_DIR / "reference"
PROCESSED_DIR: Path = DATA_DIR / "processed"
VECTOR_DB_DIR: Path = PROJECT_ROOT / "vector_db"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

EXTRACTED_PAGES_PATH: Path = PROCESSED_DIR / "extracted_pages.json"
CHUNKS_PATH: Path = PROCESSED_DIR / "chunks.json"

FAISS_INDEX_PATH: Path = VECTOR_DB_DIR / "faiss.index"
BM25_INDEX_PATH: Path = VECTOR_DB_DIR / "bm25.pkl"
CHUNKS_META_PATH: Path = VECTOR_DB_DIR / "chunks_meta.json"
EMBEDDINGS_CACHE_PATH: Path = VECTOR_DB_DIR / "embeddings_cache.npz"
INDEX_MANIFEST_PATH: Path = VECTOR_DB_DIR / "index_manifest.json"

DEFAULT_EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
)
ALTERNATIVE_EMBEDDING_MODELS: tuple[str, ...] = (
    "BAAI/bge-small-en-v1.5",
    "sentence-transformers/all-MiniLM-L6-v2",
)
DEFAULT_RERANKER_MODEL: str = os.getenv(
    "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

DEFAULT_CHUNK_SIZE: int = 900
DEFAULT_CHUNK_OVERLAP: int = 180

RETRIEVAL_TOP_K_CANDIDATES: int = 15
RETRIEVAL_TOP_K_FINAL: int = 5
MIN_GROUNDING_CONFIDENCE: float = 0.25


@dataclass(frozen=True)
class RetrievalConfig:
    """Configuration values controlling hybrid search and reranking."""

    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    reranker_model: str = DEFAULT_RERANKER_MODEL
    top_k_candidates: int = RETRIEVAL_TOP_K_CANDIDATES
    top_k_final: int = RETRIEVAL_TOP_K_FINAL
    vector_weight: float = 0.55
    bm25_weight: float = 0.45
    rrf_k: int = 60
    min_confidence: float = MIN_GROUNDING_CONFIDENCE
    use_cross_encoder: bool = True


def ensure_directories() -> None:
    """Ensure required project data and index directories exist."""
    for directory in (BOOKS_DIR, REFERENCE_DIR, PROCESSED_DIR, VECTOR_DB_DIR, DOCS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def get_logger(name: str, level: int | None = None) -> logging.Logger:
    """Create or retrieve a formatted logger instance."""
    resolved_level = level or getattr(
        logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO
    )
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(resolved_level)
    return logger
