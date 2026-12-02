"""Recursive text chunking while preserving textbook metadata.

Splits extracted textbook pages recursively on paragraph, line, and sentence
boundaries while retaining book_title, chapter, page_number, and source_type.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from scripts.config import (
    CHUNKS_PATH,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    EXTRACTED_PAGES_PATH,
    ensure_directories,
    get_logger,
)
from scripts.extract_text import ExtractedPage, load_extracted_pages

logger = get_logger(__name__)

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "; ", ", ", " ", "")


@dataclass
class TextChunk:
    """A metadata-rich text chunk ready for indexing and retrieval."""

    chunk_id: str
    book_title: str
    source_file: str
    source_type: str
    chapter: str
    page_number: int
    chunk_index: int
    text: str
    content_hash: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize chunk to JSON-compatible dict."""
        return asdict(self)


def _split_text_recursive(
    text: str,
    chunk_size: int,
    separators: Sequence[str],
) -> list[str]:
    """Recursively split text into segments no larger than chunk_size where possible."""
    if len(text) <= chunk_size or not separators:
        return [text] if text.strip() else []

    sep = separators[0]
    remaining_seps = separators[1:]

    if sep == "":
        return [
            text[i : i + chunk_size]
            for i in range(0, len(text), chunk_size)
            if text[i : i + chunk_size].strip()
        ]

    parts = text.split(sep)
    if len(parts) == 1:
        return _split_text_recursive(text, chunk_size, remaining_seps)

    segments: list[str] = []
    current = ""
    for idx, part in enumerate(parts):
        piece = part if idx == len(parts) - 1 else part + sep
        if len(piece) > chunk_size:
            if current.strip():
                segments.append(current.strip())
                current = ""
            segments.extend(_split_text_recursive(piece, chunk_size, remaining_seps))
            continue

        if len(current) + len(piece) <= chunk_size:
            current += piece
        else:
            if current.strip():
                segments.append(current.strip())
            current = piece

    if current.strip():
        segments.append(current.strip())
    return segments


def recursive_chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    separators: Sequence[str] = DEFAULT_SEPARATORS,
) -> list[str]:
    """Split text recursively and merge with sliding character overlap."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly less than chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []

    atomic_segments = _split_text_recursive(cleaned, chunk_size, separators)
    if not atomic_segments:
        return []

    chunks: list[str] = []
    current = ""
    for segment in atomic_segments:
        if not current:
            current = segment
        elif len(current) + 1 + len(segment) <= chunk_size:
            current = f"{current} {segment}"
        else:
            chunks.append(current.strip())
            overlap_tail = current[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
            # Avoid cutting mid-word at the start of overlap
            if overlap_tail and " " in overlap_tail:
                overlap_tail = overlap_tail.split(" ", 1)[1]
            if overlap_tail and len(overlap_tail) + 1 + len(segment) <= chunk_size:
                current = f"{overlap_tail} {segment}"
            else:
                current = segment

    if current.strip():
        chunks.append(current.strip())

    return chunks


def chunk_pages(
    pages: Sequence[ExtractedPage],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Chunk extracted pages while preserving provenance metadata."""
    all_chunks: list[TextChunk] = []

    for page in pages:
        raw_chunks = recursive_chunk_text(
            page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for idx, chunk_text in enumerate(raw_chunks):
            content_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
            chunk_id_raw = f"{page.source_file}::p{page.page_number}::c{idx}::{content_hash[:12]}"
            chunk_id = hashlib.sha1(chunk_id_raw.encode("utf-8")).hexdigest()[:16]
            all_chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    book_title=page.book_title,
                    source_file=page.source_file,
                    source_type=page.source_type,
                    chapter=page.chapter,
                    page_number=page.page_number,
                    chunk_index=idx,
                    text=chunk_text,
                    content_hash=content_hash,
                )
            )

    logger.info("Created %d chunks from %d pages.", len(all_chunks), len(pages))
    return all_chunks


def build_and_save_chunks(
    pages: Sequence[ExtractedPage] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    output_path: Path = CHUNKS_PATH,
    force: bool = False,
) -> list[TextChunk]:
    """Chunk pages and persist to data/processed/chunks.json with caching."""
    ensure_directories()
    if pages is None:
        pages = load_extracted_pages(EXTRACTED_PAGES_PATH)

    if not pages:
        logger.warning("No extracted pages available to chunk.")
        return []

    pages_fingerprint = hashlib.sha256(
        json.dumps(
            [(p.file_hash, p.page_number, p.source_type) for p in pages],
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    if not force and output_path.exists():
        try:
            cached = json.loads(output_path.read_text(encoding="utf-8"))
            if (
                cached.get("pages_fingerprint") == pages_fingerprint
                and cached.get("chunk_size") == chunk_size
                and cached.get("chunk_overlap") == chunk_overlap
            ):
                logger.info(
                    "Using cached chunks from %s (%d chunks)",
                    output_path,
                    len(cached.get("chunks", [])),
                )
                return [TextChunk(**c) for c in cached["chunks"]]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to read chunk cache (%s); rebuilding.", exc)

    chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    payload = {
        "pages_fingerprint": pages_fingerprint,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "total_chunks": len(chunks),
        "chunks": [c.to_dict() for c in chunks],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved %d chunks to %s", len(chunks), output_path)
    return chunks


def load_chunks(path: Path = CHUNKS_PATH) -> list[TextChunk]:
    """Load chunked textbook data from JSON."""
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [TextChunk(**c) for c in data.get("chunks", [])]


def main() -> None:
    """CLI entrypoint for recursive chunking."""
    parser = argparse.ArgumentParser(description="Chunk extracted textbook pages.")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    chunks = build_and_save_chunks(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        force=args.force,
    )
    print(f"Generated {len(chunks)} chunks.")


if __name__ == "__main__":
    main()
