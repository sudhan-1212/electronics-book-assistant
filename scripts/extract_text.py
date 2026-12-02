"""PDF text extraction using PyMuPDF (fitz) with textbook metadata preservation.

Extracts page-level text from James M. Fiore electronics textbooks (primary sources)
and optional Electronics Reference Pack PDFs (supplementary sources), preserving
exact 1-indexed PDF page numbers, inferred book titles, and chapter headings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pymupdf as fitz  # PyMuPDF

from scripts.config import (
    BOOKS_DIR,
    EXTRACTED_PAGES_PATH,
    REFERENCE_DIR,
    ensure_directories,
    get_logger,
)

logger = get_logger(__name__)

CHAPTER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:chapter|ch\.?)\s+(\d+)\s*[:.\-\u2013\u2014]?\s*(.+)$",
        re.IGNORECASE,
    ),
    re.compile(r"^(\d+)\s+([A-Z][A-Za-z0-9 ,&\-\/]{4,60})$"),
    re.compile(r"^section\s+(\d+\.\d+)\s*[:.\-]?\s*(.+)$", re.IGNORECASE),
)

KNOWN_FIORE_TITLES: dict[str, str] = {
    "dc": "DC Electrical Circuit Analysis: A Practical Approach (James M. Fiore)",
    "ac": "AC Electrical Circuit Analysis: A Practical Approach (James M. Fiore)",
    "semiconductor": "Semiconductor Devices: Theory and Application (James M. Fiore)",
    "opamp": "Operational Amplifiers & Linear Integrated Circuits (James M. Fiore)",
    "op-amp": "Operational Amplifiers & Linear Integrated Circuits (James M. Fiore)",
    "embedded": "Embedded Controllers Using C and Arduino (James M. Fiore)",
}


@dataclass
class ExtractedPage:
    """Represents a single extracted PDF page with provenance metadata."""

    book_title: str
    source_file: str
    source_type: str  # "primary_textbook" or "reference_pack"
    page_number: int  # 1-indexed PDF page number
    chapter: str
    text: str
    file_hash: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize dataclass to JSON-compatible dict."""
        return asdict(self)


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file for cache validation."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def classify_source_type(pdf_path: Path) -> str:
    """Determine whether a PDF is a primary textbook or optional reference pack."""
    resolved = pdf_path.resolve()
    try:
        if REFERENCE_DIR.resolve() in resolved.parents:
            return "reference_pack"
    except OSError:
        pass

    lowered = pdf_path.stem.lower()
    if any(
        token in lowered
        for token in ("reference_pack", "reference-pack", "ref_pack", "reference pack", "cheatsheet")
    ):
        return "reference_pack"
    return "primary_textbook"


def infer_book_title(pdf_path: Path, doc: fitz.Document, source_type: str) -> str:
    """Infer a clean, human-readable textbook title from PDF metadata or filename."""
    metadata_title = (doc.metadata or {}).get("title", "").strip()
    stem = pdf_path.stem.replace("_", " ").replace("-", " ").strip()
    combined = f"{metadata_title} {stem}".lower()

    if source_type == "reference_pack":
        if metadata_title and len(metadata_title) > 4:
            return f"{metadata_title} (Reference Pack)"
        return f"Electronics Reference Pack ({stem})"

    if metadata_title and len(metadata_title) > 6 and "microsoft word" not in metadata_title.lower():
        if "fiore" not in metadata_title.lower() and "fiore" in combined:
            return f"{metadata_title} (James M. Fiore)"
        return metadata_title

    for keyword, canonical in KNOWN_FIORE_TITLES.items():
        if re.search(rf"\b{re.escape(keyword)}\b", combined):
            return canonical

    # Check first two pages for Fiore textbook title lines
    preview_text = ""
    for page_idx in range(min(2, len(doc))):
        preview_text += "\n" + doc[page_idx].get_text("text")
    preview_lower = preview_text.lower()
    for keyword, canonical in KNOWN_FIORE_TITLES.items():
        if keyword in ("dc", "ac") and f"{keyword} electrical circuit analysis" in preview_lower:
            return canonical
        if keyword == "semiconductor" and "semiconductor devices" in preview_lower:
            return canonical
        if keyword == "opamp" and "operational amplifiers" in preview_lower:
            return canonical

    return stem.title()


def clean_extracted_text(raw_text: str) -> str:
    """Normalize line endings, repair hyphenated line wraps, and collapse noise."""
    if not raw_text:
        return ""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin words broken across PDF line wraps (e.g., "resis-\ntor" -> "resistor")
    text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)
    # Remove trailing spaces on lines and collapse excessive blank lines
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned_lines: list[str] = []
    blank_streak = 0
    for line in lines:
        if not line:
            blank_streak += 1
            if blank_streak <= 1:
                cleaned_lines.append("")
        else:
            blank_streak = 0
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def detect_chapter_heading(page_text: str, current_chapter: str) -> str:
    """Detect a chapter heading at the top of a page, falling back to current_chapter."""
    top_lines = [line.strip() for line in page_text.split("\n")[:8] if line.strip()]
    for line in top_lines:
        if len(line) > 90:
            continue
        for pattern in CHAPTER_PATTERNS:
            match = pattern.match(line)
            if match:
                num, title = match.group(1), match.group(2).strip()
                # Avoid false positives like "10 V" or equation lines
                if any(sym in title for sym in ("=", "Ω", "µ", "mA", "kHz")):
                    continue
                if "." in num:
                    return f"Section {num}: {title}"
                return f"Chapter {num}: {title}"
    return current_chapter


def extract_pdf(
    pdf_path: Path,
    source_type_override: str | None = None,
    book_title_override: str | None = None,
) -> list[ExtractedPage]:
    """Extract all non-empty pages from a single PDF using PyMuPDF."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    source_type = source_type_override or classify_source_type(pdf_path)
    file_hash = compute_file_sha256(pdf_path)
    pages: list[ExtractedPage] = []

    logger.info("Extracting PDF: %s (type=%s)", pdf_path.name, source_type)
    with fitz.open(pdf_path) as doc:
        book_title = book_title_override or infer_book_title(pdf_path, doc, source_type)
        current_chapter = "Front Matter / Introduction"

        for page_index in range(len(doc)):
            page = doc[page_index]
            raw_text = page.get_text("text")
            cleaned_text = clean_extracted_text(raw_text)
            if not cleaned_text or len(cleaned_text) < 20:
                continue

            current_chapter = detect_chapter_heading(cleaned_text, current_chapter)
            pages.append(
                ExtractedPage(
                    book_title=book_title,
                    source_file=pdf_path.name,
                    source_type=source_type,
                    page_number=page_index + 1,
                    chapter=current_chapter,
                    text=cleaned_text,
                    file_hash=file_hash,
                )
            )

    logger.info(
        "Extracted %d text pages from '%s' (%s)",
        len(pages),
        book_title,
        pdf_path.name,
    )
    return pages


def discover_pdfs(books_dir: Path = BOOKS_DIR) -> list[Path]:
    """Find all PDFs recursively inside data/books/."""
    ensure_directories()
    if not books_dir.exists():
        return []
    return sorted(
        [p for p in books_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"]
    )


def extract_all_books(
    books_dir: Path = BOOKS_DIR,
    output_path: Path = EXTRACTED_PAGES_PATH,
    force: bool = False,
) -> list[ExtractedPage]:
    """Extract all PDFs in books_dir with SHA-256 cache validation."""
    ensure_directories()
    pdf_paths = discover_pdfs(books_dir)
    if not pdf_paths:
        logger.warning("No PDF files found in %s", books_dir)
        return []

    current_hashes = {p.name: compute_file_sha256(p) for p in pdf_paths}

    if not force and output_path.exists():
        try:
            cached = json.loads(output_path.read_text(encoding="utf-8"))
            if cached.get("file_hashes") == current_hashes:
                logger.info(
                    "Using cached extracted pages from %s (%d pages)",
                    output_path,
                    len(cached.get("pages", [])),
                )
                return [ExtractedPage(**item) for item in cached["pages"]]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to read extraction cache (%s); rebuilding.", exc)

    all_pages: list[ExtractedPage] = []
    for pdf_path in pdf_paths:
        all_pages.extend(extract_pdf(pdf_path))

    # Sort primary textbooks before reference pack for deterministic ordering
    all_pages.sort(
        key=lambda p: (
            0 if p.source_type == "primary_textbook" else 1,
            p.book_title,
            p.page_number,
        )
    )

    payload = {
        "file_hashes": current_hashes,
        "total_pages": len(all_pages),
        "pages": [page.to_dict() for page in all_pages],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved %d extracted pages to %s", len(all_pages), output_path)
    return all_pages


def load_extracted_pages(path: Path = EXTRACTED_PAGES_PATH) -> list[ExtractedPage]:
    """Load extracted pages from JSON cache."""
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [ExtractedPage(**item) for item in data.get("pages", [])]


def main() -> None:
    """CLI entrypoint for PDF extraction."""
    parser = argparse.ArgumentParser(description="Extract text from textbook PDFs.")
    parser.add_argument("--books-dir", type=Path, default=BOOKS_DIR)
    parser.add_argument("--output", type=Path, default=EXTRACTED_PAGES_PATH)
    parser.add_argument("--force", action="store_true", help="Ignore extraction cache.")
    args = parser.parse_args()

    pages = extract_all_books(
        books_dir=args.books_dir,
        output_path=args.output,
        force=args.force,
    )
    print(f"Extracted {len(pages)} pages.")


if __name__ == "__main__":
    main()
