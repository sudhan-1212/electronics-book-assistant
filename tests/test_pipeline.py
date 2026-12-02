"""Automated unit and integration tests for Electronics Book Assistant."""

from __future__ import annotations

import math
from pathlib import Path

import pytest


def test_recursive_chunker_preserves_metadata() -> None:
    """Ensure recursive_chunk_text and chunk_pages preserve book, chapter, and page metadata."""
    from scripts.chunk_text import chunk_pages, recursive_chunk_text
    from scripts.extract_text import ExtractedPage

    long_text = (
        "Chapter 2: Basic DC Circuits\n\n"
        + ("Ohm's law states that current is proportional to voltage across a resistor. " * 25)
    )
    chunks_raw = recursive_chunk_text(long_text, chunk_size=300, chunk_overlap=60)
    assert len(chunks_raw) > 1
    assert all(len(c) <= 320 for c in chunks_raw)

    page = ExtractedPage(
        book_title="DC Electrical Circuit Analysis: A Practical Approach (James M. Fiore)",
        source_file="fiore_dc.pdf",
        source_type="primary_textbook",
        page_number=42,
        chapter="Chapter 2: Basic DC Circuits",
        text=long_text,
        file_hash="abc123",
    )
    chunks = chunk_pages([page], chunk_size=300, chunk_overlap=60)
    assert len(chunks) == len(chunks_raw)
    for chunk in chunks:
        assert chunk.book_title == page.book_title
        assert chunk.page_number == 42
        assert chunk.chapter == "Chapter 2: Basic DC Circuits"
        assert chunk.source_type == "primary_textbook"


def test_source_type_classification(tmp_path: Path) -> None:
    """Verify primary textbooks vs optional Electronics Reference Pack classification."""
    from scripts.extract_text import classify_source_type

    primary = tmp_path / "DC_Electrical_Circuit_Analysis.pdf"
    ref = tmp_path / "Electronics_Reference_Pack.pdf"
    assert classify_source_type(primary) == "primary_textbook"
    assert classify_source_type(ref) == "reference_pack"


def test_sympy_calculator_and_formula_citation() -> None:
    """Verify SymPy numerical detection, SI unit conversion, solving, and citation matching."""
    from scripts.calculator import ElectronicsCalculator, is_numerical_question
    from scripts.hybrid_search import SearchResult

    assert is_numerical_question("Calculate the current through a 4.7 kΩ resistor with 12 V.")
    assert not is_numerical_question("Explain Kirchhoff's Voltage Law.")

    calc = ElectronicsCalculator()
    dummy_chunk = SearchResult(
        chunk_id="c1",
        book_title="AC Electrical Circuit Analysis (James M. Fiore)",
        source_file="fiore_ac.pdf",
        source_type="primary_textbook",
        chapter="Chapter 1: Fundamentals",
        page_number=73,
        text="Capacitive reactance Xc is inversely proportional to frequency and capacitance: Xc = 1 / (2 * pi * f * C).",
        snippet="Capacitive reactance Xc = 1 / (2 * pi * f * C).",
        vector_score=0.85,
        bm25_score=12.4,
        rrf_score=0.03,
        rerank_score=0.91,
        rank=1,
    )

    # 1. Capacitive Reactance: 10 uF at 1 kHz -> ~15.915 ohm
    xc_res = calc.solve_query(
        "Find the capacitive reactance of a 10 uF capacitor at 1 kHz.",
        retrieved_chunks=[dummy_chunk],
    )
    assert xc_res is not None
    assert xc_res.solved is True
    assert xc_res.result_value == pytest.approx(1.0 / (2.0 * math.pi * 1000.0 * 10e-6), rel=1e-4)
    assert xc_res.result_unit == "Ω"
    assert xc_res.formula_verified_in_books is True
    assert xc_res.formula_page_number == 73
    assert xc_res.formula_book_title == "AC Electrical Circuit Analysis (James M. Fiore)"

    # 2. Ohm's Law: 12 V / 4.7 kΩ
    ohm_res = calc.solve_query("Calculate the current through a 4.7 kΩ resistor with 12 V.")
    assert ohm_res is not None
    assert ohm_res.solved is True
    assert ohm_res.result_value == pytest.approx(12.0 / 4700.0, rel=1e-4)
    assert ohm_res.result_unit == "A"

    # 3. Parallel resistors: 100 Ω and 100 Ω -> 50 Ω
    par_res = calc.solve_query("Find equivalent resistance of 100 Ω and 100 Ω in parallel.")
    assert par_res is not None
    assert par_res.solved is True
    assert par_res.result_value == pytest.approx(50.0, rel=1e-4)

    # 4. Resonant frequency: 10 mH and 100 nF
    res_f = calc.solve_query("Calculate resonant frequency for L = 10 mH and C = 100 nF.")
    assert res_f is not None
    assert res_f.solved is True
    expected_f0 = 1.0 / (2.0 * math.pi * math.sqrt(10e-3 * 100e-9))
    assert res_f.result_value == pytest.approx(expected_f0, rel=1e-4)


def test_end_to_end_pdf_pipeline_and_grounding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Build a synthetic Fiore-style PDF, index it, and verify hybrid retrieval + refusal."""
    import numpy as np
    import pymupdf as fitz

    from scripts import build_index, hybrid_search
    from scripts.chunk_text import build_and_save_chunks
    from scripts.config import RetrievalConfig
    from scripts.extract_text import extract_all_books
    from scripts.rag_engine import ElectronicsBookAssistant

    # Create deterministic lightweight fake embedder so test runs without downloading HuggingFace weights
    class FakeEmbedder:
        def encode(self, texts, **kwargs):
            vecs = []
            keywords = ["kirchhoff", "voltage", "loop", "ohm", "resistor", "capacitive", "reactance", "thevenin"]
            for text in texts:
                low = text.lower()
                counts = [float(low.count(kw)) for kw in keywords]
                oov = 1.0 if sum(counts) == 0.0 else 0.0
                v = np.array(counts + [oov], dtype=np.float32)
                norm = np.linalg.norm(v)
                vecs.append(v / (norm if norm > 0 else 1.0))
            return np.vstack(vecs).astype(np.float32)

    monkeypatch.setattr(build_index, "SentenceTransformer", lambda name: FakeEmbedder())
    monkeypatch.setattr(hybrid_search, "_get_embedding_model", lambda name: FakeEmbedder())
    monkeypatch.setattr(hybrid_search, "_get_reranker_model", lambda name: None)

    books_dir = tmp_path / "books"
    books_dir.mkdir()
    pdf_path = books_dir / "DC_Electrical_Circuit_Analysis.pdf"

    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "Chapter 3: Series Circuits\n"
        "Kirchhoff's Voltage Law (KVL) states that the algebraic sum of voltages around any closed loop equals zero.\n"
        "Using Ohm's law, current I = V / R across a resistor.",
    )
    p2 = doc.new_page()
    p2.insert_text(
        (72, 72),
        "Chapter 5: Network Theorems\n"
        "Thevenin's theorem replaces a complex linear network with an equivalent voltage source Vth and series resistance Rth.",
    )
    doc.save(pdf_path)
    doc.close()

    extracted_path = tmp_path / "extracted.json"
    chunks_path = tmp_path / "chunks.json"
    faiss_path = tmp_path / "faiss.index"
    bm25_path = tmp_path / "bm25.pkl"
    meta_path = tmp_path / "chunks_meta.json"
    cache_path = tmp_path / "embeddings_cache.npz"
    manifest_path = tmp_path / "index_manifest.json"

    monkeypatch.setattr(build_index, "FAISS_INDEX_PATH", faiss_path)
    monkeypatch.setattr(build_index, "BM25_INDEX_PATH", bm25_path)
    monkeypatch.setattr(build_index, "CHUNKS_META_PATH", meta_path)
    monkeypatch.setattr(build_index, "EMBEDDINGS_CACHE_PATH", cache_path)
    monkeypatch.setattr(build_index, "INDEX_MANIFEST_PATH", manifest_path)

    pages = extract_all_books(books_dir=books_dir, output_path=extracted_path, force=True)
    assert len(pages) == 2

    chunks = build_and_save_chunks(pages=pages, output_path=chunks_path, force=True)
    summary = build_index.build_indices(chunks=chunks, embedding_model="fake-model", force=True)
    assert summary.total_chunks == len(chunks)
    assert summary.newly_encoded == len(chunks)

    # Rebuild without force -> all embeddings come from NPZ cache
    summary_cached = build_index.build_indices(chunks=chunks, embedding_model="fake-model", force=False)
    assert summary_cached.cache_hits == len(chunks)
    assert summary_cached.newly_encoded == 0

    assistant = ElectronicsBookAssistant(
        config=RetrievalConfig(embedding_model="fake-model", use_cross_encoder=False)
    )
    assistant.retriever = hybrid_search.HybridRetriever(
        config=RetrievalConfig(embedding_model="fake-model", use_cross_encoder=False),
        faiss_path=faiss_path,
        bm25_path=bm25_path,
        meta_path=meta_path,
        manifest_path=manifest_path,
    )

    resp = assistant.ask("Explain Kirchhoff's Voltage Law around a closed loop")
    assert resp.found_in_textbooks is True
    assert resp.citations[0].page_number == 1
    assert "Fiore" in resp.citations[0].book_title

    # Out-of-scope query must be rejected honestly
    off_topic = assistant.ask("What is the best recipe for sourdough bread?")
    assert off_topic.found_in_textbooks is False
    assert "not present" in off_topic.answer.lower()
