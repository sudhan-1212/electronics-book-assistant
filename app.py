"""Streamlit Frontend for the Electronics Book Assistant.

Provides a clean interface to upload/index James M. Fiore electronics textbooks
(and optional Electronics Reference Pack), run Hybrid (FAISS + BM25 + Reranker)
or Baseline Vector retrieval, perform SymPy-verified calculations, and inspect
exact textbook citations, PDF page numbers, expandable snippets, and confidence scores.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import streamlit as st

from scripts.build_index import build_full_pipeline, load_index_manifest
from scripts.config import (
    ALTERNATIVE_EMBEDDING_MODELS,
    BOOKS_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBEDDING_MODEL,
    REFERENCE_DIR,
    RetrievalConfig,
    ensure_directories,
    get_logger,
)
from scripts.extract_text import classify_source_type, discover_pdfs
from scripts.rag_engine import AssistantResponse, ElectronicsBookAssistant

logger = get_logger(__name__)

st.set_page_config(
    page_title="Electronics Book Assistant | EDIO Labs",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.badge-primary {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background-color: #dbeafe;
    color: #1e40af;
    margin-right: 0.35rem;
}
.badge-ref {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background-color: #fef3c7;
    color: #92400e;
    margin-right: 0.35rem;
}
.badge-page {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background-color: #dcfce7;
    color: #166534;
    margin-right: 0.35rem;
}
.citation-card {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.65rem;
    background-color: rgba(128, 128, 128, 0.04);
}
.calc-card {
    border-left: 4px solid #2563eb;
    border-radius: 6px;
    padding: 0.85rem 1rem;
    margin: 0.75rem 0;
    background-color: rgba(37, 99, 235, 0.06);
}
</style>
"""


@st.cache_resource(show_spinner=False)
def get_assistant(
    embedding_model: str,
    use_cross_encoder: bool,
) -> ElectronicsBookAssistant:
    """Cache the retriever & calculator instance across Streamlit reruns."""
    config = RetrievalConfig(
        embedding_model=embedding_model,
        use_cross_encoder=use_cross_encoder,
    )
    return ElectronicsBookAssistant(config=config)


def save_uploaded_pdfs(uploaded_files: list[Any], target_dir: Path) -> int:
    """Save uploaded PDF files to the target textbook or reference directory."""
    target_dir.mkdir(parents=True, exist_ok=True)
    saved_count = 0
    for uploaded in uploaded_files:
        safe_name = Path(uploaded.name).name
        dest = target_dir / safe_name
        dest.write_bytes(uploaded.getbuffer())
        saved_count += 1
        logger.info("Saved uploaded PDF to %s", dest)
    return saved_count


def render_sidebar() -> dict[str, Any]:
    """Render sidebar with textbook uploads, indexing status, and search settings."""
    ensure_directories()
    st.sidebar.title("⚡ Knowledge Base")

    manifest = load_index_manifest()
    pdfs = discover_pdfs(BOOKS_DIR)

    # Indexing status card
    st.sidebar.subheader("Indexing Status")
    if manifest:
        st.sidebar.success("Index Ready (FAISS + BM25)")
        col1, col2 = st.sidebar.columns(2)
        col1.metric("Books", manifest.get("total_books", 0))
        col2.metric("Chunks", manifest.get("total_chunks", 0))
        total_pages = sum(
            b.get("indexed_pages", 0) for b in manifest.get("books_detail", [])
        )
        col3, col4 = st.sidebar.columns(2)
        col3.metric("PDF Pages", total_pages)
        col4.metric("Cache Hits", manifest.get("cache_hits", 0))

        with st.sidebar.expander("Indexed Books Detail", expanded=False):
            for book in manifest.get("books_detail", []):
                role = (
                    "Primary Textbook"
                    if book.get("source_type") == "primary_textbook"
                    else "Reference Pack (Optional)"
                )
                st.markdown(
                    f"**{book['book_title']}**\n"
                    f"- Role: `{role}`\n"
                    f"- File: `{book['source_file']}`\n"
                    f"- Pages: `{book['indexed_pages']}` | Chunks: `{book['chunks']}`"
                )
    else:
        st.sidebar.warning("No index built yet. Upload PDFs below and click Build Index.")

    st.sidebar.divider()

    # PDF Upload Section
    st.sidebar.subheader("Upload Textbook PDFs")
    upload_role = st.sidebar.radio(
        "Upload destination",
        options=["Primary James M. Fiore Textbook", "Optional Electronics Reference Pack"],
        help="Primary textbooks are the main authority; the Reference Pack only supplements.",
    )
    uploaded_files = st.sidebar.file_uploader(
        "Select PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="PDFs are stored locally in data/books/ and excluded from git.",
    )
    if uploaded_files and st.sidebar.button("Save Uploaded PDFs", use_container_width=True):
        dest_dir = (
            BOOKS_DIR
            if upload_role.startswith("Primary")
            else REFERENCE_DIR
        )
        count = save_uploaded_pdfs(uploaded_files, dest_dir)
        st.sidebar.success(f"Saved {count} PDF(s) to {dest_dir.relative_to(BOOKS_DIR.parent)}.")
        st.rerun()

    if pdfs:
        with st.sidebar.expander(f"PDFs in data/books ({len(pdfs)})", expanded=False):
            for pdf_path in pdfs:
                size_mb = pdf_path.stat().st_size / (1024 * 1024)
                stype = classify_source_type(pdf_path)
                tag = "Primary" if stype == "primary_textbook" else "Ref Pack"
                st.caption(f"• `{pdf_path.name}` ({size_mb:.2f} MB) — *{tag}*")
    else:
        st.sidebar.info("No PDFs found in `data/books/` yet.")

    st.sidebar.divider()

    # Build / Rebuild Index Controls
    st.sidebar.subheader("Build / Rebuild Index")
    selected_model = st.sidebar.selectbox(
        "Embedding Model",
        options=list(ALTERNATIVE_EMBEDDING_MODELS),
        index=0,
    )
    force_rebuild = st.sidebar.checkbox("Force rebuild (ignore caches)", value=False)
    if st.sidebar.button("Build / Update Index", type="primary", use_container_width=True):
        if not pdfs:
            st.sidebar.error("Add at least one textbook PDF to data/books/ first.")
        else:
            with st.sidebar.status("Extracting, chunking, and indexing PDFs...", expanded=True):
                try:
                    summary = build_full_pipeline(
                        books_dir=BOOKS_DIR,
                        embedding_model=selected_model,
                        chunk_size=DEFAULT_CHUNK_SIZE,
                        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                        force=force_rebuild,
                    )
                    st.cache_resource.clear()
                    st.write(
                        f"Indexed **{summary.total_chunks}** chunks across "
                        f"**{summary.total_books}** book(s) in **{summary.build_seconds}s** "
                        f"(cache hits: {summary.cache_hits}, new: {summary.newly_encoded})."
                    )
                    st.sidebar.success("Index built successfully!")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.sidebar.error(f"Indexing failed: {exc}")

    st.sidebar.divider()

    # Retrieval & Optional LLM Configuration
    st.sidebar.subheader("Retrieval & Answer Settings")
    retrieval_mode_label = st.sidebar.radio(
        "Search Strategy",
        options=["Hybrid (FAISS + BM25 + Rerank)", "Vector Baseline (FAISS Only)"],
        index=0,
    )
    retrieval_mode = "hybrid" if retrieval_mode_label.startswith("Hybrid") else "vector"
    use_cross_encoder = st.sidebar.checkbox(
        "Enable Cross-Encoder Reranker (Top 15 → Top 5)",
        value=True,
        disabled=(retrieval_mode == "vector"),
    )

    with st.sidebar.expander("Optional LLM Synthesis (API Key)", expanded=False):
        st.caption(
            "Works offline without an API key using grounded extractive synthesis. "
            "Optionally provide an OpenAI-compatible key for fluent synthesis strictly from Top 5 chunks."
        )
        api_key = st.text_input(
            "API Key",
            value=os.getenv("OPENAI_API_KEY", ""),
            type="password",
        )
        llm_model = st.text_input("LLM Model", value=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
        base_url = st.text_input("Base URL (optional)", value=os.getenv("OPENAI_BASE_URL", ""))

    return {
        "manifest": manifest,
        "embedding_model": (manifest or {}).get("embedding_model", selected_model),
        "retrieval_mode": retrieval_mode,
        "use_cross_encoder": use_cross_encoder,
        "api_key": api_key,
        "llm_model": llm_model,
        "base_url": base_url,
    }


def render_response(resp: AssistantResponse) -> None:
    """Render grounded answer, SymPy calculation, confidence score, and expandable snippets."""
    # Top summary metrics row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Confidence Score", f"{resp.confidence_score * 100:.1f}%", resp.confidence_label)
    if resp.citations:
        top_cit = resp.citations[0]
        short_title = (
            top_cit.book_title[:34] + "..."
            if len(top_cit.book_title) > 37
            else top_cit.book_title
        )
        m2.metric("Primary Cited Book", short_title)
        m3.metric("Top PDF Page", f"Page {top_cit.page_number}")
    else:
        m2.metric("Primary Cited Book", "N/A")
        m3.metric("Top PDF Page", "N/A")
    m4.metric("Search Latency", f"{resp.latency_ms:.1f} ms", resp.retrieval_mode.upper())

    st.progress(min(1.0, max(0.0, resp.confidence_score)))

    # Grounding status banner & Answer
    if not resp.found_in_textbooks:
        st.warning("Not Found in Provided Textbooks")
        st.info(
        "Sorry, I can only answer questions related to "
        "the uploaded electronics textbooks. "
        "Please ask an electronics-related question."
        )
        return
    st.markdown(resp.answer)

    # SymPy calculation breakdown card
    if resp.calculation and resp.calculation.solved:
        calc = resp.calculation
        with st.container():
            st.markdown(
                f"""
<div class="calc-card">
  <strong>SymPy Calculation Verified:</strong> {calc.formula_name}<br/>
  <code>{calc.symbolic_formula}</code> &nbsp;→&nbsp; <strong>{calc.formatted_result}</strong>
</div>
""",
                unsafe_allow_html=True,
            )
            with st.expander("View SymPy Derivation & Formula Citation", expanded=False):
                for step in calc.steps:
                    st.write(f"- {step}")
                if calc.formula_verified_in_books and calc.formula_book_title:
                    st.success(
                        f"Formula cited from **{calc.formula_book_title}**, "
                        f"**PDF Page {calc.formula_page_number}**"
                    )
                    if calc.formula_snippet:
                        st.caption(f"Supporting excerpt: \"{calc.formula_snippet}\"")
                else:
                    st.info(
                        "SymPy verified the math; exact formula match was not found in the retrieved chunks."
                    )

    # Citations & Expandable Source Snippets
    if resp.citations:
        st.subheader("Sources & Expandable Snippets")
        for idx, cit in enumerate(resp.citations, start=1):
            is_primary = cit.source_type == "primary_textbook"
            badge_cls = "badge-primary" if is_primary else "badge-ref"
            badge_text = "Primary Textbook" if is_primary else "Reference Pack (Supplementary)"
            st.markdown(
                f"""
<div class="citation-card">
  <span class="{badge_cls}">{badge_text}</span>
  <span class="badge-page">PDF Page {cit.page_number}</span>
  <strong>#{idx} {cit.book_title}</strong><br/>
  <small>Chapter: {cit.chapter} &nbsp;|&nbsp; Rerank: {cit.rerank_score:.3f} &nbsp;|&nbsp; Vector: {cit.vector_score:.3f} &nbsp;|&nbsp; BM25: {cit.bm25_score:.2f}</small>
  <p style="margin-top:0.45rem;margin-bottom:0;"><em>"{cit.snippet}"</em></p>
</div>
""",
                unsafe_allow_html=True,
            )
            with st.expander(
                f"Expand full excerpt #{idx} — {cit.book_title} (PDF p. {cit.page_number})"
            ):
                st.write(cit.full_text)


def main() -> None:
    """Main Streamlit application entrypoint."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    settings = render_sidebar()

    st.title("⚡ Electronics Book Assistant")
    st.caption(
        "Grounded strictly in James M. Fiore Electronics Textbooks • "
        "Hybrid Retrieval (FAISS + BM25 + Reranker) • SymPy Engineering Calculator"
    )

    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "pending_query" not in st.session_state:
        st.session_state["pending_query"] = ""

    # Quick example prompts
    st.markdown("**Try an example query:**")
    ex_cols = st.columns(4)
    examples = [
        "Explain Kirchhoff's Voltage Law (KVL) and loop sign conventions.",
        "Calculate the current through a 4.7 kΩ resistor with 12 V across it.",
        "Find the capacitive reactance of a 10 uF capacitor at 1 kHz.",
        "What is the best recipe for sourdough bread?",
    ]
    for col, example in zip(ex_cols, examples):
        label = example[:36] + "..." if len(example) > 36 else example
        if col.button(label, use_container_width=True):
            st.session_state["pending_query"] = example

    with st.form("query_form", clear_on_submit=False):
        query = st.text_input(
            "Ask a question about DC/AC circuit analysis or electronics:",
            value=st.session_state["pending_query"],
            placeholder="e.g., How does Thevenin's theorem work? or Calculate Z for R=100 Ω, L=10 mH at 1 kHz",
        )
        submitted = st.form_submit_button("Ask Textbooks", type="primary")

    if submitted and query.strip():
        st.session_state["pending_query"] = ""
        if not settings["manifest"]:
            st.error(
                "No textbook index is loaded yet. Please upload PDFs in the sidebar and click **Build / Update Index**."
            )
        else:
            with st.spinner("Searching textbooks and verifying formulas..."):
                try:
                    assistant = get_assistant(
                        embedding_model=settings["embedding_model"],
                        use_cross_encoder=settings["use_cross_encoder"],
                    )
                    response = assistant.ask(
                        query=query,
                        mode=settings["retrieval_mode"],
                        api_key=settings["api_key"] or None,
                        llm_model=settings["llm_model"] or "gpt-4o-mini",
                        base_url=settings["base_url"] or None,
                    )
                    st.session_state["history"].insert(0, response)
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Query failed: %s", exc)
                    st.error(f"Error processing query: {exc}")

    if st.session_state["history"]:
        for idx, resp in enumerate(st.session_state["history"]):
            st.divider()
            st.markdown(f"### Q{len(st.session_state['history']) - idx}: {resp.query}")
            render_response(resp)
    else:
        st.info(
            "Upload your two James M. Fiore textbook PDFs (and optional Electronics Reference Pack) "
            "in the left sidebar, build the index, and ask any conceptual or numerical electronics question."
        )


if __name__ == "__main__":
    main()
