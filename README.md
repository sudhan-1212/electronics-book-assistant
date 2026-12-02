# ⚡ Electronics Book Assistant

A production-ready, strictly grounded **Retrieval-Augmented Generation (RAG) & Symbolic Engineering Assistant** built for the **EDIO Labs AI & Research Internship Challenge**.

This assistant answers conceptual and numerical electronics questions **exclusively** using the two provided **James M. Fiore** electronics textbooks as its primary knowledge source (with optional support for an *Electronics Reference Pack* solely as a supplementary source), displays exact textbook titles, PDF page numbers, and expandable supporting snippets, and refuses to fabricate answers when a topic is absent from the textbooks.

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [Architecture Diagram](#-architecture-diagram)
- [Folder Structure](#-folder-structure)
- [Baseline (Vector Search) vs Improved (Hybrid Search)](#-baseline-vector-search-vs-improved-hybrid-search)
- [Installation](#-installation)
- [Setup](#-setup)
- [How to Run](#-how-to-run)
- [Screenshots](#-screenshots)
- [Demo Video](#-demo-video)

---

## 🔍 Project Overview

Standard LLMs frequently hallucinate circuit formulas, component behaviors, or page references. The **Electronics Book Assistant** solves this with a deterministic, citation-first hybrid RAG pipeline:

1. **Strict Textbook Grounding:** Primary authority rests strictly with the two James M. Fiore PDFs. An optional Electronics Reference Pack can be loaded into `data/books/reference/` and is weighted lower and labeled as *Supplementary* so it only enriches—never replaces—primary textbook evidence.
2. **Dual-Stage Hybrid Retrieval:** Combines **FAISS** dense cosine similarity (`BAAI/bge-small-en-v1.5` or `all-MiniLM-L6-v2`) with **BM25** lexical search (`rank-bm25`), fuses via **Reciprocal Rank Fusion (RRF)** to select the **Top 15** candidates, and applies a **Cross-Encoder Reranker** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to return the **Top 5** chunks.
3. **SymPy Numerical Solver:** Automatically detects numerical electronics questions, parses SI unit prefixes (`p`, `n`, `µ/u`, `m`, `k`, `M`, `G`), solves equations symbolically and numerically with **SymPy**, and cites the matching textbook formula and PDF page number.
4. **Zero-Hallucination Gate:** If retrieved passages fall below calibrated semantic and lexical grounding thresholds, the assistant explicitly reports that the answer is not present in the provided textbooks.

---

## ✨ Key Features

- **PyMuPDF (`fitz`) Ingestion:** Page-by-page PDF extraction preserving exact 1-indexed PDF page numbers, inferred textbook titles, and chapter headings.
- **Recursive Metadata-Preserving Chunking:** Splits text recursively on paragraph, line, and sentence boundaries (`900` chars, `180`-char overlap) while keeping `book_title`, `chapter`, `page_number`, and `source_type`.
- **Cached Embeddings & Fast Search:** Stores SHA-256 content-hashed embeddings in `vector_db/embeddings_cache.npz` to skip re-encoding unchanged chunks across rebuilds.
- **Hybrid Retrieval + Reranking:** FAISS + BM25 + RRF (Top 15) → Cross-Encoder Rerank (Top 5) with sub-100ms query latency once models are cached.
- **SymPy Electronics Calculator:** Supports Ohm's Law, DC/AC Power, Series/Parallel Resistors, Voltage Dividers, Capacitive & Inductive Reactance, Series RLC Impedance, Resonant Frequency, RC/RL Time Constants, and RMS/Peak Voltage conversions.
- **Modern Streamlit UI:** Upload/manage PDFs, view sidebar indexing status, toggle Hybrid vs Vector Baseline mode, inspect confidence scores, and expand exact source snippets.
- **Offline-Ready Synthesis:** Works out of the box with deterministic grounded extractive synthesis (zero API key required), or optionally uses any OpenAI-compatible LLM endpoint.

---

## 🏗 Architecture Diagram

![Architecture Diagram](architecture.png)

---

## 📁 Folder Structure

```text
electronics-book-assistant/
│── app.py                         # Streamlit frontend application
│── requirements.txt               # Python 3.13 dependencies
│── README.md                      # Project documentation
│── .gitignore                     # Excludes PDFs, vector DB, caches, and secrets
│── .env.example                   # Optional LLM configuration template
│── architecture.png               # End-to-end system architecture diagram
│
├── data/
│   ├── books/                     # Place James M. Fiore PDFs here (ignored by git)
│   │   └── reference/             # Optional Electronics Reference Pack PDFs
│   └── processed/                 # Cached extracted pages & chunk JSONs
│
├── scripts/
│   ├── __init__.py
│   ├── config.py                  # Paths, retrieval defaults, logging setup
│   ├── extract_text.py            # PyMuPDF PDF extraction & metadata inference
│   ├── chunk_text.py              # Recursive text splitter with metadata retention
│   ├── build_index.py             # Embedding cache + FAISS & BM25 index builder
│   ├── hybrid_search.py           # FAISS + BM25 + RRF (Top 15) -> Rerank (Top 5)
│   ├── calculator.py              # SymPy numerical detector, solver & formula citer
│   └── rag_engine.py              # Grounded synthesis & zero-hallucination gate
│
├── vector_db/                     # Persisted FAISS index, BM25 pickle & NPZ cache
│
├── docs/
│   ├── EVALUATION.md              # Retrieval design & benchmark methodology
│   └── benchmark_retrieval.py     # Vector Baseline vs Hybrid Search benchmark script
│
└── tests/
    └── test_pipeline.py           # Automated unit & integration tests (pytest)
```

---

## 📊 Baseline (Vector Search) vs Improved (Hybrid Search)

| Dimension | Baseline (Vector Search Only) | Improved (Hybrid Search + Reranker) |
| :--- | :--- | :--- |
| **Retrieval Method** | Dense FAISS `IndexFlatIP` (`Top 5` directly) | FAISS + `rank-bm25` fused via RRF (`Top 15`) → Cross-Encoder Reranker (`Top 5`) |
| **Exact Symbol & Formula Matching** | Moderate — dense embeddings can blur exact tokens like `X_C`, `V_CE(sat)`, `4.7 kΩ`, `KVL`, or equation numbers | **High** — BM25 with electronics-aware tokenization (`Ω → ohm`, `µ → u`) anchors exact circuit terms & symbols |
| **Conceptual Paraphrase Recall** | High for broad prose queries | **High** — preserves dense semantic recall while boosting exact-term precision |
| **Source Authority Control** | Pure cosine similarity regardless of book role | **Primary-Textbook Weighted** — prioritizes James M. Fiore textbooks over optional Reference Pack |
| **Top-5 Precision & Reranking** | Single-pass bi-encoder cosine ordering | **Two-stage Cross-Encoder** inspects `(query, passage)` pairs jointly across Top 15 candidates |
| **Grounding & Confidence Calibration** | Cosine threshold only (prone to dense anisotropy false positives) | **Multi-signal calibration** combining Cross-Encoder logit, cosine similarity, and lexical term coverage |
| **Benchmark Command** | `python -m docs.benchmark_retrieval` (`mode="vector"`) | `python -m docs.benchmark_retrieval` (`mode="hybrid"`) |

> Run `python -m docs.benchmark_retrieval` after indexing your textbooks to record measured latency and hit-rate metrics on your local machine.

---

## 🛠 Installation

**Prerequisites:** Python **3.13** and `pip`.

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/electronics-book-assistant.git
cd electronics-book-assistant

# 2. Create and activate a Python 3.13 virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## ⚙️ Setup

1. **Add Textbook PDFs (not tracked in Git):**
   - Place the two provided **James M. Fiore** textbook PDFs into `data/books/`.
   - *(Optional)* Place the **Electronics Reference Pack** PDF into `data/books/reference/` (or upload both via the Streamlit sidebar).
2. **(Optional) Configure LLM API Key:**
   - Copy `.env.example` to `.env` and fill in `OPENAI_API_KEY` if you want LLM-phrased answers.
   - If left unset, the app runs completely offline using its **Grounded Extractive Synthesizer** + **SymPy**.
3. **Build the Search Index (CLI or Streamlit Sidebar):**
   ```bash
   python -m scripts.build_index
   ```
   This extracts pages with PyMuPDF, performs recursive chunking, caches embeddings in `vector_db/embeddings_cache.npz`, and saves the FAISS + BM25 indices in `vector_db/`.

---

## 🚀 How to Run

### Launch the Streamlit Web App
```bash
streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

### Run CLI Pipeline Steps Individually (Optional)
```bash
# Extract PDF pages to data/processed/extracted_pages.json
python -m scripts.extract_text

# Chunk extracted text to data/processed/chunks.json
python -m scripts.chunk_text

# Build FAISS + BM25 indices with cached embeddings
python -m scripts.build_index

# Test a single query from the terminal
python -m scripts.hybrid_search "What is Kirchhoff's Voltage Law?" --mode hybrid
```

### Run Automated Tests
```bash
pytest -v
```

---

## 📸 Screenshots

> Replace the placeholders below with actual screenshots captured from your running Streamlit session.

| Main Q&A + Citations View | SymPy Numerical Calculation | Sidebar Indexing Status |
| :---: | :---: | :---: |
| ![Main Q&A Screenshot Placeholder](docs/screenshots/qa_view_placeholder.png) | ![SymPy Calculation Screenshot Placeholder](docs/screenshots/sympy_calc_placeholder.png) | ![Sidebar Status Screenshot Placeholder](docs/screenshots/sidebar_status_placeholder.png) |

---

## 🎥 Demo Video

> Add a link or embed your walkthrough demo video below (showing PDF upload/indexing, conceptual Q&A with PDF page citations, SymPy calculation, and out-of-scope refusal).

- **Demo Video Link:** `[Add Loom / YouTube / Google Drive Demo Link Here]`
