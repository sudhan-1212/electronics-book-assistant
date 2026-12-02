"""Grounded RAG Answer Synthesis Engine.

Combines HybridRetriever (Top 15 -> Rerank -> Top 5) with ElectronicsCalculator (SymPy)
and enforces strict textbook grounding:
- Primary sources: the two James M. Fiore textbooks
- Optional supplementary source: Electronics Reference Pack
- Zero hallucination: declines clearly if the answer is not present in the textbooks
- Supports both optional OpenAI-compatible LLM synthesis and deterministic extractive synthesis
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass
from typing import Any, Sequence

from scripts.calculator import CalculationResult, ElectronicsCalculator
from scripts.config import RetrievalConfig, get_logger
from scripts.hybrid_search import HybridRetriever, RetrievalResponse, SearchResult

logger = get_logger(__name__)

STRICT_SYSTEM_PROMPT = """You are an Electronics Textbook Assistant.
You MUST obey these strict grounding rules:
1. Use ONLY the provided textbook excerpts (and any verified SymPy calculation block) to answer.
2. Treat the James M. Fiore textbooks (source_type='primary_textbook') as the primary authority.
   Only use 'reference_pack' excerpts as brief supplementary notes, never as a substitute.
3. NEVER invent facts, constants, equations, or claims not explicitly present in the excerpts.
4. Cite the exact textbook title and PDF page number inline as [Book Title, PDF p. X].
5. If the provided excerpts do not contain enough information to answer the question, state clearly:
   "The answer to this question is not present in the provided James M. Fiore textbooks."
"""


@dataclass
class Citation:
    """Structured citation displayed beneath every answer."""

    book_title: str
    page_number: int
    chapter: str
    source_type: str
    snippet: str
    rerank_score: float
    vector_score: float
    bm25_score: float
    full_text: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize citation to dictionary."""
        return asdict(self)


@dataclass
class AssistantResponse:
    """Complete answer payload consumed by the Streamlit UI and tests."""

    query: str
    answer: str
    found_in_textbooks: bool
    confidence_score: float
    confidence_label: str
    citations: list[Citation]
    calculation: CalculationResult | None
    retrieval_mode: str
    latency_ms: float
    llm_used: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete assistant response."""
        return {
            "query": self.query,
            "answer": self.answer,
            "found_in_textbooks": self.found_in_textbooks,
            "confidence_score": self.confidence_score,
            "confidence_label": self.confidence_label,
            "citations": [c.to_dict() for c in self.citations],
            "calculation": self.calculation.to_dict() if self.calculation else None,
            "retrieval_mode": self.retrieval_mode,
            "latency_ms": self.latency_ms,
            "llm_used": self.llm_used,
        }


def _build_citations(results: Sequence[SearchResult]) -> list[Citation]:
    """Convert retrieved SearchResults into clean UI Citation objects."""
    return [
        Citation(
            book_title=r.book_title,
            page_number=r.page_number,
            chapter=r.chapter,
            source_type=r.source_type,
            snippet=r.snippet,
            rerank_score=r.rerank_score,
            vector_score=r.vector_score,
            bm25_score=r.bm25_score,
            full_text=r.text,
        )
        for r in results
    ]


def _split_sentences(text: str) -> list[str]:
    """Split chunk text into clean readable sentences."""
    collapsed = " ".join(text.split())
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", collapsed)
    return [s.strip() for s in sentences if len(s.strip()) > 20]


def _synthesize_extractive_answer(
    query: str,
    retrieval: RetrievalResponse,
    calculation: CalculationResult | None,
) -> str:
    """Build a strictly grounded extractive answer directly from the Top 5 chunks."""
    primary_results = [
        r for r in retrieval.results if r.source_type == "primary_textbook"
    ]
    ref_results = [
        r for r in retrieval.results if r.source_type == "reference_pack"
    ]

    sections: list[str] = []

    if calculation and calculation.solved:
        calc_lines = [
            f"### Numerical Solution (SymPy)",
            f"- **Formula:** `{calculation.symbolic_formula}` ({calculation.formula_name})",
            f"- **Substitution:** `{calculation.substitution}`",
            f"- **Computed Result:** **{calculation.formatted_result}**",
        ]
        if calculation.formula_verified_in_books and calculation.formula_book_title:
            calc_lines.append(
                f"- **Formula Citation:** *{calculation.formula_book_title}*, **PDF p. {calculation.formula_page_number}**"
            )
        else:
            calc_lines.append(
                "- **Formula Citation:** Supporting formula page was not matched in the top retrieved textbook excerpts."
            )
        sections.append("\n".join(calc_lines))

    if primary_results:
        query_words = set(re.findall(r"[a-z0-9]+", query.lower()))
        bullet_points: list[str] = []
        seen_sentences: set[str] = set()

        for res in primary_results[:3]:
            sentences = _split_sentences(res.text)
            if not sentences:
                sentences = [res.snippet]
            # Pick sentences with highest query term overlap
            scored_sents = sorted(
                sentences,
                key=lambda s: len(query_words & set(re.findall(r"[a-z0-9]+", s.lower()))),
                reverse=True,
            )
            chosen = " ".join(scored_sents[:2]).strip()
            if chosen and chosen not in seen_sentences:
                seen_sentences.add(chosen)
                bullet_points.append(
                    f"{chosen} *([{res.book_title}, PDF p. {res.page_number}])*"
                )

        if bullet_points:
            sections.append(
                "### Textbook Explanation\n" + "\n\n".join(bullet_points)
            )

    if ref_results and primary_results:
        top_ref = ref_results[0]
        sections.append(
            f"### Supplementary Reference Pack Note\n"
            f"{top_ref.snippet} *([{top_ref.book_title}, PDF p. {top_ref.page_number}])*"
        )

    return "\n\n".join(sections).strip()


def _synthesize_with_llm(
    query: str,
    retrieval: RetrievalResponse,
    calculation: CalculationResult | None,
    api_key: str,
    model_name: str,
    base_url: str | None = None,
) -> str:
    """Generate a strictly grounded answer using an OpenAI-compatible LLM client."""
    from openai import OpenAI

    client_kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    context_blocks: list[str] = []
    for res in retrieval.results:
        context_blocks.append(
            f"[Rank {res.rank} | source_type={res.source_type} | "
            f"Book: {res.book_title} | Chapter: {res.chapter} | PDF Page: {res.page_number}]\n"
            f"{res.text}"
        )

    calc_block = ""
    if calculation and calculation.solved:
        calc_block = (
            f"\n\nVerified SymPy Calculation:\n"
            f"- Formula: {calculation.symbolic_formula} ({calculation.formula_name})\n"
            f"- Substitution: {calculation.substitution}\n"
            f"- Result: {calculation.formatted_result}\n"
            f"- Formula Textbook Match: {calculation.formula_book_title or 'Not directly matched'} "
            f"(PDF p. {calculation.formula_page_number or 'N/A'})"
        )

    user_prompt = (
        f"Question: {query}\n\n"
        f"Retrieved Top 5 Textbook Excerpts:\n"
        + "\n\n---\n\n".join(context_blocks)
        + calc_block
        + "\n\nProvide a concise, strictly grounded answer with inline citations [Book Title, PDF p. X]."
    )

    completion = client.chat.completions.create(
        model=model_name,
        temperature=0.0,
        messages=[
            {"role": "system", "content": STRICT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = completion.choices[0].message.content
    return (content or "").strip()


class ElectronicsBookAssistant:
    """End-to-end grounded RAG assistant for James M. Fiore textbooks."""

    def __init__(self, config: RetrievalConfig | None = None) -> None:
        self.retriever = HybridRetriever(config=config)
        self.calculator = ElectronicsCalculator()

    def ask(
        self,
        query: str,
        mode: str = "hybrid",
        api_key: str | None = None,
        llm_model: str = "gpt-4o-mini",
        base_url: str | None = None,
    ) -> AssistantResponse:
        """Answer a conceptual or numerical electronics question strictly from the textbooks."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Question cannot be empty.")

        retrieval = self.retriever.search(cleaned_query, mode=mode)
        citations = _build_citations(retrieval.results)

        # If not grounded in the loaded textbooks, clearly state it and stop
        if not retrieval.is_grounded:
            not_found_msg = (
                "The answer to this question is **not present in the provided James M. Fiore textbooks** "
                "(or no sufficiently relevant primary textbook passages were found).\n\n"
                "Please rephrase your question using electronics terminology from the textbooks, "
                "or verify that the relevant textbook PDF is loaded and indexed."
            )
            return AssistantResponse(
                query=cleaned_query,
                answer=not_found_msg,
                found_in_textbooks=False,
                confidence_score=retrieval.confidence_score,
                confidence_label=retrieval.confidence_label,
                citations=citations,
                calculation=None,
                retrieval_mode=retrieval.mode,
                latency_ms=retrieval.latency_ms,
                llm_used="grounded-refusal",
            )

        calculation = self.calculator.solve_query(cleaned_query, retrieval.results)

        resolved_key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        resolved_base_url = (base_url or os.getenv("OPENAI_BASE_URL", "")).strip() or None

        llm_used = "extractive-grounded"
        if resolved_key:
            try:
                answer = _synthesize_with_llm(
                    query=cleaned_query,
                    retrieval=retrieval,
                    calculation=calculation,
                    api_key=resolved_key,
                    model_name=llm_model,
                    base_url=resolved_base_url,
                )
                llm_used = llm_model
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "LLM synthesis failed (%s); falling back to grounded extractive synthesizer.",
                    exc,
                )
                answer = _synthesize_extractive_answer(
                    cleaned_query, retrieval, calculation
                )
        else:
            answer = _synthesize_extractive_answer(
                cleaned_query, retrieval, calculation
            )

        return AssistantResponse(
            query=cleaned_query,
            answer=answer,
            found_in_textbooks=True,
            confidence_score=retrieval.confidence_score,
            confidence_label=retrieval.confidence_label,
            citations=citations,
            calculation=calculation,
            retrieval_mode=retrieval.mode,
            latency_ms=retrieval.latency_ms,
            llm_used=llm_used,
        )
