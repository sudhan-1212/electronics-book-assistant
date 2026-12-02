"""Benchmark script comparing Vector Baseline vs Hybrid Search + Reranker."""

from __future__ import annotations

import statistics

from scripts.hybrid_search import HybridRetriever

EVAL_QUERIES: list[tuple[str, list[str]]] = [
    ("Explain Kirchhoff's Voltage Law and loop equations", ["kirchhoff", "voltage", "loop"]),
    ("How does Thevenin's theorem simplify a linear circuit?", ["thevenin", "equivalent", "resistance"]),
    ("Calculate capacitive reactance of 10 uF at 1 kHz", ["reactance", "capacitor", "frequency"]),
    ("What is series resonance and resonant frequency?", ["resonant", "resonance", "inductor"]),
    ("Explain RMS value compared to peak voltage in AC circuits", ["rms", "peak", "sine"]),
]


def run_benchmark() -> None:
    """Run paired latency and keyword-coverage benchmark across both modes."""
    retriever = HybridRetriever()
    retriever.load()

    for mode in ("vector", "hybrid"):
        latencies: list[float] = []
        confidences: list[float] = []
        recall_scores: list[float] = []

        for query, expected_terms in EVAL_QUERIES:
            resp = retriever.search(query, mode=mode)
            latencies.append(resp.latency_ms)
            confidences.append(resp.confidence_score)
            combined_text = " ".join(r.text.lower() for r in resp.results)
            hits = sum(1 for term in expected_terms if term in combined_text)
            recall_scores.append(hits / len(expected_terms))

        print(f"=== Mode: {mode.upper()} ===")
        print(f"  Avg Latency (ms):    {statistics.mean(latencies):.2f}")
        print(f"  Avg Confidence:      {statistics.mean(confidences):.3f}")
        print(f"  Top-5 Term Coverage: {statistics.mean(recall_scores) * 100:.1f}%")


if __name__ == "__main__":
    run_benchmark()
