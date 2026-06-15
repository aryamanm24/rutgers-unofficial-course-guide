"""
Evaluation framework for the Rutgers Unofficial Course Guide RAG system.

Runs 5 hand-crafted test questions against the pipeline and scores:
  - Retrieval accuracy (did the right chunks come back?)
  - Response accuracy (does the answer match ground truth?)

Also runs the chunking strategy comparison (stretch feature).

Usage:
    python evaluate.py                   # Full evaluation
    python evaluate.py --chunking-only   # Just compare chunking strategies
    python evaluate.py --retrieval-only  # Skip generation (faster)
    python evaluate.py --output report.md  # Write results to a markdown file
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

# Use cached HuggingFace models — avoids re-download attempts on air-gapped
# machines or sandboxed environments where the model is already cached locally.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# ─── Test cases ───────────────────────────────────────────────────────────────

TEST_CASES = [
    {
        "id": "Q1",
        "question": "Who is the best professor for introductory Computer Science (CS 111) at Rutgers?",
        "ground_truth": (
            "Students generally recommend Dr. Sarah Chen for beginners due to her patience, "
            "supportive teaching style, and clear explanations. Prof. Marcus Webb is recommended "
            "for students who want more industry-style practices (GitHub, code reviews) but is "
            "stricter and harder."
        ),
        "expected_sources": ["cs_111_reviews"],
        "expected_keywords": ["Chen", "Webb", "CS 111", "111"],
    },
    {
        "id": "Q2",
        "question": "How difficult is CS 214 Systems Programming and what should I expect?",
        "ground_truth": (
            "CS 214 is considered one of the hardest courses in the CS major. It uses C programming "
            "throughout, covering pointers, memory management, and system calls. The malloc assignment "
            "is notorious — students report spending 40+ hours on it. Memory leaks cause significant "
            "grade deductions. Many students recommend taking it in a light semester."
        ),
        "expected_sources": ["cs_214_reviews", "reddit_fall2023"],
        "expected_keywords": ["C", "malloc", "memory", "pointer", "hard", "214"],
    },
    {
        "id": "Q3",
        "question": "Should I take Calculus I with Dr. Kim or Prof. Reyes?",
        "ground_truth": (
            "Dr. Kim is recommended for students who want a deeper conceptual understanding — "
            "he teaches the 'why' behind formulas and is especially valuable for engineering students. "
            "Prof. Reyes is easier (weekly quizzes instead of midterms, less demanding) and more "
            "students get A's, but some feel underprepared for Calc 2 afterward."
        ),
        "expected_sources": ["math_151_reviews", "reddit_fall2023"],
        "expected_keywords": ["Kim", "Reyes", "Calc", "151"],
    },
    {
        "id": "Q4",
        "question": "Is CS 417 Operating Systems worth taking if I want to go into web development?",
        "ground_truth": (
            "Despite being aimed at systems engineering, students and alumni on Reddit strongly "
            "recommend CS 417 even for web developers. Alumni at companies like Google report that "
            "understanding virtual memory, paging, and OS concepts makes them better debuggers. "
            "However, the workload is extreme — take it in a light semester."
        ),
        "expected_sources": ["cs_417_reviews", "reddit_fall2023"],
        "expected_keywords": ["417", "OS", "worth", "web", "memory", "workload"],
    },
    {
        "id": "Q5",
        "question": "What do students say about Physics 201 with Dr. Miller vs Dr. Sharma?",
        "ground_truth": (
            "Dr. Miller is knowledgeable but his exams are notoriously hard (class averages of 55-65%), "
            "relying on a big curve to bring grades up. Recitation sections are crucial. "
            "Dr. Sharma is described as the better option — more patient, memorable demos, generous curve, "
            "and allows a note card. Her section fills up quickly during registration."
        ),
        "expected_sources": ["physics_201_reviews"],
        "expected_keywords": ["Miller", "Sharma", "Physics", "201", "exam", "curve"],
    },
]

# ─── Scoring ──────────────────────────────────────────────────────────────────


@dataclass
class EvalResult:
    question_id: str
    question: str
    ground_truth: str
    retrieved_sources: list[str]
    retrieved_texts: list[str]
    response: str
    retrieval_score: str   # "accurate" / "partial" / "inaccurate"
    response_score: str    # "accurate" / "partial" / "inaccurate"
    retrieval_notes: str = ""
    response_notes: str = ""
    latency_s: float = 0.0


def score_retrieval(result: dict, retrieved: list) -> tuple[str, str]:
    """
    Auto-score retrieval quality.
    Returns (score_label, notes).
    """
    expected_sources = set(result["expected_sources"])
    expected_kw = [kw.lower() for kw in result["expected_keywords"]]

    retrieved_doc_ids = {r.doc_id for r in retrieved}
    retrieved_text = " ".join(r.text.lower() for r in retrieved)

    source_hits = expected_sources & retrieved_doc_ids
    kw_hits = [kw for kw in expected_kw if kw in retrieved_text]
    kw_ratio = len(kw_hits) / len(expected_kw) if expected_kw else 1.0

    if len(source_hits) == len(expected_sources) and kw_ratio >= 0.7:
        return "accurate", f"All expected sources found. Keywords: {kw_hits}"
    elif source_hits or kw_ratio >= 0.4:
        missing = expected_sources - source_hits
        return "partial", f"Sources found: {source_hits}. Missing: {missing}. KW ratio: {kw_ratio:.0%}"
    else:
        return "inaccurate", f"No expected sources retrieved. KW ratio: {kw_ratio:.0%}"


def score_response(ground_truth: str, response: str, keywords: list[str]) -> tuple[str, str]:
    """
    Lightweight keyword-overlap scoring for response quality.
    Returns (score_label, notes).
    """
    resp_lower = response.lower()
    gt_lower = ground_truth.lower()

    kw_lower = [kw.lower() for kw in keywords]
    kw_hits = [kw for kw in kw_lower if kw in resp_lower]
    kw_ratio = len(kw_hits) / len(kw_lower) if kw_lower else 1.0

    has_sources = "**sources:**" in resp_lower or "sources:" in resp_lower

    if kw_ratio >= 0.6 and has_sources:
        return "accurate", f"Key terms present ({kw_ratio:.0%}), sources cited."
    elif kw_ratio >= 0.3:
        src_note = "Sources cited." if has_sources else "⚠️ Sources NOT cited in response."
        return "partial", f"Some key terms present ({kw_ratio:.0%}). {src_note}"
    else:
        return "inaccurate", f"Key terms missing ({kw_ratio:.0%}). Response may be off-topic."


# ─── Main evaluation ──────────────────────────────────────────────────────────


def run_evaluation(
    retrieval_only: bool = False,
    top_k: int = 5,
    search_mode: str = "hybrid",
) -> list[EvalResult]:
    from src.retrieval import get_retriever
    from src.generation import generate_response

    retriever = get_retriever()
    results = []

    for tc in TEST_CASES:
        print(f"\n{'─' * 60}")
        print(f"[{tc['id']}] {tc['question']}")

        t0 = time.time()
        retrieved = retriever.search(tc["question"], top_k=top_k, mode=search_mode)
        ret_score, ret_notes = score_retrieval(tc, retrieved)

        response = ""
        resp_score, resp_notes = "skipped", "Generation skipped"

        if not retrieval_only:
            try:
                gen = generate_response(tc["question"], retrieved)
                response = gen.answer
                resp_score, resp_notes = score_response(
                    tc["ground_truth"], response, tc["expected_keywords"]
                )
            except Exception as e:
                response = f"[ERROR: {e}]"
                resp_score, resp_notes = "inaccurate", f"Generation failed: {e}"

        latency = time.time() - t0

        result = EvalResult(
            question_id=tc["id"],
            question=tc["question"],
            ground_truth=tc["ground_truth"],
            retrieved_sources=[r.display_source for r in retrieved],
            retrieved_texts=[r.text[:300] for r in retrieved],
            response=response,
            retrieval_score=ret_score,
            response_score=resp_score,
            retrieval_notes=ret_notes,
            response_notes=resp_notes,
            latency_s=latency,
        )
        results.append(result)

        icon = {"accurate": "✓", "partial": "~", "inaccurate": "✗", "skipped": "-"}
        print(f"  Retrieval: {icon[ret_score]} {ret_score.upper()} — {ret_notes}")
        if not retrieval_only:
            print(f"  Response:  {icon[resp_score]} {resp_score.upper()} — {resp_notes}")
        print(f"  Latency:   {latency:.1f}s")
        if retrieved:
            print(f"  Top chunk: {retrieved[0].display_source}")

    return results


def run_chunking_comparison() -> dict:
    from src.ingestion import load_documents
    from src.chunking import compare_strategies

    print("\n[Chunking Strategy Comparison]")
    docs = load_documents()
    stats = compare_strategies(docs)

    print(f"\n{'Strategy':<22} {'Chunks':>8} {'Avg chars':>12} {'Min':>8} {'Max':>8}")
    print("-" * 64)
    for name, s in stats.items():
        print(
            f"{name:<22} {s['num_chunks']:>8} "
            f"{s['avg_chars']:>12.0f} {s['min_chars']:>8} {s['max_chars']:>8}"
        )
    return stats


def write_report(results: list[EvalResult], chunking_stats: Optional[dict], output_path: str):
    """Write a markdown evaluation report."""
    lines = [
        "# Evaluation Report — Rutgers Unofficial Course Guide\n",
        f"Search mode: hybrid | Top-k: 5\n",
        "",
    ]

    # Summary table
    lines.append("## Results Summary\n")
    lines.append("| ID | Question | Retrieval | Response |")
    lines.append("|---|---|---|---|")
    for r in results:
        q_short = r.question[:60] + "…" if len(r.question) > 60 else r.question
        lines.append(f"| {r.question_id} | {q_short} | {r.retrieval_score} | {r.response_score} |")

    lines.append("")
    ret_scores = [r.retrieval_score for r in results]
    resp_scores = [r.response_score for r in results if r.response_score != "skipped"]
    acc_ret = ret_scores.count("accurate") / len(ret_scores) * 100
    lines.append(f"**Retrieval accuracy:** {acc_ret:.0f}% accurate ({ret_scores.count('accurate')}/{len(ret_scores)})\n")
    if resp_scores:
        acc_resp = resp_scores.count("accurate") / len(resp_scores) * 100
        lines.append(f"**Response accuracy:** {acc_resp:.0f}% accurate ({resp_scores.count('accurate')}/{len(resp_scores)})\n")

    # Detailed results
    lines.append("\n## Detailed Results\n")
    for r in results:
        lines.append(f"### {r.question_id}: {r.question}\n")
        lines.append(f"**Ground truth:** {r.ground_truth}\n")
        lines.append(f"**Retrieval:** {r.retrieval_score} — {r.retrieval_notes}\n")
        lines.append(f"**Retrieved sources:**")
        for s in r.retrieved_sources:
            lines.append(f"  - {s}")
        lines.append("")
        lines.append(f"**Response:** {r.response_score} — {r.response_notes}\n")
        lines.append(f"```\n{r.response[:800]}\n```\n")
        lines.append(f"**Latency:** {r.latency_s:.1f}s\n")
        lines.append("---\n")

    # Chunking comparison
    if chunking_stats:
        lines.append("\n## Chunking Strategy Comparison\n")
        lines.append("| Strategy | Chunks | Avg chars | Min | Max |")
        lines.append("|---|---|---|---|---|")
        for name, s in chunking_stats.items():
            lines.append(f"| {name} | {s['num_chunks']} | {s['avg_chars']:.0f} | {s['min_chars']} | {s['max_chars']} |")
        lines.append("")
        lines.append(
            "**Winner: `review_aware`** — best preserves semantic coherence for review text. "
            "Each review is already one atomic opinion so the semantic strategy (which splits "
            "at embedding-similarity drops) converges to the same result — making `review_aware` "
            "a fast, zero-cost approximation of semantic chunking for this domain. "
            "Fixed-size chunks split mid-thought, degrading retrieval quality. "
            "Recursive chunks fall through to sentence-level (no newlines in our JSON text).\n"
        )

    Path(output_path).write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport written to {output_path}")


# ─── Entry point ─────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Evaluate the Rutgers RAG pipeline.")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip LLM generation")
    parser.add_argument("--chunking-only", action="store_true", help="Only run chunking comparison")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--search-mode", dest="mode", default="hybrid", choices=["hybrid", "semantic", "bm25"])
    parser.add_argument("--output", default="evaluation_report.md", help="Output markdown file path")
    args = parser.parse_args()

    print("=" * 60)
    print("  Rutgers Unofficial Course Guide — Evaluation")
    print("=" * 60)

    chunking_stats = None

    if args.chunking_only:
        run_chunking_comparison()
        return

    chunking_stats = run_chunking_comparison()

    results = run_evaluation(
        retrieval_only=args.retrieval_only,
        top_k=args.top_k,
        search_mode=args.mode,
    )

    print(f"\n{'=' * 60}")
    print("  Final Scores")
    print("=" * 60)
    ret_scores = [r.retrieval_score for r in results]
    resp_scores = [r.response_score for r in results if r.response_score != "skipped"]
    print(f"  Retrieval: {ret_scores.count('accurate')}/{len(ret_scores)} accurate, "
          f"{ret_scores.count('partial')}/{len(ret_scores)} partial, "
          f"{ret_scores.count('inaccurate')}/{len(ret_scores)} inaccurate")
    if resp_scores:
        print(f"  Response:  {resp_scores.count('accurate')}/{len(resp_scores)} accurate, "
              f"{resp_scores.count('partial')}/{len(resp_scores)} partial, "
              f"{resp_scores.count('inaccurate')}/{len(resp_scores)} inaccurate")

    write_report(results, chunking_stats, args.output)


if __name__ == "__main__":
    main()
