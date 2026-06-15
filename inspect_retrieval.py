"""
Milestone 4 Checkpoint: Embedding + Retrieval Inspection

Runs 3 of the 5 evaluation-plan queries against the live ChromaDB index
and grades each result set on:
  - Cosine distance (always computed from raw ChromaDB — must be < 0.50 for top result)
  - Topical relevance (does the chunk actually answer the query?)
  - Source correctness (does it come from the expected document?)

Usage:
    python inspect_retrieval.py               # semantic search (default)
    python inspect_retrieval.py --mode hybrid
    python inspect_retrieval.py --mode bm25
    python inspect_retrieval.py --top-k 5

Note on scoring:
    Cosine distance is always fetched directly from ChromaDB (semantic similarity),
    regardless of the search mode used for ranking. This ensures the "< 0.50"
    milestone threshold is always evaluated against the correct scale.
    - Hybrid and BM25 modes use their own ranking scores for ordering results,
      but distance is always the raw ChromaDB cosine distance.

ChromaDB cosine distance scale (0 = identical, 2 = opposite):
    < 0.30    — strong match
    0.30–0.50 — good match  (milestone threshold: top result must be < 0.50)
    0.50–0.70 — weak match  (flag for review)
    > 0.70    — likely irrelevant
"""

import argparse
import sys

# ─── Test queries drawn from Evaluation Plan ────────────────────────────────

TEST_QUERIES = [
    {
        "id": "Q1",
        "query": "Who is the best professor for introductory Computer Science CS 111?",
        "expected_docs": ["cs_111_reviews"],
        "expected_keywords": ["Chen", "Webb", "111", "intro"],
        "description": "Multi-professor comparison — checks that review_aware chunks keep "
                       "each professor's opinion intact.",
    },
    {
        "id": "Q2",
        "query": "How difficult is CS 214 Systems Programming and what should I expect?",
        "expected_docs": ["cs_214_reviews", "reddit_fall2023"],
        "expected_keywords": ["214", "C", "malloc", "memory", "pointer", "hard"],
        "description": "Quantitative workload query — top chunk should mention malloc, "
                       "memory leaks, and difficulty level.",
    },
    {
        "id": "Q3",
        "query": "Should I take Calculus 1 with Dr Kim or Prof Reyes?",
        "expected_docs": ["math_151_reviews", "reddit_fall2023"],
        "expected_keywords": ["Kim", "Reyes", "Calc", "151"],
        "description": "Named professor comparison across two sources — tests that both "
                       "professors' chunks are retrieved.",
    },
]

SEPARATOR = "─" * 68
WIDE = "═" * 68


def print_section(title: str):
    print(f"\n{WIDE}\n  {title}\n{WIDE}")


def distance_label(dist: float) -> tuple[str, str]:
    """Return (label, icon) for a cosine distance value."""
    if dist < 0.30:
        return "STRONG", "✓✓"
    elif dist < 0.50:
        return "GOOD  ", "✓ "
    elif dist < 0.70:
        return "WEAK  ", "~ "
    else:
        return "POOR  ", "✗ "


def get_cosine_distances(query: str, chunk_ids: list[str], retriever) -> dict[str, float]:
    """
    Fetch raw ChromaDB cosine distances for a set of chunk_ids.
    This is always semantic — decoupled from the ranking mode so we can apply
    the '< 0.50' threshold correctly regardless of hybrid/BM25 ordering.
    """
    from src.embedding import get_model
    model = get_model()
    embedding = model.encode([query], normalize_embeddings=True).tolist()
    result = retriever.collection.query(
        query_embeddings=embedding,
        n_results=min(len(chunk_ids) + 5, retriever.collection.count()),
        include=["distances"],
    )
    id_to_dist = dict(zip(result["ids"][0], result["distances"][0]))
    return id_to_dist


def grade_result_set(results, expected_docs, expected_keywords, id_to_dist):
    """
    Return (passed, issues, top_dist) for a set of retrieved results.
    passed = True if top result cosine distance < 0.50 and at least one expected
             keyword or doc_id appears in the top-3.
    """
    issues = []

    if not results:
        return False, ["No results returned — is the index built? Run python pipeline.py"], 1.0

    top_dist = id_to_dist.get(results[0].chunk_id, 1.0)
    if top_dist >= 0.50:
        issues.append(
            f"Top result cosine distance {top_dist:.4f} ≥ 0.50 — weak match. "
            "Consider larger chunks or re-indexing."
        )

    top3_text = " ".join(r.text.lower() for r in results[:3])
    top3_docs = {r.doc_id for r in results[:3]}

    kw_found = [kw for kw in expected_keywords if kw.lower() in top3_text]
    doc_found = [d for d in expected_docs if d in top3_docs]

    if not kw_found:
        issues.append(
            f"None of the expected keywords {expected_keywords} appeared in top-3 chunks."
        )
    if not doc_found:
        issues.append(
            f"Expected source(s) {expected_docs} not in top-3 results."
        )

    passed = top_dist < 0.50 and (bool(kw_found) or bool(doc_found))
    return passed, issues, top_dist


def run_retrieval_checkpoint(mode: str, top_k: int):
    from src.retrieval import get_retriever

    retriever = get_retriever()

    print_section("RETRIEVAL CHECKPOINT — Embedding + Vector Store")
    print(f"  Index size : {retriever.collection.count()} chunks")
    print(f"  Search mode: {mode}")
    print(f"  Top-k      : {top_k}")

    all_passed = True

    for tc in TEST_QUERIES:
        print_section(f"{tc['id']} — {tc['query']}")
        print(f"  {tc['description']}\n")

        results = retriever.search(tc["query"], top_k=top_k, mode=mode)

        # Always get raw cosine distances from ChromaDB for the threshold check
        id_to_dist = get_cosine_distances(tc["query"], [r.chunk_id for r in results], retriever)

        passed, issues, top_dist = grade_result_set(
            results, tc["expected_docs"], tc["expected_keywords"], id_to_dist
        )
        if not passed:
            all_passed = False

        for rank, r in enumerate(results, 1):
            dist = id_to_dist.get(r.chunk_id, 1.0)
            label, icon = distance_label(dist)

            print(f"  Rank {rank}  [{label}] {icon}  cosine_dist={dist:.4f}  "
                  f"(similarity={1-dist:.4f})")
            print(f"    Source  : {r.display_source}")
            print(f"    doc_id  : {r.doc_id}  |  method: {r.retrieval_method}")
            print()
            for line in r.text.split(". "):
                line = line.strip()
                if line:
                    print(f"    {line}.")
            print()
            print(SEPARATOR)

        # Verdict
        if passed:
            kw_in_top3 = [kw for kw in tc["expected_keywords"]
                          if kw.lower() in " ".join(r.text.lower() for r in results[:3])]
            print(f"  ✓  PASS — top cosine_dist={top_dist:.4f} < 0.50, "
                  f"keywords found: {kw_in_top3}")
        else:
            print(f"  ✗  FAIL")
            for issue in issues:
                print(f"     → {issue}")

    # ── Final summary ──────────────────────────────────────────────────────
    print_section("SUMMARY")
    total = len(TEST_QUERIES)
    passed_count = sum(
        1 for tc in TEST_QUERIES
        for results in [retriever.search(tc["query"], top_k=top_k, mode=mode)]
        for id_to_dist in [get_cosine_distances(tc["query"], [r.chunk_id for r in results], retriever)]
        if grade_result_set(results, tc["expected_docs"], tc["expected_keywords"], id_to_dist)[0]
    )

    print(f"  Queries tested : {total}")
    print(f"  Passed         : {passed_count}/{total}")
    print()

    if passed_count == total:
        print("  ✓  ALL QUERIES PASSED — retrieval is working correctly.")
        print("     Distance scores are below 0.50 and results are topically relevant.")
        print("     Safe to proceed to Milestone 5 (Generation).")
    else:
        print("  ✗  Some queries failed. Debug steps:")
        print("     1. Run:  python inspect_pipeline.py  — verify chunk quality")
        print("     2. Run:  python pipeline.py --reset  — rebuild the index")
        print("     3. Try:  python inspect_retrieval.py --mode hybrid")
        print("     4. Check distance scores — if all > 0.50, chunks may be too short")


def main():
    parser = argparse.ArgumentParser(description="Milestone 4 retrieval checkpoint.")
    parser.add_argument("--mode", default="semantic",
                        choices=["semantic", "hybrid", "bm25"])
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()

    try:
        run_retrieval_checkpoint(args.mode, args.top_k)
    except RuntimeError as e:
        print(f"\nERROR: {e}")
        print("Run 'python pipeline.py' first to build the index.")
        sys.exit(1)


if __name__ == "__main__":
    main()
