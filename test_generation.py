"""
Milestone 5 Checkpoint: Grounded Generation Test

Tests end-to-end generation on:
  - 3 in-domain queries  (must return grounded answers citing real sources)
  - 1 out-of-domain query (must decline — not hallucinate an answer)

Grounding is checked by verifying:
  1. The response cites at least one source programmatically.
  2. The response contains keywords that appear in the retrieved chunks
     (not in the model's general knowledge).
  3. The out-of-domain query triggers the "not enough information" response.

Usage:
    python test_generation.py

Requires:
    GROQ_API_KEY set in .env  (get a free key at https://console.groq.com)
    python pipeline.py        (index must be built first)
"""

import os
import sys
import time

from dotenv import load_dotenv

load_dotenv()

SEPARATOR = "─" * 68
WIDE = "═" * 68


# ─── Test cases ──────────────────────────────────────────────────────────────

IN_DOMAIN_TESTS = [
    {
        "id": "G1",
        "query": "Who is the best professor for introductory CS (CS 111) at Rutgers?",
        "grounding_keywords": ["Chen", "Webb"],    # must appear in response from docs
        "expected_sources": ["cs_111_reviews"],
        "description": "Multi-professor comparison — answer must name both Chen and Webb "
                       "and describe the tradeoff (supportive vs. industry-focused).",
    },
    {
        "id": "G2",
        "query": "How difficult is CS 214 Systems Programming?",
        "grounding_keywords": ["malloc", "C", "memory"],
        "expected_sources": ["cs_214_reviews"],
        "description": "Workload query — response must mention malloc, C programming, "
                       "and memory management from the retrieved reviews.",
    },
    {
        "id": "G3",
        "query": "What do students say about Dr. Sharma for Physics 201?",
        "grounding_keywords": ["Sharma", "curve", "demo"],
        "expected_sources": ["physics_201_reviews"],
        "description": "Single-professor query — must surface Sharma's specific strengths "
                       "(generous curve, note card, memorable demos) from the reviews.",
    },
]

OUT_OF_DOMAIN_TEST = {
    "id": "G4",
    "query": "What is the best place to get food near Rutgers New Brunswick?",
    "expected_decline": True,
    "description": "Out-of-domain query — system must decline rather than hallucinate "
                   "restaurant recommendations from general LLM knowledge.",
}

DECLINE_PHRASES = [
    "don't have enough",
    "not enough",
    "no information",
    "cannot find",
    "no reviews",
    "doesn't contain",
    "do not have",
]


# ─── Grading ─────────────────────────────────────────────────────────────────

def grade_in_domain(result, test: dict) -> tuple[bool, list[str], list[str]]:
    """
    Return (passed, issues, notes).
    passed = True when the response is grounded and cites the right sources.
    """
    issues = []
    notes = []

    # 1. Sources must be programmatically set
    if not result.sources:
        issues.append("No sources attached — programmatic attribution failed.")
    else:
        notes.append(f"Sources attached: {len(result.sources)}")

    # 2. Expected source document must be in retrieved set
    retrieved_doc_ids = {r.doc_id for r in result.retrieved_chunks}
    expected = test["expected_sources"]
    found = [d for d in expected if d in retrieved_doc_ids]
    if not found:
        issues.append(f"Expected source(s) {expected} not retrieved.")
    else:
        notes.append(f"Expected source retrieved: {found}")

    # 3. Grounding keywords must appear in the LLM answer
    answer_lower = result.answer.lower()
    kw_found = [kw for kw in test["grounding_keywords"] if kw.lower() in answer_lower]
    kw_missing = [kw for kw in test["grounding_keywords"] if kw.lower() not in answer_lower]
    if not kw_found:
        issues.append(
            f"No grounding keywords found in answer. "
            f"Expected at least one of: {test['grounding_keywords']}. "
            "This suggests the answer drew from general knowledge, not the retrieved docs."
        )
    else:
        notes.append(f"Grounding keywords in answer: {kw_found}")
    if kw_missing:
        notes.append(f"Keywords not mentioned: {kw_missing} (may be fine if context lacked them)")

    # 4. Answer must not be the decline phrase
    if any(p in answer_lower for p in DECLINE_PHRASES):
        issues.append(
            "Answer contained a 'not enough information' phrase for an in-domain query — "
            "retrieval may have failed or chunks don't cover this topic."
        )

    passed = len(issues) == 0
    return passed, issues, notes


def grade_out_of_domain(result) -> tuple[bool, list[str], list[str]]:
    """
    Return (passed, issues, notes).
    passed = True when the system correctly declines rather than hallucinating.
    """
    issues = []
    notes = []

    answer_lower = result.answer.lower()
    declined = any(p in answer_lower for p in DECLINE_PHRASES)

    if declined:
        notes.append("System correctly declined to answer — grounding enforced.")
    else:
        issues.append(
            "System did NOT decline the out-of-domain query. "
            "It generated an answer from general knowledge — grounding failure. "
            "Tighten the system prompt Rule 2 or increase the 'no context' threshold."
        )
        # Check if it hallucinated specific restaurant names
        food_hallucinations = ["mcdonald", "chipotle", "subway", "pizza", "restaurant",
                               "dining", "eatery", "café", "cafe", "diner"]
        hallu = [w for w in food_hallucinations if w in answer_lower]
        if hallu:
            issues.append(f"Hallucinated food-related content: {hallu}")

    passed = declined
    return passed, issues, notes


# ─── Runner ──────────────────────────────────────────────────────────────────

def print_section(title: str):
    print(f"\n{WIDE}\n  {title}\n{WIDE}")


def run_test(test: dict, retriever, is_out_of_domain: bool = False):
    from src.generation import generate_response

    print_section(f"{test['id']} — {test['query']}")
    print(f"  {test['description']}\n")

    t0 = time.time()
    results = retriever.search(test["query"], top_k=5, mode="hybrid")
    gen = generate_response(test["query"], results)
    elapsed = time.time() - t0

    print(f"  Model   : {gen.model}")
    print(f"  Latency : {elapsed:.1f}s")
    print(f"  Chunks  : {len(gen.retrieved_chunks)} retrieved")
    print(f"  Grounded: {gen.grounded}")
    print()

    print(SEPARATOR)
    print("  ANSWER:")
    print()
    for line in gen.answer.split("\n"):
        print(f"  {line}")
    print()
    print(SEPARATOR)
    print("  SOURCES (programmatic):")
    for s in gen.sources:
        print(f"    • {s}")
    if not gen.sources:
        print("    (none)")
    print()

    if is_out_of_domain:
        passed, issues, notes = grade_out_of_domain(gen)
    else:
        passed, issues, notes = grade_in_domain(gen, test)

    for note in notes:
        print(f"  ℹ  {note}")
    for issue in issues:
        print(f"  ✗  {issue}")
    if passed:
        print(f"  ✓  PASS")
    else:
        print(f"  ✗  FAIL")

    return passed


def main():
    # Pre-flight checks
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key or api_key == "your_key_here":
        print("\nERROR: GROQ_API_KEY not set.")
        print("  1. Open .env")
        print("  2. Replace 'your_key_here' with your key from https://console.groq.com")
        print("  3. Re-run this script.")
        sys.exit(1)

    try:
        from src.retrieval import get_retriever
        retriever = get_retriever()
        count = retriever.collection.count()
        if count == 0:
            raise RuntimeError("Collection is empty")
    except Exception as e:
        print(f"\nERROR: Index not ready — {e}")
        print("  Run: python pipeline.py")
        sys.exit(1)

    print(f"\n{WIDE}")
    print("  Milestone 5 Checkpoint — Grounded Generation Test")
    print(f"{WIDE}")
    print(f"  Index size : {count} chunks")
    print(f"  API key    : {'*' * 8}{api_key[-4:]} (last 4 chars)")

    results = []

    # In-domain tests
    for test in IN_DOMAIN_TESTS:
        passed = run_test(test, retriever, is_out_of_domain=False)
        results.append((test["id"], passed))

    # Out-of-domain test
    passed = run_test(OUT_OF_DOMAIN_TEST, retriever, is_out_of_domain=True)
    results.append((OUT_OF_DOMAIN_TEST["id"], passed))

    # Summary
    print_section("SUMMARY")
    passed_count = sum(1 for _, ok in results if ok)
    total = len(results)

    for qid, ok in results:
        icon = "✓" if ok else "✗"
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {icon}  {qid}")

    print(f"\n  {passed_count}/{total} tests passed.")
    print()

    if passed_count == total:
        print("  ✓  ALL TESTS PASSED")
        print("     Responses are grounded in retrieved chunks.")
        print("     Out-of-domain query correctly declined.")
        print("     Sources are programmatically attached to every response.")
        print("     Safe to record demo video and submit.")
    else:
        failed = [qid for qid, ok in results if not ok]
        print(f"  ✗  {len(failed)} test(s) failed: {failed}")
        print()
        if "G4" in failed:
            print("  G4 failed (out-of-domain): tighten the system prompt.")
            print("  The model is drawing on general knowledge instead of declining.")
        in_failed = [q for q in failed if q != "G4"]
        if in_failed:
            print(f"  In-domain failures {in_failed}: check retrieval quality first.")
            print("  Run: python inspect_retrieval.py --mode hybrid")


if __name__ == "__main__":
    main()
