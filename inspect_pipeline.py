"""
Milestone 3 Checkpoint: Document Pipeline Inspection

Run this script to verify every stage of the ingestion + chunking pipeline
before moving on to embedding. It fulfills the explicit checkpoint requirements:

  1. Print one raw document — confirm cleaning removed nothing useful and left
     no HTML tags, boilerplate, or empty strings.
  2. Show chunk length distribution — catch "all same length" (mechanical split)
     or skewed min/max (fragments or merged blobs).
  3. Print 5 representative chunks and grade each one (GOOD / BAD + reason).
  4. Run automated quality checks with pass/fail results.
  5. Print a final summary you can copy into your README or planning notes.

Usage:
    python inspect_pipeline.py                  # default: review_aware strategy
    python inspect_pipeline.py --strategy fixed_size
    python inspect_pipeline.py --strategy semantic
    python inspect_pipeline.py --strategy recursive
    python inspect_pipeline.py --seed 7         # change which 5 chunks are sampled
"""

import argparse
import random
import sys
from collections import Counter

from src.ingestion import load_documents
from src.chunking import chunk_documents


# ─── Helpers ─────────────────────────────────────────────────────────────────

SEPARATOR = "─" * 65


def print_section(title: str):
    print(f"\n{'═' * 65}")
    print(f"  {title}")
    print("═" * 65)


def grade_chunk(text: str) -> tuple[str, str]:
    """
    Apply the milestone's chunk quality rubric.
    Returns (grade, reason): grade is GOOD, WARN, or BAD.
    """
    length = len(text)

    if length == 0:
        return "BAD", "Empty chunk — splitter produced a zero-length string."
    if length < 40:
        return "BAD", f"Fragment ({length} chars) — too short to carry standalone meaning."
    if length > 1500:
        return "WARN", f"Long chunk ({length} chars) — may dilute similarity search; consider splitting."
    if "<" in text and ">" in text:
        return "BAD", "HTML artifact — cleaning did not remove all tags."
    if any(entity in text for entity in ("&amp;", "&nbsp;", "&lt;", "&gt;", "&#")):
        return "BAD", "HTML entity artifact — run additional cleaning."
    if text.count(".") == 0 and length > 100:
        return "WARN", "No sentence endings — may be a list fragment or truncated sentence."

    return "GOOD", "Self-contained, readable, appropriate length."


# ─── Stage 1: Raw document inspection ────────────────────────────────────────

def inspect_raw_document(docs):
    print_section("STAGE 1 — Raw Document (before any chunking)")
    print("Showing the first loaded document exactly as ingestion.py produced it.")
    print("Verify: no HTML tags, no nav text, no boilerplate.\n")

    d = docs[0]
    print(f"  doc_id   : {d.doc_id}")
    print(f"  source   : {d.source}")
    print(f"  course   : {d.course_name} ({d.course_code})")
    print(f"  professor: {d.professor}")
    print(f"  semester : {d.semester}")
    print(f"  rating   : {d.rating}  difficulty: {d.difficulty}")
    print(f"  length   : {len(d.text)} chars\n")
    print(SEPARATOR)
    print(d.text)
    print(SEPARATOR)

    # Cleaning verification checks
    issues = []
    if "<" in d.text and ">" in d.text:
        issues.append("⚠  HTML tags detected — clean further")
    if any(e in d.text for e in ("&amp;", "&nbsp;", "&#")):
        issues.append("⚠  HTML entities detected — clean further")
    if not d.text.strip():
        issues.append("✗  Document is empty after cleaning")

    if issues:
        for issue in issues:
            print(issue)
    else:
        print("✓  No HTML, no entities, no empty content — cleaning passed.")


# ─── Stage 2: Chunk statistics ────────────────────────────────────────────────

def inspect_chunk_stats(chunks, strategy):
    print_section(f"STAGE 2 — Chunk Statistics  (strategy: {strategy})")

    lengths = sorted(len(c.text) for c in chunks)
    total = len(lengths)
    avg = sum(lengths) / total
    median = lengths[total // 2]

    # Bucket distribution
    buckets = Counter()
    for l in lengths:
        if l < 100:
            buckets["< 100 chars (fragment risk)"] += 1
        elif l < 300:
            buckets["100–299 chars (short)"] += 1
        elif l < 600:
            buckets["300–599 chars (good)"] += 1
        elif l < 1000:
            buckets["600–999 chars (long)"] += 1
        else:
            buckets["≥ 1000 chars (very long)"] += 1

    print(f"  Total chunks : {total}")
    print(f"  Min length   : {lengths[0]} chars")
    print(f"  Max length   : {lengths[-1]} chars")
    print(f"  Average      : {avg:.0f} chars")
    print(f"  Median       : {median} chars\n")

    print("  Length distribution:")
    for label in [
        "< 100 chars (fragment risk)",
        "100–299 chars (short)",
        "300–599 chars (good)",
        "600–999 chars (long)",
        "≥ 1000 chars (very long)",
    ]:
        count = buckets.get(label, 0)
        bar = "█" * count
        print(f"    {label:<35} {count:>4}  {bar}")

    # Source breakdown
    print("\n  Chunks by source:")
    source_counts = Counter(c.source for c in chunks)
    for src, count in sorted(source_counts.items()):
        print(f"    {src:<12} {count}")

    # Range check
    print()
    if total < 50:
        print("⚠  WARN: Fewer than 50 chunks — chunks may be too large. "
              "Specific queries won't match precisely.")
    elif total > 2000:
        print("⚠  WARN: More than 2,000 chunks — chunks may be too small. "
              "Similarity search will struggle to distinguish signal from noise.")
    else:
        print(f"✓  Chunk count {total} is within the healthy 50–2,000 range.")

    # Uniformity check (flag if all chunks are suspiciously close in length)
    if lengths[-1] - lengths[0] < 20 and total > 5:
        print("⚠  WARN: All chunks nearly the same length — may indicate "
              "mechanical fixed splitting without content awareness.")
    else:
        print(f"✓  Length range ({lengths[-1] - lengths[0]} chars spread) "
              "indicates content-aware splitting.")


# ─── Stage 3: 5 representative chunks ────────────────────────────────────────

def inspect_sample_chunks(chunks, seed):
    print_section(f"STAGE 3 — 5 Representative Chunks  (random seed={seed})")
    print("Rubric: GOOD = self-contained, readable, answers a question on its own.")
    print("        WARN = usable but has a minor issue.")
    print("        BAD  = fragment, HTML artifact, or empty — fix before embedding.\n")

    rng = random.Random(seed)
    sample = rng.sample(chunks, min(5, len(chunks)))

    all_good = True
    for i, chunk in enumerate(sample, 1):
        grade, reason = grade_chunk(chunk.text)
        if grade != "GOOD":
            all_good = False

        icon = {"GOOD": "✓", "WARN": "~", "BAD": "✗"}[grade]

        print(f"{SEPARATOR}")
        print(f"Chunk {i} of 5  [{grade}] {icon}  {reason}")
        print(f"  ID       : {chunk.chunk_id}")
        print(f"  Source   : {chunk.source}  |  "
              f"Course: {chunk.course_name or chunk.doc_id}  |  "
              f"Prof: {chunk.professor or 'N/A'}")
        print(f"  Semester : {chunk.semester or 'N/A'}  |  "
              f"Rating: {chunk.rating or 'N/A'}  |  "
              f"Length: {len(chunk.text)} chars")
        print()
        # Print full text (truncated at 500 chars for readability)
        display = chunk.text if len(chunk.text) <= 500 else chunk.text[:497] + "…"
        for line in display.split(". "):
            print(f"    {line.strip()}.")
        print()

    print(SEPARATOR)
    if all_good:
        print("✓  All 5 sampled chunks passed the quality rubric.")
    else:
        print("⚠  One or more chunks failed the rubric — review output above before embedding.")
    return all_good


# ─── Stage 4: Automated quality checks ───────────────────────────────────────

def run_quality_checks(chunks):
    print_section("STAGE 4 — Automated Quality Checks")

    checks = []

    # Check 1: No empty chunks
    empty = [c for c in chunks if not c.text.strip()]
    checks.append((
        "No empty chunks",
        len(empty) == 0,
        f"{len(empty)} empty chunks found" if empty else "all chunks have content",
    ))

    # Check 2: No HTML artifacts
    html = [c for c in chunks if ("<" in c.text and ">" in c.text)
            or any(e in c.text for e in ("&amp;", "&nbsp;", "&#"))]
    checks.append((
        "No HTML artifacts",
        len(html) == 0,
        f"{len(html)} chunks with HTML detected" if html else "no HTML found",
    ))

    # Check 3: No fragments (< 40 chars)
    fragments = [c for c in chunks if len(c.text) < 40]
    checks.append((
        "No fragments (< 40 chars)",
        len(fragments) == 0,
        f"{len(fragments)} fragments found" if fragments else "all chunks ≥ 40 chars",
    ))

    # Check 4: Metadata attached
    missing_meta = [c for c in chunks if not c.doc_id]
    checks.append((
        "All chunks have doc_id",
        len(missing_meta) == 0,
        f"{len(missing_meta)} chunks missing doc_id" if missing_meta else "all chunks have doc_id",
    ))

    # Check 5: Source field populated
    missing_src = [c for c in chunks if not c.source]
    checks.append((
        "All chunks have source field",
        len(missing_src) == 0,
        f"{len(missing_src)} missing source" if missing_src else "all chunks have source",
    ))

    # Check 6: Count in healthy range
    count = len(chunks)
    in_range = 50 <= count <= 2000
    checks.append((
        "Chunk count in 50–2,000 range",
        in_range,
        f"{count} chunks ({'OK' if in_range else 'out of range'})",
    ))

    # Check 7: No duplicate IDs
    ids = [c.chunk_id for c in chunks]
    dupes = len(ids) - len(set(ids))
    checks.append((
        "No duplicate chunk IDs",
        dupes == 0,
        f"{dupes} duplicate IDs" if dupes else "all IDs unique",
    ))

    passed = 0
    for name, ok, detail in checks:
        icon = "✓" if ok else "✗"
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {icon}  {name:<40}  {detail}")
        if ok:
            passed += 1

    print(f"\n  {passed}/{len(checks)} checks passed.")
    return passed == len(checks)


# ─── Summary ─────────────────────────────────────────────────────────────────

def print_summary(strategy, total_chunks, all_quality_ok):
    print_section("SUMMARY")
    print(f"  Strategy       : {strategy}")
    print(f"  Total chunks   : {total_chunks}")
    print(f"  Quality checks : {'ALL PASSED ✓' if all_quality_ok else 'SOME FAILED ✗ — fix before embedding'}")
    print()
    if all_quality_ok:
        print("  Pipeline is ready. Next step: python pipeline.py")
    else:
        print("  Fix the issues flagged above, then re-run this script.")
    print()


# ─── Entry point ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Milestone 3 pipeline checkpoint.")
    parser.add_argument(
        "--strategy",
        default="review_aware",
        choices=["review_aware", "fixed_size", "semantic", "recursive"],
    )
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for the 5-chunk sample (default: 42)")
    parser.add_argument("--docs-dir", default="documents")
    args = parser.parse_args()

    print("\n" + "═" * 65)
    print("  Milestone 3 Checkpoint — Document Pipeline Inspection")
    print("═" * 65)

    docs = load_documents(args.docs_dir)
    if not docs:
        print("ERROR: No documents loaded. Check the documents/ directory.")
        sys.exit(1)

    chunks = chunk_documents(docs, strategy=args.strategy)
    if not chunks:
        print("ERROR: No chunks produced.")
        sys.exit(1)

    inspect_raw_document(docs)
    inspect_chunk_stats(chunks, args.strategy)
    sample_ok = inspect_sample_chunks(chunks, args.seed)
    checks_ok = run_quality_checks(chunks)
    print_summary(args.strategy, len(chunks), sample_ok and checks_ok)


if __name__ == "__main__":
    main()
