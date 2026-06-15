"""
Pipeline runner: ingestion → chunking → embedding.

Run this once (or whenever you add new documents) to build the vector index:
    python pipeline.py

Options:
    --reset     Delete and rebuild the ChromaDB collection from scratch.
    --strategy  Chunking strategy: review_aware (default), fixed_size, sentence_aware.
    --docs-dir  Path to the documents directory (default: documents/).
    --compare   Run all chunking strategies and print a comparison table, then exit.
"""

import argparse
import sys
import time
from pathlib import Path

from src.ingestion import load_documents
from src.chunking import chunk_documents, compare_strategies
from src.embedding import embed_and_store, CHROMA_DIR


def main():
    parser = argparse.ArgumentParser(description="Build the Rutgers Review RAG index.")
    parser.add_argument("--reset", action="store_true", help="Rebuild index from scratch")
    parser.add_argument(
        "--strategy",
        default="review_aware",
        choices=["review_aware", "fixed_size", "semantic", "recursive"],
        help="Chunking strategy (default: review_aware)",
    )
    parser.add_argument("--docs-dir", default="documents", help="Path to documents directory")
    parser.add_argument("--compare", action="store_true", help="Compare chunking strategies and exit")
    args = parser.parse_args()

    print("=" * 60)
    print("  Rutgers Unofficial Course Guide — Pipeline")
    print("=" * 60)

    # ── Step 1: Ingestion ──────────────────────────────────────────
    print("\n[1/3] Loading documents...")
    t0 = time.time()
    docs = load_documents(args.docs_dir)
    print(f"      Done in {time.time() - t0:.1f}s")

    if not docs:
        print("ERROR: No documents loaded. Check the documents/ directory.")
        sys.exit(1)

    # ── Chunking comparison (optional) ────────────────────────────
    if args.compare:
        print("\n[Chunking Strategy Comparison]")
        stats = compare_strategies(docs)
        print(f"\n{'Strategy':<20} {'Chunks':>8} {'Avg chars':>12} {'Min':>8} {'Max':>8}")
        print("-" * 60)
        for name, s in stats.items():
            print(
                f"{name:<20} {s['num_chunks']:>8} "
                f"{s['avg_chars']:>12.0f} {s['min_chars']:>8} {s['max_chars']:>8}"
            )
        print("\nNote: Use --strategy to pick which one to index.")
        return

    # ── Step 2: Chunking ───────────────────────────────────────────
    print(f"\n[2/3] Chunking documents (strategy: {args.strategy})...")
    t0 = time.time()
    chunks = chunk_documents(docs, strategy=args.strategy)
    print(f"      {len(chunks)} chunks created in {time.time() - t0:.1f}s")

    if not chunks:
        print("ERROR: No chunks produced. Check your chunking strategy.")
        sys.exit(1)

    # Print sample chunk for verification
    sample = chunks[0]
    print(f"\n      Sample chunk [{sample.chunk_id}]:")
    print(f"        Course:    {sample.course_name or sample.doc_id}")
    print(f"        Professor: {sample.professor or 'N/A'}")
    print(f"        Text:      {sample.text[:120]}...")

    # ── Step 3: Embedding + storing ───────────────────────────────
    print(f"\n[3/3] Embedding and storing in ChromaDB ({CHROMA_DIR})...")
    t0 = time.time()
    collection = embed_and_store(chunks, reset=args.reset)
    elapsed = time.time() - t0
    print(f"      Done in {elapsed:.1f}s — {collection.count()} total chunks indexed.")

    # ── Also invalidate BM25 cache so hybrid search picks up new docs ─
    bm25_cache = Path(CHROMA_DIR) / "bm25_corpus.pkl"
    if bm25_cache.exists() and args.reset:
        bm25_cache.unlink()
        print("      BM25 cache cleared.")

    print("\n✓ Pipeline complete. Run 'streamlit run app.py' to start the UI.")


if __name__ == "__main__":
    main()
