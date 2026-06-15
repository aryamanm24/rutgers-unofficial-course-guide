"""
Chunking strategies for RAG document processing.

Four strategies are implemented, matching the course-taught taxonomy:

  1. review_aware  — domain-specific: one chunk per review/post (natural boundary).
                     Our chosen default — best preserves semantic coherence for
                     short review text that is already one atomic opinion.

  2. fixed_size    — splits every N characters with overlap, regardless of content.
                     Simple, predictable, no NLP required.
                     Weakness: cuts across sentences and ideas.

  3. semantic      — groups sentences by meaning, splitting at detected topic shifts
                     (cosine-similarity drops between consecutive sentence embeddings).
                     Better for long narratives; requires running an embedding model.

  4. recursive     — tries natural structure first (paragraphs → sentences → words),
                     falling back to smaller units only when a chunk is still too large.
                     Good for inconsistently formatted documents.

Strategy comparison is exposed via compare_strategies() and used by evaluate.py.
"""

import re
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from src.ingestion import Document

# nltk sentence tokenizer — downloaded lazily
_sent_tokenizer = None


def _get_sent_tokenizer():
    global _sent_tokenizer
    if _sent_tokenizer is None:
        try:
            import nltk
            try:
                _sent_tokenizer = nltk.data.load("tokenizers/punkt/english.pickle")
            except LookupError:
                nltk.download("punkt", quiet=True)
                nltk.download("punkt_tab", quiet=True)
                _sent_tokenizer = nltk.data.load("tokenizers/punkt/english.pickle")
        except Exception:
            _sent_tokenizer = None
    return _sent_tokenizer


def _tokenize_sentences(text: str) -> list[str]:
    """Return a list of sentences from text."""
    tokenizer = _get_sent_tokenizer()
    if tokenizer is not None:
        try:
            return tokenizer.tokenize(text)
        except Exception:
            pass
    return re.split(r"(?<=[.!?])\s+", text)


# ─── Data class ──────────────────────────────────────────────────────────────


@dataclass
class Chunk:
    """A text chunk with its associated metadata for embedding and retrieval."""
    text: str
    chunk_id: str
    doc_id: str
    source: str
    source_url: str = ""
    department: str = ""
    course_code: str = ""
    course_name: str = ""
    professor: str = ""
    semester: str = ""
    year: str = ""
    rating: float = 0.0
    difficulty: float = 0.0
    grade: str = ""
    would_take_again: bool = False
    tags: list = field(default_factory=list)
    post_title: str = ""
    chunk_strategy: str = "review_aware"
    chunk_index: int = 0

    def to_metadata(self) -> dict:
        """Return ChromaDB-compatible metadata (all scalar values)."""
        return {
            "doc_id": self.doc_id,
            "source": self.source,
            "source_url": self.source_url,
            "department": self.department,
            "course_code": self.course_code,
            "course_name": self.course_name,
            "professor": self.professor,
            "semester": self.semester,
            "year": self.year,
            "rating": self.rating or 0.0,
            "difficulty": self.difficulty or 0.0,
            "grade": self.grade,
            "would_take_again": bool(self.would_take_again),
            "tags": ", ".join(self.tags) if self.tags else "",
            "post_title": self.post_title,
            "chunk_strategy": self.chunk_strategy,
            "chunk_index": self.chunk_index,
        }


def _make_chunk(doc: Document, text: str, strategy: str, global_idx: int, sub_idx: int = 0) -> Chunk:
    """Convenience constructor that copies all metadata from a Document."""
    abbr = {"review_aware": "ra", "fixed_size": "fs", "semantic": "sem", "recursive": "rec"}
    return Chunk(
        text=text.strip(),
        chunk_id=f"{doc.doc_id}_{abbr.get(strategy, strategy)}_{global_idx}_{sub_idx}",
        doc_id=doc.doc_id,
        source=doc.source,
        source_url=doc.source_url,
        department=doc.department,
        course_code=doc.course_code,
        course_name=doc.course_name,
        professor=doc.professor,
        semester=doc.semester,
        year=doc.year,
        rating=doc.rating or 0.0,
        difficulty=doc.difficulty or 0.0,
        grade=doc.grade,
        would_take_again=bool(doc.would_take_again),
        tags=doc.tags,
        post_title=doc.post_title,
        chunk_strategy=strategy,
        chunk_index=global_idx,
    )


# ─── Strategy 1: Review-aware (domain-specific default) ───────────────────────


def _split_long_text(text: str, max_chars: int = 1200) -> list[str]:
    """Split a long text at sentence boundaries without exceeding max_chars."""
    if len(text) <= max_chars:
        return [text]
    sentences = _tokenize_sentences(text)
    parts, current, cur_len = [], [], 0
    for sent in sentences:
        if cur_len + len(sent) > max_chars and current:
            parts.append(" ".join(current))
            current, cur_len = [sent], len(sent)
        else:
            current.append(sent)
            cur_len += len(sent) + 1
    if current:
        parts.append(" ".join(current))
    return parts or [text]


def chunk_review_aware(
    docs: list[Document],
    max_chars: int = 1200,
    min_chars: int = 60,
) -> list[Chunk]:
    """
    Strategy 1 — DOMAIN-SPECIFIC DEFAULT.

    Each review or Reddit post becomes exactly one chunk.  Very short reviews
    (<min_chars) are merged into the next chunk; very long ones (>max_chars)
    are split at sentence boundaries to stay within the embedding model's
    context window.

    Why this wins for review text:
      Each review is already one atomic opinion — splitting it mid-sentence
      would destroy the attribution ("Prof X is great … except for the exams")
      and make source citation unreliable.
    """
    chunks: list[Chunk] = []
    global_idx = 0
    pending_text = ""

    for doc in docs:
        text = doc.text.strip()
        if not text:
            continue
        if pending_text:
            text = pending_text + " " + text
            pending_text = ""
        if len(text) < min_chars:
            pending_text = text
            continue
        for sub_idx, sub_text in enumerate(_split_long_text(text, max_chars)):
            if sub_text.strip():
                chunks.append(_make_chunk(doc, sub_text, "review_aware", global_idx, sub_idx))
        global_idx += 1

    if pending_text and chunks:
        last = chunks[-1]
        chunks[-1] = _make_chunk(
            doc, last.text + " " + pending_text, "review_aware", last.chunk_index, 0
        )
    return chunks


# ─── Strategy 2: Fixed-size ────────────────────────────────────────────────


def chunk_fixed_size(
    docs: list[Document],
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[Chunk]:
    """
    Strategy 2 — FIXED-SIZE (course baseline).

    Slides every chunk_size-character window across the full text with an
    overlap to preserve some cross-boundary context.

    Pros:  Simple, predictable, no NLP required.
    Cons:  Cuts across sentence and idea boundaries freely.
           'battle against Kaido' in chunk 2 has no context from chunk 1.
    """
    chunks: list[Chunk] = []
    for doc_idx, doc in enumerate(docs):
        text = doc.text.strip()
        if not text:
            continue
        start, sub_idx = 0, 0
        while start < len(text):
            chunk_text = text[start : start + chunk_size].strip()
            if chunk_text:
                chunks.append(_make_chunk(doc, chunk_text, "fixed_size", doc_idx, sub_idx))
            sub_idx += 1
            start += chunk_size - overlap
    return chunks


# ─── Strategy 3: Semantic ─────────────────────────────────────────────────────


def chunk_semantic(
    docs: list[Document],
    similarity_threshold: float = 0.55,
    min_chunk_chars: int = 120,
    max_chunk_chars: int = 1000,
) -> list[Chunk]:
    """
    Strategy 3 — SEMANTIC CHUNKING (course strategy).

    Groups consecutive sentences that share the same topic by measuring
    cosine similarity between their embeddings.  A new chunk begins when
    similarity to the previous sentence drops below similarity_threshold,
    indicating a topic shift.

    Algorithm:
      1. Tokenize each document into sentences.
      2. Embed every sentence with the shared SentenceTransformer model.
      3. Compute cosine similarity between adjacent sentence embeddings.
      4. Split at positions where similarity < threshold (topic boundary).
      5. Merge tiny fragments and split oversized groups.

    Pros:  Preserves meaning across topic shifts; no arbitrary character limit.
    Cons:  Requires running an embedding model at index time (slower to build).

    For short review text that is already one atomic topic, this strategy
    produces nearly identical chunks to review_aware — demonstrating that
    review_aware is a fast, domain-specific approximation of semantic chunking.
    """
    # Lazy import to avoid loading the model unless this strategy is selected
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")

    chunks: list[Chunk] = []

    for doc_idx, doc in enumerate(docs):
        text = doc.text.strip()
        if not text:
            continue

        sentences = _tokenize_sentences(text)
        if len(sentences) <= 2:
            # Too few sentences to detect topic shifts — keep as one chunk
            chunks.append(_make_chunk(doc, text, "semantic", doc_idx, 0))
            continue

        # Embed all sentences at once (batch is fast)
        embeddings = model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)

        # Cosine similarity between adjacent sentences (dot product of unit vectors)
        similarities = [
            float(np.dot(embeddings[i], embeddings[i + 1]))
            for i in range(len(embeddings) - 1)
        ]

        # Find split positions: where similarity drops below threshold
        split_positions = {
            i + 1
            for i, sim in enumerate(similarities)
            if sim < similarity_threshold
        }

        # Build groups of sentences between split points
        groups: list[list[str]] = []
        current_group: list[str] = []
        for i, sent in enumerate(sentences):
            if i in split_positions and current_group:
                groups.append(current_group)
                current_group = []
            current_group.append(sent)
        if current_group:
            groups.append(current_group)

        # Merge tiny groups and split oversized ones
        sub_idx = 0
        merged: list[str] = []
        for group in groups:
            group_text = " ".join(group)
            if len(group_text) < min_chunk_chars and merged:
                merged[-1] += " " + group_text
            else:
                merged.append(group_text)

        for group_text in merged:
            for part in _split_long_text(group_text, max_chunk_chars):
                if part.strip():
                    chunks.append(_make_chunk(doc, part, "semantic", doc_idx, sub_idx))
                    sub_idx += 1

    return chunks


# ─── Strategy 4: Recursive ────────────────────────────────────────────────────


def chunk_recursive(
    docs: list[Document],
    max_chars: int = 600,
    overlap: int = 60,
) -> list[Chunk]:
    """
    Strategy 4 — RECURSIVE CHUNKING (course strategy).

    Tries to split on the most natural document structure first, only falling
    back to finer-grained separators when a chunk is still too large.

    Separator hierarchy (Level 1 → 4):
      Level 1: Double newlines  (\\n\\n) — paragraph boundaries
      Level 2: Single newlines  (\\n)   — line breaks within paragraphs
      Level 3: Sentence endings (.!?)   — sentence boundaries
      Level 4: Spaces            ( )    — individual words (last resort)

    Pros:  Respects natural document structure; handles inconsistent formatting.
    Cons:  More complex to configure; overlap logic is harder to reason about.

    For our JSON reviews (which contain no newlines — text is already normalized
    to single-line strings), this immediately falls through to Level 3 (sentence
    splits), making it equivalent to a sentence-aware strategy on our data.
    """
    SEPARATORS = ["\n\n", "\n", r"(?<=[.!?])\s+", " "]

    def _split_text(text: str, sep_index: int) -> list[str]:
        """Recursively split text using separators[sep_index], going deeper if needed."""
        if len(text) <= max_chars or sep_index >= len(SEPARATORS):
            return [text] if text.strip() else []

        sep = SEPARATORS[sep_index]
        # Use re.split so regex separators work
        parts = re.split(sep, text)

        result: list[str] = []
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if len(part) > max_chars:
                # Chunk still too large — recurse one level deeper
                result.extend(_split_text(part, sep_index + 1))
            else:
                result.append(part)

        # Re-apply overlap by merging short adjacent chunks
        merged: list[str] = []
        carry = ""
        for chunk in result:
            if carry:
                candidate = carry + " " + chunk
                if len(candidate) <= max_chars:
                    carry = candidate
                    continue
                merged.append(carry)
                carry = chunk
            else:
                carry = chunk
        if carry:
            merged.append(carry)

        return merged

    chunks: list[Chunk] = []
    for doc_idx, doc in enumerate(docs):
        text = doc.text.strip()
        if not text:
            continue
        parts = _split_text(text, sep_index=0)
        for sub_idx, part in enumerate(parts):
            if part.strip():
                chunks.append(_make_chunk(doc, part, "recursive", doc_idx, sub_idx))

    return chunks


# ─── Public API ────────────────────────────────────────────────────────────


StrategyName = Literal["review_aware", "fixed_size", "semantic", "recursive"]


def chunk_documents(
    docs: list[Document],
    strategy: StrategyName = "review_aware",
) -> list[Chunk]:
    """
    Chunk a list of Document objects using the specified strategy.

    Strategies:
      review_aware — domain default; one chunk per review (best for our data)
      fixed_size   — simple character window (course baseline)
      semantic     — embedding-based topic boundary detection (course strategy)
      recursive    — structure-first fallback hierarchy (course strategy)
    """
    if strategy == "review_aware":
        return chunk_review_aware(docs)
    elif strategy == "fixed_size":
        return chunk_fixed_size(docs)
    elif strategy == "semantic":
        return chunk_semantic(docs)
    elif strategy == "recursive":
        return chunk_recursive(docs)
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy!r}")


def compare_strategies(docs: list[Document]) -> dict:
    """
    Run all four strategies on the same document set and return summary stats.

    Used by evaluate.py for the chunking comparison stretch feature.
    Note: 'semantic' embeds every sentence during comparison — takes ~10s extra.
    """
    results = {}
    for strategy in ("review_aware", "fixed_size", "semantic", "recursive"):
        print(f"  Running '{strategy}' strategy...", end=" ", flush=True)
        chunks = chunk_documents(docs, strategy=strategy)
        lengths = [len(c.text) for c in chunks]
        results[strategy] = {
            "num_chunks": len(chunks),
            "avg_chars": sum(lengths) / len(lengths) if lengths else 0,
            "min_chars": min(lengths) if lengths else 0,
            "max_chars": max(lengths) if lengths else 0,
            "chunks": chunks,
        }
        print(f"{len(chunks)} chunks")
    return results


if __name__ == "__main__":
    from src.ingestion import load_documents

    docs = load_documents()
    comparison = compare_strategies(docs)
    print("\nChunking strategy comparison:")
    print(f"{'Strategy':<15} {'Chunks':>8} {'Avg chars':>12} {'Min':>8} {'Max':>8}")
    print("-" * 55)
    for name, stats in comparison.items():
        print(
            f"{name:<15} {stats['num_chunks']:>8} "
            f"{stats['avg_chars']:>12.0f} {stats['min_chars']:>8} {stats['max_chars']:>8}"
        )
