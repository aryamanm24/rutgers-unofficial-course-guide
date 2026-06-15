"""
Retrieval module — semantic search, BM25 keyword search, and hybrid fusion.

Three retrieval modes:
  semantic  — pure cosine-similarity vector search via ChromaDB
  bm25      — keyword frequency matching (rank_bm25 library)
  hybrid    — Reciprocal Rank Fusion of semantic + BM25 (stretch feature)

Metadata filtering is supported for all modes (department, professor, etc.).
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import chromadb
from rank_bm25 import BM25Okapi

from src.embedding import get_model, get_chroma_client, get_collection, CHROMA_DIR, COLLECTION_NAME

BM25_CACHE_PATH = Path("chroma_db/bm25_corpus.pkl")

# ─── Result dataclass ─────────────────────────────────────────────────────────


@dataclass
class RetrievalResult:
    """A single retrieved chunk with its relevance score and metadata."""
    chunk_id: str
    text: str
    score: float
    source: str
    doc_id: str
    department: str = ""
    course_code: str = ""
    course_name: str = ""
    professor: str = ""
    semester: str = ""
    year: str = ""
    rating: float = 0.0
    difficulty: float = 0.0
    grade: str = ""
    post_title: str = ""
    retrieval_method: str = "semantic"

    @property
    def display_source(self) -> str:
        """Human-readable source label for UI display."""
        if self.source == "reddit":
            title = self.post_title[:60] + "…" if len(self.post_title) > 60 else self.post_title
            return f"Reddit r/rutgers — {title or self.doc_id}"
        course = f"{self.course_name} ({self.course_code})" if self.course_code else self.doc_id
        prof = f" · {self.professor}" if self.professor else ""
        sem = f" · {self.semester}" if self.semester else ""
        return f"{course}{prof}{sem}"


# ─── Retriever class ──────────────────────────────────────────────────────────


class Retriever:
    """
    Unified retriever that supports semantic, BM25, and hybrid search modes.

    Usage:
        retriever = Retriever()
        results = retriever.search("Who is good for CS 214?", top_k=5)
    """

    def __init__(
        self,
        persist_dir: str | Path = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
    ):
        self._persist_dir = Path(persist_dir)
        self._collection_name = collection_name
        self._collection: Optional[chromadb.Collection] = None
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_docs: Optional[list[dict]] = None  # {id, text, metadata}

    @property
    def collection(self) -> chromadb.Collection:
        if self._collection is None:
            client = get_chroma_client(self._persist_dir)
            self._collection = get_collection(client, self._collection_name, create=False)
        return self._collection

    def _load_bm25(self):
        """Build (or load from cache) the BM25 index from the ChromaDB corpus."""
        if self._bm25 is not None:
            return

        cache_path = self._persist_dir / "bm25_corpus.pkl"

        if cache_path.exists():
            with open(cache_path, "rb") as f:
                self._bm25_docs, self._bm25 = pickle.load(f)
            return

        # Fetch all documents from ChromaDB
        result = self.collection.get(include=["documents", "metadatas"])
        ids = result["ids"]
        texts = result["documents"]
        metadatas = result["metadatas"]

        self._bm25_docs = [
            {"id": id_, "text": text, "metadata": meta}
            for id_, text, meta in zip(ids, texts, metadatas)
        ]

        tokenized = [doc["text"].lower().split() for doc in self._bm25_docs]
        self._bm25 = BM25Okapi(tokenized)

        # Cache for next startup
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump((self._bm25_docs, self._bm25), f)

    def _build_where_filter(self, filters: Optional[dict]) -> Optional[dict]:
        """Convert a flat filter dict to a ChromaDB where clause."""
        if not filters:
            return None

        conditions = []
        for key, value in filters.items():
            if value and value != "All":
                conditions.append({key: {"$eq": value}})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def search_semantic(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[dict] = None,
    ) -> list[RetrievalResult]:
        """Pure cosine-similarity vector search."""
        model = get_model()
        query_embedding = model.encode([query], normalize_embeddings=True).tolist()

        where = self._build_where_filter(filters)
        kwargs = {
            "query_embeddings": query_embedding,
            "n_results": min(top_k, self.collection.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)

        output = []
        for i, (chunk_id, text, meta, dist) in enumerate(zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            score = 1.0 - dist  # cosine distance → similarity
            output.append(RetrievalResult(
                chunk_id=chunk_id,
                text=text,
                score=score,
                source=meta.get("source", ""),
                doc_id=meta.get("doc_id", ""),
                department=meta.get("department", ""),
                course_code=meta.get("course_code", ""),
                course_name=meta.get("course_name", ""),
                professor=meta.get("professor", ""),
                semester=meta.get("semester", ""),
                year=meta.get("year", ""),
                rating=float(meta.get("rating", 0)),
                difficulty=float(meta.get("difficulty", 0)),
                grade=meta.get("grade", ""),
                post_title=meta.get("post_title", ""),
                retrieval_method="semantic",
            ))
        return output

    def search_bm25(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[dict] = None,
    ) -> list[RetrievalResult]:
        """BM25 keyword search."""
        self._load_bm25()

        tokenized_query = query.lower().split()
        scores = self._bm25.get_scores(tokenized_query)

        # Apply metadata filters manually
        filtered_docs = self._bm25_docs
        if filters:
            filtered_docs = []
            for doc in self._bm25_docs:
                meta = doc["metadata"]
                match = True
                for k, v in filters.items():
                    if v and v != "All" and meta.get(k) != v:
                        match = False
                        break
                if match:
                    filtered_docs.append(doc)

        # Map doc indices to scores
        doc_index_map = {doc["id"]: i for i, doc in enumerate(self._bm25_docs)}
        scored = [
            (doc, scores[doc_index_map[doc["id"]]])
            for doc in filtered_docs
            if doc["id"] in doc_index_map
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:top_k]

        output = []
        for doc, score in top:
            meta = doc["metadata"]
            output.append(RetrievalResult(
                chunk_id=doc["id"],
                text=doc["text"],
                score=float(score),
                source=meta.get("source", ""),
                doc_id=meta.get("doc_id", ""),
                department=meta.get("department", ""),
                course_code=meta.get("course_code", ""),
                course_name=meta.get("course_name", ""),
                professor=meta.get("professor", ""),
                semester=meta.get("semester", ""),
                year=meta.get("year", ""),
                rating=float(meta.get("rating", 0)),
                difficulty=float(meta.get("difficulty", 0)),
                grade=meta.get("grade", ""),
                post_title=meta.get("post_title", ""),
                retrieval_method="bm25",
            ))
        return output

    def search_hybrid(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[dict] = None,
        rrf_k: int = 60,
        semantic_weight: float = 0.7,
        bm25_weight: float = 0.3,
    ) -> list[RetrievalResult]:
        """
        Hybrid search using Reciprocal Rank Fusion (RRF).

        Combines semantic and BM25 rankings with configurable weights.
        RRF formula: score = w_s * 1/(k + rank_s) + w_b * 1/(k + rank_b)
        """
        fetch_k = max(top_k * 3, 20)

        sem_results = self.search_semantic(query, top_k=fetch_k, filters=filters)
        bm25_results = self.search_bm25(query, top_k=fetch_k, filters=filters)

        # Build rank maps
        sem_rank = {r.chunk_id: i for i, r in enumerate(sem_results)}
        bm25_rank = {r.chunk_id: i for i, r in enumerate(bm25_results)}

        all_ids = set(sem_rank) | set(bm25_rank)

        fused: dict[str, float] = {}
        for chunk_id in all_ids:
            sem_score = semantic_weight / (rrf_k + sem_rank.get(chunk_id, fetch_k))
            bm25_score = bm25_weight / (rrf_k + bm25_rank.get(chunk_id, fetch_k))
            fused[chunk_id] = sem_score + bm25_score

        # Sort by fused score
        sorted_ids = sorted(fused, key=fused.get, reverse=True)[:top_k]

        # Build a lookup from both result sets
        result_map = {r.chunk_id: r for r in sem_results + bm25_results}

        output = []
        for chunk_id in sorted_ids:
            if chunk_id in result_map:
                result = result_map[chunk_id]
                result.score = fused[chunk_id]
                result.retrieval_method = "hybrid"
                output.append(result)

        return output

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "semantic",
        filters: Optional[dict] = None,
    ) -> list[RetrievalResult]:
        """
        Unified search entry point.

        Args:
            query:   User's natural language question.
            top_k:   Number of results to return.
            mode:    "semantic", "bm25", or "hybrid".
            filters: Metadata filter dict, e.g. {"department": "Computer Science"}.
        """
        if mode == "semantic":
            return self.search_semantic(query, top_k=top_k, filters=filters)
        elif mode == "bm25":
            return self.search_bm25(query, top_k=top_k, filters=filters)
        elif mode == "hybrid":
            return self.search_hybrid(query, top_k=top_k, filters=filters)
        else:
            raise ValueError(f"Unknown search mode: {mode!r}")


# ─── Convenience helper ───────────────────────────────────────────────────────


def get_retriever(persist_dir: str | Path = CHROMA_DIR) -> Retriever:
    """Return a Retriever pointed at the default ChromaDB collection."""
    return Retriever(persist_dir=persist_dir)


if __name__ == "__main__":
    retriever = get_retriever()
    query = "Which professor is best for CS 214 Systems Programming?"
    print(f"\nQuery: {query}")
    results = retriever.search(query, top_k=3, mode="hybrid")
    for i, r in enumerate(results, 1):
        print(f"\n[{i}] Score: {r.score:.4f} | {r.display_source}")
        print(f"    {r.text[:200]}...")
