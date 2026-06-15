"""
Embedding and vector store module.

Embeds text chunks using sentence-transformers and persists them in ChromaDB.
Each chunk is stored with full metadata for downstream filtering.

Embedding model: all-MiniLM-L6-v2
  - 384-dim vectors, fast inference, good semantic quality for English review text
  - MIT licensed, runs locally (no API cost)
  - Context window: 256 tokens — appropriate for our review-sized chunks
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from src.chunking import Chunk

# Default paths
CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "rutgers_reviews"
MODEL_NAME = "all-MiniLM-L6-v2"

# Shared model instance (lazy-loaded)
_model: Optional[SentenceTransformer] = None


def get_model() -> SentenceTransformer:
    """Return a cached SentenceTransformer model."""
    global _model
    if _model is None:
        print(f"Loading embedding model: {MODEL_NAME}...")
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def get_chroma_client(persist_dir: str | Path = CHROMA_DIR) -> chromadb.PersistentClient:
    """Return a ChromaDB persistent client."""
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(persist_dir))


def get_collection(
    client: chromadb.PersistentClient,
    collection_name: str = COLLECTION_NAME,
    create: bool = True,
) -> chromadb.Collection:
    """Get or create the ChromaDB collection."""
    if create:
        return client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
    return client.get_collection(collection_name)


def embed_and_store(
    chunks: list[Chunk],
    persist_dir: str | Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    batch_size: int = 64,
    reset: bool = False,
) -> chromadb.Collection:
    """
    Embed all chunks and upsert them into ChromaDB.

    Args:
        chunks:          Chunks to embed (from chunking.py).
        persist_dir:     Directory for ChromaDB persistence.
        collection_name: ChromaDB collection name.
        batch_size:      Embedding batch size (tune for VRAM/RAM).
        reset:           If True, delete and recreate the collection first.

    Returns:
        The populated ChromaDB collection.
    """
    model = get_model()
    client = get_chroma_client(persist_dir)

    if reset:
        try:
            client.delete_collection(collection_name)
            print(f"Deleted existing collection: {collection_name}")
        except Exception:
            pass

    collection = get_collection(client, collection_name)
    existing_count = collection.count()
    print(f"Collection '{collection_name}' has {existing_count} existing items.")

    # Build ID → chunk map; skip already-indexed IDs
    existing_ids = set()
    if existing_count > 0:
        existing_ids = set(collection.get(include=[])["ids"])

    new_chunks = [c for c in chunks if c.chunk_id not in existing_ids]
    print(f"Embedding {len(new_chunks)} new chunks (skipping {len(chunks) - len(new_chunks)} existing)...")

    if not new_chunks:
        print("Nothing to embed — collection is up to date.")
        return collection

    texts = [c.text for c in new_chunks]
    ids = [c.chunk_id for c in new_chunks]
    metadatas = [c.to_metadata() for c in new_chunks]

    # Embed in batches
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        embeddings = model.encode(batch_texts, show_progress_bar=False, normalize_embeddings=True)
        all_embeddings.extend(embeddings.tolist())
        print(f"  Embedded {min(i + batch_size, len(texts))}/{len(texts)} chunks", end="\r")

    print()

    # Upsert to ChromaDB in batches
    for i in range(0, len(new_chunks), batch_size):
        collection.upsert(
            ids=ids[i : i + batch_size],
            embeddings=all_embeddings[i : i + batch_size],
            documents=texts[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
        )

    print(f"Stored {len(new_chunks)} chunks. Collection now has {collection.count()} items.")
    return collection


def load_collection(
    persist_dir: str | Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> chromadb.Collection:
    """Load an existing ChromaDB collection (raises if not found)."""
    client = get_chroma_client(persist_dir)
    collection = get_collection(client, collection_name, create=False)
    count = collection.count()
    if count == 0:
        raise RuntimeError(
            f"Collection '{collection_name}' is empty. "
            "Run 'python pipeline.py' first to build the index."
        )
    return collection


if __name__ == "__main__":
    from src.ingestion import load_documents
    from src.chunking import chunk_documents

    docs = load_documents()
    chunks = chunk_documents(docs, strategy="review_aware")
    collection = embed_and_store(chunks, reset=True)
    print(f"\nDone. {collection.count()} chunks indexed.")
