"""
Document ingestion module.

Loads Rutgers course/professor review JSON files from the documents/ directory
and produces a flat list of Document objects with text + metadata ready for chunking.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Document:
    """A single source document with raw text and metadata."""
    text: str
    doc_id: str
    source: str                     # "rmp" or "reddit"
    source_url: str = ""
    department: str = ""
    course_code: str = ""
    course_name: str = ""
    professor: str = ""
    semester: str = ""
    year: str = ""
    rating: Optional[float] = None
    difficulty: Optional[float] = None
    grade: str = ""
    would_take_again: Optional[bool] = None
    tags: list = field(default_factory=list)
    post_title: str = ""            # Reddit posts only


def _clean_text(text: str) -> str:
    """Normalize whitespace and remove degenerate content."""
    if not text:
        return ""
    text = " ".join(text.split())
    return text.strip()


def _load_rmp_file(path: Path) -> list[Document]:
    """Parse a Rate-My-Professors-style JSON file into Document objects."""
    docs = []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    doc_id = data.get("document_id", path.stem)
    course_code = data.get("course_code", "")
    course_name = data.get("course_name", "")
    department = data.get("department", "")
    source_url = data.get("source_url", "")

    for professor_entry in data.get("professors", []):
        professor = professor_entry.get("name", "")
        for review in professor_entry.get("reviews", []):
            raw_text = review.get("text", "")
            text = _clean_text(raw_text)
            if not text:
                continue

            semester = review.get("semester", "")
            year = semester.split()[-1] if semester else ""

            docs.append(Document(
                text=text,
                doc_id=doc_id,
                source="rmp",
                source_url=source_url,
                department=department,
                course_code=course_code,
                course_name=course_name,
                professor=professor,
                semester=semester,
                year=year,
                rating=review.get("rating"),
                difficulty=review.get("difficulty"),
                grade=review.get("grade", ""),
                would_take_again=review.get("would_take_again"),
                tags=review.get("tags", []),
            ))
    return docs


def _load_reddit_file(path: Path) -> list[Document]:
    """Parse a Reddit-style JSON file into Document objects (posts + comments)."""
    docs = []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    doc_id = data.get("document_id", path.stem)
    source_url = data.get("source_url", "")
    semester = data.get("semester", "")
    year = semester.split()[-1] if semester else ""

    for post in data.get("posts", []):
        title = post.get("title", "")
        body = post.get("body", "")
        date = post.get("date", "")

        # Build combined post text
        post_parts = []
        if title:
            post_parts.append(f"Post title: {title}")
        if body:
            post_parts.append(f"Post: {body}")

        # Include top comments in the same document
        for comment in post.get("comments", []):
            comment_text = comment.get("text", "")
            if comment_text:
                post_parts.append(f"Comment: {comment_text}")

        full_text = _clean_text(" | ".join(post_parts))
        if not full_text:
            continue

        docs.append(Document(
            text=full_text,
            doc_id=doc_id,
            source="reddit",
            source_url=source_url,
            semester=semester,
            year=year,
            post_title=title,
        ))
    return docs


def load_documents(documents_dir: str | Path = "documents") -> list[Document]:
    """
    Load all JSON documents from the documents/ directory.

    Returns a flat list of Document objects (one per review or Reddit post).
    """
    documents_dir = Path(documents_dir)
    if not documents_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {documents_dir}")

    all_docs: list[Document] = []
    json_files = sorted(documents_dir.glob("*.json"))

    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {documents_dir}")

    for path in json_files:
        if path.name == ".gitkeep":
            continue
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)

            source = data.get("source", "")
            if source == "reddit":
                docs = _load_reddit_file(path)
            else:
                docs = _load_rmp_file(path)

            all_docs.extend(docs)
            print(f"  Loaded {len(docs):>3} documents from {path.name}")
        except Exception as e:
            print(f"  WARNING: Failed to load {path.name}: {e}")

    print(f"\nTotal documents loaded: {len(all_docs)}")
    return all_docs


if __name__ == "__main__":
    docs = load_documents()
    if docs:
        print("\nSample document:")
        d = docs[0]
        print(f"  Course:    {d.course_name} ({d.course_code})")
        print(f"  Professor: {d.professor}")
        print(f"  Source:    {d.source}")
        print(f"  Text:      {d.text[:200]}...")
