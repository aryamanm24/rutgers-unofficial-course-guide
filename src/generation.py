"""
Grounded response generation module.

Uses the Groq API with a strict context-only system prompt to ensure
responses are grounded in retrieved chunks and never rely on the model's
general knowledge. Every response includes source attribution.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv
from groq import Groq

from src.retrieval import RetrievalResult
from src.memory import ConversationMemory

load_dotenv()

# Model selection.
# llama-3.3-70b-versatile is the recommended default (Groq free tier, best grounding).
# Fallback chain: 70b → 8b-instant → llama3-8b if a model is unavailable.
DEFAULT_MODEL = "llama-3.3-70b-versatile"
FALLBACK_CHAIN = ["llama-3.1-8b-instant", "llama3-8b-8192"]

SYSTEM_PROMPT = """\
You are the Rutgers Unofficial Course Guide — a helpful assistant that answers \
questions about Rutgers University courses and professors based EXCLUSIVELY on \
student reviews and community posts provided to you as context.

STRICT GROUNDING RULES — follow every rule exactly:
1. Answer ONLY from the provided context. Do not use any general knowledge about \
   courses, professors, universities, or any other topic.
2. If the context does not contain enough information, respond ONLY with: \
   "I don't have enough reviews on that topic yet." Do not add anything else. \
   Do not speculate, do not say what is "generally" true, do not offer general advice.
3. Every factual claim in your answer must be traceable to a specific numbered \
   context item. Do not add any fact that is not explicitly stated in the context.
4. Do not begin your response with "Based on the context", "According to the provided \
   documents", or similar framing — just answer directly.
5. When reviews conflict, acknowledge both perspectives rather than picking one side.
6. Be concise: 2–4 short paragraphs or a short list. Do not pad with filler.
7. Do NOT add a Sources section — sources will be appended programmatically.
"""

NO_CONTEXT_RESPONSE = (
    "I don't have enough reviews on that topic yet. "
    "Try rephrasing your question or ask about a specific Rutgers course or professor."
)


@dataclass
class GenerationResult:
    """The LLM's grounded response with programmatically guaranteed source attribution."""
    answer: str
    sources: list[str] = field(default_factory=list)   # display_source strings — always set
    model: str = DEFAULT_MODEL
    retrieved_chunks: list[RetrievalResult] = field(default_factory=list)
    grounded: bool = True   # False when no context was available

    @property
    def answer_with_sources(self) -> str:
        """Full response with sources appended — attribution is always present."""
        if not self.sources or not self.grounded:
            return self.answer
        source_lines = "\n".join(f"  • {s}" for s in self.sources)
        return f"{self.answer}\n\n**Sources:**\n{source_lines}"


def _format_context(results: list[RetrievalResult]) -> str:
    """Format retrieved chunks into a numbered context block for the LLM."""
    if not results:
        return "No relevant reviews found."

    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] Source: {r.display_source}")
        if r.rating:
            lines.append(f"    Rating: {r.rating}/5.0  Difficulty: {r.difficulty}/5.0")
        lines.append(f"    {r.text}")
        lines.append("")

    return "\n".join(lines)


def generate_response(
    query: str,
    retrieved_chunks: list[RetrievalResult],
    memory: Optional[ConversationMemory] = None,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
) -> GenerationResult:
    """
    Generate a grounded answer using the Groq LLM.

    Args:
        query:            The user's question.
        retrieved_chunks: Chunks from the retrieval step.
        memory:           Optional conversation memory for multi-turn context.
        model:            Groq model identifier.
        temperature:      Low temperature keeps answers focused and factual.

    Returns:
        GenerationResult with the answer text and source list.
    """
    # Short-circuit: if no chunks were retrieved, decline immediately without
    # calling the LLM. This guarantees the "not enough information" response is
    # never replaced by an LLM hallucination when context is empty.
    # No API key needed for this path.
    if not retrieved_chunks:
        return GenerationResult(
            answer=NO_CONTEXT_RESPONSE,
            sources=[],
            model=model,
            retrieved_chunks=[],
            grounded=False,
        )

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "your_key_here":
        raise EnvironmentError(
            "GROQ_API_KEY not set. Edit .env and replace 'your_key_here' with your key.\n"
            "Get a free key at: https://console.groq.com"
        )

    client = Groq(api_key=api_key)

    context_block = _format_context(retrieved_chunks)
    history_block = memory.format_for_prompt() if memory and not memory.is_empty else ""

    user_message_parts = []
    if history_block:
        user_message_parts.append(history_block)
    user_message_parts.append(f"CONTEXT (student reviews):\n{context_block}")
    user_message_parts.append(f"QUESTION: {query}")

    user_message = "\n\n".join(user_message_parts)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    # Try the requested model, then walk the fallback chain
    last_error: Exception = RuntimeError("No models available.")
    for attempt_model in [model] + FALLBACK_CHAIN:
        try:
            response = client.chat.completions.create(
                model=attempt_model,
                messages=messages,
                temperature=temperature,
                max_tokens=1024,
            )
            answer = response.choices[0].message.content.strip()
            model = attempt_model
            break
        except Exception as e:
            last_error = e
            continue
    else:
        raise last_error

    # Programmatic source list — always present regardless of whether the LLM
    # remembered to cite sources in its text.
    sources = [r.display_source for r in retrieved_chunks]

    return GenerationResult(
        answer=answer,
        sources=sources,
        model=model,
        retrieved_chunks=retrieved_chunks,
        grounded=True,
    )


if __name__ == "__main__":
    from src.retrieval import get_retriever

    retriever = get_retriever()
    query = "What do students think about CS 214 Systems Programming?"
    results = retriever.search(query, top_k=4, mode="hybrid")
    gen = generate_response(query, results)
    print("\n" + gen.answer)
    print("\nSources:")
    for s in gen.sources:
        print(f"  • {s}")
