"""
Conversation memory module (stretch feature).

Stores previous turns and formats them for inclusion in the LLM prompt,
enabling multi-turn follow-up questions like:
  "Who teaches that course?"
  "What did you say about the workload?"
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Turn:
    """A single conversation turn."""
    user_query: str
    assistant_response: str
    sources: list[str] = field(default_factory=list)  # display_source strings


class ConversationMemory:
    """
    Ring-buffer conversation memory for multi-turn RAG queries.

    The last `max_turns` turns are included in the LLM prompt as context.
    """

    def __init__(self, max_turns: int = 5):
        self.max_turns = max_turns
        self._history: list[Turn] = []

    def add_turn(self, user_query: str, assistant_response: str, sources: list[str] | None = None):
        """Add a completed turn to memory."""
        turn = Turn(
            user_query=user_query,
            assistant_response=assistant_response,
            sources=sources or [],
        )
        self._history.append(turn)
        if len(self._history) > self.max_turns:
            self._history.pop(0)

    def format_for_prompt(self, include_last_n: int = 3) -> str:
        """
        Return a formatted string of recent turns for inclusion before the
        current user question in the LLM prompt.
        """
        if not self._history:
            return ""

        recent = self._history[-include_last_n:]
        lines = ["Previous conversation:"]
        for turn in recent:
            lines.append(f"User: {turn.user_query}")
            # Truncate long responses so we don't overflow the context window
            response_preview = turn.assistant_response
            if len(response_preview) > 600:
                response_preview = response_preview[:600] + "…"
            lines.append(f"Assistant: {response_preview}")
            lines.append("")  # blank line between turns

        return "\n".join(lines)

    def clear(self):
        """Reset conversation history."""
        self._history.clear()

    @property
    def is_empty(self) -> bool:
        return len(self._history) == 0

    @property
    def history(self) -> list[Turn]:
        return list(self._history)

    def __len__(self) -> int:
        return len(self._history)
