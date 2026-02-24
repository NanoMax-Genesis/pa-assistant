"""
Short-term (in-memory) conversation buffer.

Keeps the most recent messages per session in a bounded deque so that the
context window sent to the LLM stays within a manageable size.  This is
*not* persisted -- use :class:`MemoryStore` for durable storage.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Optional

from src.providers.base import LLMMessage

logger = logging.getLogger(__name__)

# Default maximum number of messages retained per session.
_DEFAULT_MAXLEN = 50


class ShortTermMemory:
    """
    In-memory rolling buffer of conversation messages, keyed by session id.

    Each session gets its own :class:`~collections.deque` with a fixed
    maximum length.  When the deque is full, the oldest messages are
    silently discarded as new ones are added.
    """

    def __init__(self, maxlen: int = _DEFAULT_MAXLEN) -> None:
        self._maxlen = maxlen
        self._buffers: dict[str, deque[dict[str, str]]] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_buffer(self, session_id: str) -> deque[dict[str, str]]:
        """Return (and lazily create) the deque for *session_id*."""
        if session_id not in self._buffers:
            self._buffers[session_id] = deque(maxlen=self._maxlen)
        return self._buffers[session_id]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add(self, session_id: str, role: str, content: str) -> None:
        """
        Append a message to the session's buffer.

        Parameters
        ----------
        session_id:
            Identifier for the conversation session.
        role:
            Message role (``"user"``, ``"assistant"``, ``"system"``, etc.).
        content:
            The message text.
        """
        buf = self._get_buffer(session_id)
        buf.append({"role": role, "content": content})
        logger.debug(
            "ShortTermMemory: added %s message to session %s (buffer size: %d)",
            role,
            session_id,
            len(buf),
        )

    def get_recent(
        self, session_id: str, count: int = 20
    ) -> list[LLMMessage]:
        """
        Return the most recent *count* messages as :class:`LLMMessage` objects.

        If the buffer contains fewer than *count* messages, all available
        messages are returned.  The list is in chronological order (oldest
        first).
        """
        buf = self._get_buffer(session_id)
        # Take the tail of the deque (most recent messages).
        recent = list(buf)[-count:]
        return [LLMMessage(role=m["role"], content=m["content"]) for m in recent]

    def clear(self, session_id: str) -> None:
        """Remove all buffered messages for the given session."""
        if session_id in self._buffers:
            self._buffers[session_id].clear()
            logger.debug("ShortTermMemory: cleared session %s", session_id)

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    def sessions(self) -> list[str]:
        """Return a list of session ids that currently have buffered messages."""
        return list(self._buffers.keys())

    def __len__(self) -> int:
        """Total number of messages across all sessions."""
        return sum(len(buf) for buf in self._buffers.values())

    def __repr__(self) -> str:
        return (
            f"<ShortTermMemory sessions={len(self._buffers)} "
            f"messages={len(self)} maxlen={self._maxlen}>"
        )
