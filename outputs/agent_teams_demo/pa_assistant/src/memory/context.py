"""
Dynamic system-prompt assembly for the PA Assistant.

:class:`ContextBuilder` composes a rich system prompt from multiple layers --
base persona, business context, relevant long-term memories, optional
skill-specific instructions, and the current timestamp -- so the LLM always
has the right context for the conversation at hand.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from .long_term import LongTermMemory

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Base system prompt (layer 1)
# ---------------------------------------------------------------------------

_BASE_SYSTEM_PROMPT = """\
You are **PA**, the personal AI assistant for **Prompt Advisers**, an AI \
consulting firm that helps businesses leverage large language models and AI \
tools.

Your responsibilities include:
- Managing schedules, reminders, and to-do items.
- Drafting and reviewing emails, proposals, and other documents.
- Researching topics and summarising findings.
- Answering questions about the company, its services, and clients.
- Coordinating across communication channels (CLI, WhatsApp, Telegram).

Communication style:
- Professional yet approachable.
- Concise -- get to the point, but offer to elaborate when appropriate.
- Proactive -- anticipate follow-up needs when reasonable.
- Honest about limitations -- if you're unsure, say so.
"""


class ContextBuilder:
    """
    Assembles a multi-layer system prompt for each LLM call.

    Layers (in order):
    1. **Base persona** -- static description of the assistant's role.
    2. **Business context** -- company info, services, team, brand voice.
    3. **Relevant memories** -- FTS search results related to the user's
       current message.
    4. **Skill instructions** -- optional per-skill guidance injected by the
       active skill handler.
    5. **Current date/time** -- so the model knows "today".
    """

    def __init__(self, long_term_memory: LongTermMemory) -> None:
        self._ltm = long_term_memory

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def build(
        self,
        session_id: str,
        user_message: str,
        skill_instructions: Optional[str] = None,
    ) -> str:
        """
        Build the full system prompt for the current turn.

        Parameters
        ----------
        session_id:
            The active session (currently used for logging context).
        user_message:
            The latest message from the user -- used to search for relevant
            memories.
        skill_instructions:
            Optional extra instructions injected by a skill handler.

        Returns
        -------
        str
            A single string containing the assembled system prompt.
        """
        sections: list[str] = []

        # Layer 1 -- base persona
        sections.append(_BASE_SYSTEM_PROMPT)

        # Layer 2 -- business context
        business_section = await self._build_business_context()
        if business_section:
            sections.append(business_section)

        # Layer 3 -- relevant memories
        memory_section = await self._build_relevant_memories(user_message)
        if memory_section:
            sections.append(memory_section)

        # Layer 4 -- skill-specific instructions
        if skill_instructions:
            sections.append(
                "## Active Skill Instructions\n\n" + skill_instructions.strip()
            )

        # Layer 5 -- current date/time
        sections.append(self._build_datetime_section())

        prompt = "\n\n---\n\n".join(sections)
        logger.debug(
            "Built system prompt for session %s (%d chars, %d sections)",
            session_id,
            len(prompt),
            len(sections),
        )
        return prompt

    # ------------------------------------------------------------------
    # Private layer builders
    # ------------------------------------------------------------------

    async def _build_business_context(self) -> str:
        """Layer 2: business context facts from long-term memory."""
        facts = await self._ltm.get_business_context()
        if not facts:
            return ""

        lines: list[str] = ["## Business Context\n"]
        for fact in facts:
            key = fact.get("key", "")
            value = fact.get("value", "")

            # Attempt to pretty-print JSON values; fall back to raw string.
            display_value = self._format_fact_value(value)
            lines.append(f"**{key}**: {display_value}")

        return "\n".join(lines)

    async def _build_relevant_memories(self, user_message: str) -> str:
        """Layer 3: FTS search for facts related to the user's message."""
        if not user_message or not user_message.strip():
            return ""

        results = await self._ltm.search(user_message, limit=5)
        if not results:
            return ""

        lines: list[str] = ["## Relevant Memories\n"]
        for fact in results:
            category = fact.get("category", "")
            key = fact.get("key", "")
            value = fact.get("value", "")
            display_value = self._format_fact_value(value)
            lines.append(f"- [{category}] **{key}**: {display_value}")

        return "\n".join(lines)

    @staticmethod
    def _build_datetime_section() -> str:
        """Layer 5: current date and time."""
        now = datetime.now(timezone.utc)
        return (
            "## Current Date & Time\n\n"
            f"{now.strftime('%A, %B %d, %Y at %H:%M UTC')}"
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_fact_value(value: str) -> str:
        """
        If *value* looks like JSON, parse and pretty-print it.  Otherwise
        return it unchanged.
        """
        stripped = value.strip()
        if stripped.startswith(("{", "[")):
            try:
                parsed: Any = json.loads(stripped)
                return json.dumps(parsed, indent=2, ensure_ascii=False)
            except (json.JSONDecodeError, TypeError):
                pass
        return value
