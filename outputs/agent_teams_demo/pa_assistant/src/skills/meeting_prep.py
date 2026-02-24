"""
Meeting Prep skill -- generates meeting agendas, talking points, and client briefs.

Extracts the client or topic from the user's message, searches long-term
memory for relevant client history and business context, and produces a
structured meeting preparation document.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from src.providers.base import LLMMessage

from .registry import BaseSkill, SkillResult, skill

if TYPE_CHECKING:
    from src.gateway.approval import ApprovalGate
    from src.memory.long_term import LongTermMemory
    from src.providers.base import LLMProvider

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# System prompt for meeting preparation
# ---------------------------------------------------------------------------

_MEETING_PREP_SYSTEM_PROMPT = """\
You are a meeting preparation specialist for Prompt Advisers, an AI consulting
firm.  Your job is to create comprehensive yet concise meeting preparation
documents.

## Output Format

Structure your meeting prep document with these sections:

### Meeting Overview
- Purpose of the meeting
- Key attendees (if known)
- Recommended duration

### Agenda
- Numbered list of agenda items with time allocations
- Include an ice-breaker or opening topic
- End with next steps / action items slot

### Talking Points
- Key points to raise, organised by agenda item
- Include supporting data or facts from context

### Client Brief (if applicable)
- Client background and history with Prompt Advisers
- Recent interactions or projects
- Known pain points or opportunities
- Relationship notes

### Preparation Checklist
- Documents or materials to prepare
- Questions to ask
- Potential objections or concerns to address

{business_context}

{client_context}

{memory_context}
"""


@skill(
    name="meeting_prep",
    description="Prepare meeting agendas, talking points, and client briefs",
    triggers=[
        "prepare for meeting",
        "meeting prep",
        "meeting with",
        "agenda for",
    ],
)
class MeetingPrepSkill(BaseSkill):
    """Generates structured meeting preparation documents."""

    async def execute(
        self,
        message: str,
        session_id: str,
        provider: "LLMProvider",
        memory: "LongTermMemory",
        approval_gate: "ApprovalGate",
    ) -> SkillResult:
        # ----- Extract client / topic from message ------------------------
        client_name = self._extract_client_name(message)

        # ----- Gather context from memory ---------------------------------
        business_facts = await memory.get_business_context()
        business_context = self._format_section(
            "Business Context", business_facts
        )

        # Search for client-specific information.
        client_facts: list[dict] = []
        if client_name:
            client_facts = await memory.get_client_info(client_name)
        client_context = self._format_client_context(client_name, client_facts)

        # Search for anything else relevant to the meeting topic.
        relevant_facts = await memory.search(message, limit=8)
        memory_context = self._format_section(
            "Additional Context", relevant_facts
        )

        # ----- Build the LLM prompt ---------------------------------------
        system = _MEETING_PREP_SYSTEM_PROMPT.format(
            business_context=business_context,
            client_context=client_context,
            memory_context=memory_context,
        )

        user_prompt = (
            "Please prepare a comprehensive meeting prep document for "
            "the following:\n\n"
            f"{message}\n\n"
            "Include all sections: overview, agenda, talking points, "
            "client brief (if applicable), and preparation checklist."
        )

        messages = [LLMMessage(role="user", content=user_prompt)]

        # ----- Generate the meeting prep ----------------------------------
        response = await provider.complete(
            messages=messages,
            system=system,
            temperature=0.6,
        )

        logger.info(
            "Meeting prep generated for session %s, client=%s (%d chars)",
            session_id,
            client_name or "N/A",
            len(response.content),
        )

        return SkillResult(
            content=response.content,
            metadata={
                "skill": "meeting_prep",
                "client_name": client_name,
                "session_id": session_id,
            },
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_client_name(message: str) -> str | None:
        """
        Attempt to extract a client or person name from the user's message.

        Looks for common patterns like "meeting with <Name>",
        "meeting with the <Company> team", etc.  Returns ``None`` if no
        name can be identified.
        """
        msg_lower = message.lower()

        # Pattern: "meeting with <name>"
        patterns = [
            "meeting with ",
            "call with ",
            "session with ",
            "chat with ",
            "sync with ",
            "prep for ",
        ]

        for pattern in patterns:
            idx = msg_lower.find(pattern)
            if idx != -1:
                rest = message[idx + len(pattern) :].strip()
                # Take the first meaningful segment (up to a punctuation mark
                # or common stop word).
                name_parts: list[str] = []
                for word in rest.split():
                    clean = word.strip(".,;:!?")
                    if clean.lower() in (
                        "about",
                        "regarding",
                        "to",
                        "for",
                        "on",
                        "at",
                        "tomorrow",
                        "today",
                        "next",
                        "this",
                    ):
                        break
                    name_parts.append(clean)
                    if len(name_parts) >= 4:
                        break

                if name_parts:
                    return " ".join(name_parts)

        return None

    @staticmethod
    def _format_section(title: str, facts: list[dict]) -> str:
        """Format a list of facts into a labelled prompt section."""
        if not facts:
            return f"## {title}\n\nNo information available."

        lines = [f"## {title}\n"]
        for fact in facts:
            category = fact.get("category", "")
            key = fact.get("key", "")
            value = fact.get("value", "")
            lines.append(f"- [{category}] **{key}**: {value}")
        return "\n".join(lines)

    @staticmethod
    def _format_client_context(
        client_name: str | None, facts: list[dict]
    ) -> str:
        """Format client-specific information into a prompt section."""
        if not client_name:
            return (
                "## Client Information\n\n"
                "No specific client identified for this meeting."
            )

        if not facts:
            return (
                f"## Client Information: {client_name}\n\n"
                "No prior information about this client in memory."
            )

        lines = [f"## Client Information: {client_name}\n"]
        for fact in facts:
            key = fact.get("key", "")
            value = fact.get("value", "")
            lines.append(f"- **{key}**: {value}")
        return "\n".join(lines)
