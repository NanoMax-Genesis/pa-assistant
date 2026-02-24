"""
Draft Email skill -- generates professional emails using business context.

The skill pulls relevant business information from long-term memory (brand
voice, sender details, client history) and instructs the LLM to compose an
email that fits the assistant owner's communication style.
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
# System prompt for email drafting
# ---------------------------------------------------------------------------

_EMAIL_SYSTEM_PROMPT = """\
You are an expert email composer for a professional AI consulting firm called
Prompt Advisers.  Your job is to draft clear, concise, and professional emails.

## Guidelines

- Use a warm but professional tone that reflects the brand voice provided.
- Keep the email focused and actionable.
- Include a clear subject line suggestion at the top (prefixed with
  "Subject: ").
- Use proper salutation and sign-off.
- If the user specifies a recipient, address them by name.
- If the user specifies a purpose, make sure it is addressed directly.
- Avoid filler and unnecessary pleasantries -- be respectful but efficient.
- Format the email with appropriate paragraphs for readability.

{business_context}

{memory_context}
"""


@skill(
    name="draft_email",
    description="Draft professional emails using business context",
    triggers=["draft an email", "write an email", "compose email", "email to"],
)
class DraftEmailSkill(BaseSkill):
    """Generates a professional email draft using the LLM and business context."""

    async def execute(
        self,
        message: str,
        session_id: str,
        provider: "LLMProvider",
        memory: "LongTermMemory",
        approval_gate: "ApprovalGate",
    ) -> SkillResult:
        # ----- Gather context from memory ---------------------------------
        business_facts = await memory.get_business_context()
        business_context = self._format_business_context(business_facts)

        # Search for anything relevant to the email topic.
        relevant_facts = await memory.search(message, limit=5)
        memory_context = self._format_memory_context(relevant_facts)

        # ----- Build the LLM prompt ---------------------------------------
        system = _EMAIL_SYSTEM_PROMPT.format(
            business_context=business_context,
            memory_context=memory_context,
        )

        user_prompt = (
            "Please draft the following email:\n\n"
            f"{message}\n\n"
            "Include a suggested subject line at the top. "
            "Format the email ready to send."
        )

        messages = [LLMMessage(role="user", content=user_prompt)]

        # ----- Generate the email -----------------------------------------
        response = await provider.complete(
            messages=messages,
            system=system,
            temperature=0.7,
        )

        logger.info(
            "Draft email generated for session %s (%d chars)",
            session_id,
            len(response.content),
        )

        return SkillResult(
            content=response.content,
            metadata={"skill": "draft_email", "session_id": session_id},
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_business_context(facts: list[dict]) -> str:
        """Format business facts into a prompt section."""
        if not facts:
            return "## Business Context\n\nNo business context available."

        lines = ["## Business Context\n"]
        for fact in facts:
            key = fact.get("key", "")
            value = fact.get("value", "")
            lines.append(f"- **{key}**: {value}")
        return "\n".join(lines)

    @staticmethod
    def _format_memory_context(facts: list[dict]) -> str:
        """Format relevant memory search results into a prompt section."""
        if not facts:
            return "## Relevant Context\n\nNo additional context found."

        lines = ["## Relevant Context\n"]
        for fact in facts:
            category = fact.get("category", "")
            key = fact.get("key", "")
            value = fact.get("value", "")
            lines.append(f"- [{category}] {key}: {value}")
        return "\n".join(lines)
