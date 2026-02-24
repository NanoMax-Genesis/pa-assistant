"""
Proposal Writer skill -- generates project proposals and statements of work.

Extracts requirements from the user's message, gathers business context and
service information from memory, and produces a structured proposal document.
The result always requires human approval before being saved or sent.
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
# System prompt for proposal generation
# ---------------------------------------------------------------------------

_PROPOSAL_SYSTEM_PROMPT = """\
You are a senior business development consultant for Prompt Advisers, an AI
consulting firm.  Your job is to create compelling, professional project
proposals and statements of work (SOW).

## Proposal Structure

Generate a complete proposal with these sections:

### 1. Executive Summary
- Brief overview of the proposed project
- Key value proposition
- Why Prompt Advisers is the right partner

### 2. Understanding of Requirements
- Restate the client's needs in your own words
- Identify core challenges and opportunities
- Show that you understand their business context

### 3. Proposed Solution
- Detailed description of the approach
- Methodology and framework
- Technology stack and tools (if applicable)
- How this solution addresses each requirement

### 4. Scope of Work
- Detailed deliverables (numbered list)
- What is included
- What is explicitly excluded (out of scope)

### 5. Timeline & Milestones
- Phase-by-phase breakdown
- Key milestones with estimated dates
- Dependencies and assumptions

### 6. Investment
- Pricing structure (use placeholders like [TBD] if not specified)
- Payment terms
- What's included in the price

### 7. Team & Expertise
- Relevant team experience
- Past project examples (if available in context)
- Certifications or specialisations

### 8. Terms & Conditions
- Standard engagement terms
- Confidentiality
- Intellectual property
- Change request process

### 9. Next Steps
- How to proceed
- Contact information
- Validity period of the proposal

{business_context}

{service_context}

{client_context}
"""


@skill(
    name="proposal_writer",
    description="Generate project proposals and SOWs",
    triggers=[
        "write a proposal",
        "create proposal",
        "draft proposal",
        "SOW for",
    ],
)
class ProposalWriterSkill(BaseSkill):
    """Generates structured project proposals and statements of work."""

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
        business_context = self._format_section(
            "Business Context", business_facts
        )

        # Search for service offerings and pricing information.
        service_facts = await memory.search(
            "services offerings pricing packages", limit=10
        )
        service_context = self._format_section(
            "Services & Offerings", service_facts
        )

        # Search for client-specific context from the message.
        client_facts = await memory.search(message, limit=8)
        client_context = self._format_section(
            "Relevant Client & Project Context", client_facts
        )

        # ----- Build the LLM prompt ---------------------------------------
        system = _PROPOSAL_SYSTEM_PROMPT.format(
            business_context=business_context,
            service_context=service_context,
            client_context=client_context,
        )

        user_prompt = (
            "Please generate a complete project proposal based on the "
            "following requirements:\n\n"
            f"{message}\n\n"
            "Create a professional, comprehensive proposal following the "
            "structure specified. Use placeholder values (e.g. [TBD], "
            "[CLIENT_NAME]) where specific information is not available. "
            "Make the proposal compelling and tailored to the requirements."
        )

        messages = [LLMMessage(role="user", content=user_prompt)]

        # ----- Generate the proposal --------------------------------------
        response = await provider.complete(
            messages=messages,
            system=system,
            temperature=0.6,
        )

        logger.info(
            "Proposal generated for session %s (%d chars, requires approval)",
            session_id,
            len(response.content),
        )

        return SkillResult(
            content=response.content,
            metadata={
                "skill": "proposal_writer",
                "session_id": session_id,
                "document_type": "proposal",
            },
            requires_approval=True,
            approval_description=(
                "A project proposal has been drafted. Please review the "
                "content before it is saved or sent to the client."
            ),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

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
