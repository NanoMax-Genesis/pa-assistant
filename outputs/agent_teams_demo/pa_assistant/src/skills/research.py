"""
Research skill -- investigates topics, competitors, and market trends.

Builds a structured research brief from the user's message and generates
analysis based on available context and LLM knowledge.  In production,
this skill would delegate to a browser agent for live web research,
aggregating data from multiple sources.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from src.providers.base import LLMMessage

from .registry import BaseSkill, SkillResult, skill

if TYPE_CHECKING:
    from src.gateway.approval import ApprovalGate
    from src.memory.long_term import LongTermMemory
    from src.providers.base import LLMProvider

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# System prompt for research
# ---------------------------------------------------------------------------

_RESEARCH_SYSTEM_PROMPT = """\
You are a senior research analyst for Prompt Advisers, an AI consulting firm
that helps businesses leverage LLMs and AI tools.  Your job is to conduct
thorough research and produce well-structured, actionable reports.

## Current Date & Time

{current_datetime}

## Research Output Format

Structure your research report with these sections:

### Executive Summary
- 2-3 sentence overview of key findings
- Bottom-line conclusion or recommendation

### Background & Context
- Why this research matters for Prompt Advisers
- How it relates to our services and clients

### Key Findings
- Numbered list of major findings
- Support each finding with evidence or reasoning
- Include data points, statistics, or examples where available

### Competitive Landscape (if applicable)
- Key players and their positioning
- Strengths and weaknesses
- Market share or mindshare indicators

### Market Trends
- Current trajectory and momentum
- Emerging patterns or shifts
- Potential disruptions

### Opportunities & Threats
- Actionable opportunities for Prompt Advisers
- Risks or threats to be aware of
- Strategic implications

### Recommendations
- Specific, actionable next steps
- Priority ranking (high / medium / low)
- Resource or effort estimates where possible

### Sources & Methodology
- Note the basis for your analysis
- Caveat any limitations in the research

{business_context}

{existing_research}

## Important

- Be specific and data-driven where possible.
- Clearly distinguish between facts, well-supported inferences, and
  speculation.
- Focus on actionable insights relevant to an AI consulting firm.
- If the research topic is outside your knowledge, say so clearly and
  suggest how to gather the needed information.
"""


@skill(
    name="research",
    description="Research topics, competitors, and market trends",
    triggers=[
        "research",
        "look into",
        "find out about",
        "investigate",
        "analyze market",
    ],
)
class ResearchSkill(BaseSkill):
    """Generates structured research reports on topics, competitors, and markets."""

    async def execute(
        self,
        message: str,
        session_id: str,
        provider: "LLMProvider",
        memory: "LongTermMemory",
        approval_gate: "ApprovalGate",
    ) -> SkillResult:
        now = datetime.now(timezone.utc)
        current_datetime = now.strftime("%A, %B %d, %Y at %H:%M UTC")

        # ----- Gather context from memory ---------------------------------
        business_facts = await memory.get_business_context()
        business_context = self._format_section(
            "Business Context", business_facts
        )

        # Search for any existing research or related facts.
        existing_facts = await memory.search(message, limit=10)
        existing_research = self._format_section(
            "Existing Knowledge & Prior Research", existing_facts
        )

        # ----- Build the LLM prompt ---------------------------------------
        system = _RESEARCH_SYSTEM_PROMPT.format(
            current_datetime=current_datetime,
            business_context=business_context,
            existing_research=existing_research,
        )

        user_prompt = (
            "Please conduct thorough research on the following topic and "
            "produce a structured report:\n\n"
            f"{message}\n\n"
            "Provide actionable insights and clear recommendations. "
            "Be specific and support your findings with evidence where "
            "possible."
        )

        messages = [LLMMessage(role="user", content=user_prompt)]

        # ----- Generate the research report -------------------------------
        response = await provider.complete(
            messages=messages,
            system=system,
            temperature=0.6,
        )

        # Note for production use.
        production_note = (
            "\n\n---\n"
            "*Note: This research is based on stored context and the LLM's "
            "training data. In production, this skill uses a browser agent "
            "to conduct live web research across multiple sources including "
            "industry reports, news sites, social media, and academic "
            "publications for the most current data.*"
        )

        content = response.content + production_note

        logger.info(
            "Research report generated for session %s (%d context facts used)",
            session_id,
            len(existing_facts),
        )

        return SkillResult(
            content=content,
            metadata={
                "skill": "research",
                "session_id": session_id,
                "context_facts_used": len(existing_facts),
                "generated_at": current_datetime,
            },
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
