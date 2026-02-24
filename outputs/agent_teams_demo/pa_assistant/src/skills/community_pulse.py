"""
Community Pulse skill -- monitors community sentiment and trending topics.

Generates a summary of AI/tech community trends and sentiment based on
available context.  In production, this skill would use a browser agent to
scan social media feeds, forums, and news sites for real-time data.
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
# System prompt for community pulse analysis
# ---------------------------------------------------------------------------

_COMMUNITY_PULSE_SYSTEM_PROMPT = """\
You are a community intelligence analyst for Prompt Advisers, an AI consulting
firm that helps businesses leverage LLMs and AI tools.  Your job is to provide
a pulse check on the AI and technology community.

## Current Date & Time

{current_datetime}

## Output Format

Structure your community pulse report with these sections:

### Trending Topics
- List the most discussed topics in the AI/LLM space right now
- Include brief context for each topic
- Note any major announcements or releases

### Sentiment Analysis
- Overall community sentiment (bullish, bearish, neutral, mixed)
- Key sentiment drivers (positive and negative)
- Any controversies or debates

### Opportunities for Prompt Advisers
- Topics that align with our services
- Potential content ideas based on trending discussions
- Client pain points that are being discussed in the community

### Recommended Actions
- Content to create or share
- Conversations to join
- People or organisations to engage with

## Available Context

{business_context}

{community_context}

## Important Notes

Base your analysis on the context provided and your general knowledge of AI
industry trends.  Be specific about trends and provide actionable insights.
Clearly distinguish between facts from context and general knowledge.
"""


@skill(
    name="community_pulse",
    description="Monitor community sentiment and trending topics in AI/tech",
    triggers=[
        "community pulse",
        "what's trending",
        "sentiment check",
        "community update",
    ],
)
class CommunityPulseSkill(BaseSkill):
    """Generates AI/tech community trend and sentiment reports."""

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

        # Search for community-related information stored in memory.
        community_queries = [
            "AI trends community sentiment",
            "LLM news updates announcements",
            "technology trends social media",
            "competitors market landscape",
        ]

        all_community_facts: list[dict] = []
        seen_ids: set[int] = set()
        for query in community_queries:
            facts = await memory.search(query, limit=5)
            for fact in facts:
                fact_id = fact.get("id")
                if fact_id not in seen_ids:
                    seen_ids.add(fact_id)
                    all_community_facts.append(fact)

        community_context = self._format_section(
            "Community Intelligence", all_community_facts
        )

        # ----- Build the LLM prompt ---------------------------------------
        system = _COMMUNITY_PULSE_SYSTEM_PROMPT.format(
            current_datetime=current_datetime,
            business_context=business_context,
            community_context=community_context,
        )

        user_prompt = (
            f"{message}\n\n"
            "Please provide a comprehensive community pulse report covering "
            "trending topics, sentiment analysis, opportunities, and "
            "recommended actions for Prompt Advisers."
        )

        messages = [LLMMessage(role="user", content=user_prompt)]

        # ----- Generate the report ----------------------------------------
        response = await provider.complete(
            messages=messages,
            system=system,
            temperature=0.7,
        )

        # Note for production use.
        production_note = (
            "\n\n---\n"
            "*Note: This analysis is based on stored context and general "
            "knowledge. In production, this skill uses a browser agent to "
            "scan live feeds from Twitter/X, LinkedIn, Hacker News, Reddit, "
            "and AI newsletters for real-time community intelligence.*"
        )

        content = response.content + production_note

        logger.info(
            "Community pulse report generated for session %s (%d context facts)",
            session_id,
            len(all_community_facts),
        )

        return SkillResult(
            content=content,
            metadata={
                "skill": "community_pulse",
                "session_id": session_id,
                "context_facts_used": len(all_community_facts),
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
