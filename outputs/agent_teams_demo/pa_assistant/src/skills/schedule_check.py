"""
Schedule Check skill -- summarises upcoming schedule and events.

Searches long-term memory for schedule-related facts (meetings, deadlines,
events) and formats them into a clear summary.  In production, this skill
would integrate with Google Calendar, Outlook, or a similar calendar API to
pull real-time event data.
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
# System prompt for schedule summarisation
# ---------------------------------------------------------------------------

_SCHEDULE_SYSTEM_PROMPT = """\
You are a scheduling assistant for Prompt Advisers, an AI consulting firm.
Your job is to summarise the user's upcoming schedule and events based on the
information available.

## Current Date & Time

{current_datetime}

## Guidelines

- Present events in chronological order.
- For each event, include: date/time, title/description, participants (if known).
- Group events by day (Today, Tomorrow, This Week, Next Week, etc.).
- Highlight any scheduling conflicts or back-to-back meetings.
- Note any preparation needed for upcoming meetings.
- If no events are found in memory, clearly state that and suggest the user
  add their schedule or connect a calendar integration.
- Be concise but thorough.

## Available Schedule Information

{schedule_context}

{memory_context}
"""


@skill(
    name="schedule_check",
    description="Check and summarize upcoming schedule and events",
    triggers=[
        "check schedule",
        "what's on my calendar",
        "upcoming meetings",
        "schedule for",
    ],
)
class ScheduleCheckSkill(BaseSkill):
    """Checks memory for schedule data and produces a formatted summary."""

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

        # ----- Search memory for schedule-related facts -------------------
        schedule_queries = [
            "schedule meeting calendar event",
            "deadline due date appointment",
            "upcoming call sync",
        ]

        all_schedule_facts: list[dict] = []
        seen_ids: set[int] = set()
        for query in schedule_queries:
            facts = await memory.search(query, limit=10)
            for fact in facts:
                fact_id = fact.get("id")
                if fact_id not in seen_ids:
                    seen_ids.add(fact_id)
                    all_schedule_facts.append(fact)

        schedule_context = self._format_schedule_facts(all_schedule_facts)

        # Also search with the user's original message for specificity.
        relevant_facts = await memory.search(message, limit=5)
        memory_context = self._format_additional_context(relevant_facts)

        # ----- Build the LLM prompt ---------------------------------------
        system = _SCHEDULE_SYSTEM_PROMPT.format(
            current_datetime=current_datetime,
            schedule_context=schedule_context,
            memory_context=memory_context,
        )

        user_prompt = (
            f"{message}\n\n"
            "Please provide a clear summary of my upcoming schedule. "
            "If no events are found, let me know and suggest how I can "
            "add schedule information."
        )

        messages = [LLMMessage(role="user", content=user_prompt)]

        # ----- Generate the summary ---------------------------------------
        response = await provider.complete(
            messages=messages,
            system=system,
            temperature=0.5,
        )

        # Note for production use.
        production_note = (
            "\n\n---\n"
            "*Note: Schedule data is currently sourced from memory only. "
            "In production, this skill integrates with Google Calendar API "
            "for real-time event data.*"
        )

        content = response.content + production_note

        logger.info(
            "Schedule check completed for session %s (%d schedule facts found)",
            session_id,
            len(all_schedule_facts),
        )

        return SkillResult(
            content=content,
            metadata={
                "skill": "schedule_check",
                "session_id": session_id,
                "events_found": len(all_schedule_facts),
                "checked_at": current_datetime,
            },
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_schedule_facts(facts: list[dict]) -> str:
        """Format schedule-related facts into a prompt section."""
        if not facts:
            return (
                "No schedule events found in memory. The user may need to "
                "add events manually or connect a calendar integration."
            )

        lines = ["The following schedule-related information was found:\n"]
        for fact in facts:
            category = fact.get("category", "")
            key = fact.get("key", "")
            value = fact.get("value", "")
            lines.append(f"- [{category}] **{key}**: {value}")
        return "\n".join(lines)

    @staticmethod
    def _format_additional_context(facts: list[dict]) -> str:
        """Format additional relevant context."""
        if not facts:
            return ""

        lines = ["## Additional Context\n"]
        for fact in facts:
            key = fact.get("key", "")
            value = fact.get("value", "")
            lines.append(f"- **{key}**: {value}")
        return "\n".join(lines)
