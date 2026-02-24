"""
Invoice Reminder skill -- generates and manages invoice reminders.

Searches memory for invoice and payment-related facts, then composes a
professional payment reminder.  The result always requires human approval
before being sent to the client.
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
# System prompt for invoice reminder generation
# ---------------------------------------------------------------------------

_INVOICE_REMINDER_SYSTEM_PROMPT = """\
You are a professional accounts receivable specialist for Prompt Advisers,
an AI consulting firm.  Your job is to generate polite but firm payment
reminders and invoice follow-ups.

## Current Date & Time

{current_datetime}

## Guidelines

- Be professional, courteous, and firm.
- Reference specific invoice numbers, amounts, and due dates when available.
- Escalate tone progressively based on how overdue the payment is:
  - 1-7 days: Friendly reminder
  - 8-14 days: Firm but polite follow-up
  - 15-30 days: Escalated reminder with urgency
  - 30+ days: Final notice with consequences
- Include payment methods and instructions if available.
- Always include a contact point for questions or disputes.
- Format as a professional email ready to send.
- Include a subject line suggestion.

## Invoice & Payment Information

{invoice_context}

{business_context}

{client_context}
"""


@skill(
    name="invoice_reminder",
    description="Generate and manage invoice reminders",
    triggers=[
        "invoice reminder",
        "send invoice",
        "payment reminder",
        "outstanding invoices",
    ],
)
class InvoiceReminderSkill(BaseSkill):
    """Generates professional invoice reminders requiring human approval."""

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

        # ----- Search memory for invoice / payment facts ------------------
        invoice_queries = [
            "invoice payment outstanding",
            "billing amount due overdue",
            "accounts receivable",
        ]

        all_invoice_facts: list[dict] = []
        seen_ids: set[int] = set()
        for query in invoice_queries:
            facts = await memory.search(query, limit=10)
            for fact in facts:
                fact_id = fact.get("id")
                if fact_id not in seen_ids:
                    seen_ids.add(fact_id)
                    all_invoice_facts.append(fact)

        invoice_context = self._format_invoice_context(all_invoice_facts)

        # Business context for company details and payment info.
        business_facts = await memory.get_business_context()
        business_context = self._format_section(
            "Business Details", business_facts
        )

        # Search for client-specific context.
        client_facts = await memory.search(message, limit=5)
        client_context = self._format_section(
            "Client Context", client_facts
        )

        # ----- Build the LLM prompt ---------------------------------------
        system = _INVOICE_REMINDER_SYSTEM_PROMPT.format(
            current_datetime=current_datetime,
            invoice_context=invoice_context,
            business_context=business_context,
            client_context=client_context,
        )

        user_prompt = (
            f"{message}\n\n"
            "Please generate a professional invoice reminder email based on "
            "the available information. Include a subject line and format it "
            "ready to send. If specific invoice details are not available, "
            "use placeholders like [INVOICE_NUMBER] and [AMOUNT_DUE]."
        )

        messages = [LLMMessage(role="user", content=user_prompt)]

        # ----- Generate the reminder --------------------------------------
        response = await provider.complete(
            messages=messages,
            system=system,
            temperature=0.5,
        )

        logger.info(
            "Invoice reminder generated for session %s (%d invoice facts, "
            "requires approval)",
            session_id,
            len(all_invoice_facts),
        )

        return SkillResult(
            content=response.content,
            metadata={
                "skill": "invoice_reminder",
                "session_id": session_id,
                "invoice_facts_found": len(all_invoice_facts),
                "generated_at": current_datetime,
            },
            requires_approval=True,
            approval_description=(
                "An invoice reminder has been drafted. Please review the "
                "content before it is sent to the client."
            ),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_invoice_context(facts: list[dict]) -> str:
        """Format invoice-related facts into a prompt section."""
        if not facts:
            return (
                "## Invoice Information\n\n"
                "No invoice or payment records found in memory. "
                "The reminder will use placeholder values."
            )

        lines = ["## Invoice Information\n"]
        for fact in facts:
            category = fact.get("category", "")
            key = fact.get("key", "")
            value = fact.get("value", "")
            lines.append(f"- [{category}] **{key}**: {value}")
        return "\n".join(lines)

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
