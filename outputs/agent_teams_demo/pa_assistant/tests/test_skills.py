"""
Tests for the skill subsystem.

Covers SkillRegistry discovery and lookup, IntentDetector classification,
and individual skill execution with mocked LLM providers.
"""

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.skills.registry import SkillRegistry, _SKILL_REGISTRY, BaseSkill, SkillResult
from src.skills.intent import IntentDetector
from src.providers.base import LLMMessage, LLMResponse, ToolCall
from src.memory.store import MemoryStore
from src.memory.long_term import LongTermMemory
from src.gateway.approval import ApprovalGate

# Import conftest fixtures.
from tests.conftest import MockLLMProvider


# ============================================================================
# SkillRegistry tests
# ============================================================================


class TestSkillRegistry:
    """Tests for skill registration, discovery, and lookup."""

    def test_skill_registry_discover(self):
        """Verify auto_discover finds all 8 skills."""
        registry = SkillRegistry()
        registry.auto_discover()

        skills = registry.list_skills()
        # We expect exactly 8 skill modules:
        # community_pulse, content_repurpose, draft_email, invoice_reminder,
        # meeting_prep, proposal_writer, research, schedule_check
        assert len(skills) >= 8, (
            f"Expected at least 8 skills, got {len(skills)}: "
            f"{[s['name'] for s in skills]}"
        )

    def test_skill_registry_list(self):
        """Verify list_skills returns correct format."""
        registry = SkillRegistry()
        registry.auto_discover()

        skills = registry.list_skills()
        assert isinstance(skills, list)
        for skill in skills:
            assert "name" in skill
            assert "description" in skill
            assert "triggers" in skill
            assert isinstance(skill["name"], str)
            assert isinstance(skill["description"], str)
            assert isinstance(skill["triggers"], list)

    def test_skill_registry_get(self):
        """Get skill by name."""
        registry = SkillRegistry()
        registry.auto_discover()

        skill = registry.get_skill("draft_email")
        assert skill is not None
        assert skill.name == "draft_email"

        # Non-existent skill returns None.
        missing = registry.get_skill("nonexistent_skill")
        assert missing is None

    def test_skill_descriptions(self):
        """Verify get_skill_descriptions() returns a formatted string."""
        registry = SkillRegistry()
        registry.auto_discover()

        descriptions = registry.get_skill_descriptions()
        assert isinstance(descriptions, str)
        assert "draft_email" in descriptions
        assert "content_repurpose" in descriptions
        assert "meeting_prep" in descriptions
        # Should include trigger examples.
        assert "Example triggers:" in descriptions

    def test_skill_registry_get_all_known_skills(self):
        """Verify all 8 expected skills are discoverable by name."""
        registry = SkillRegistry()
        registry.auto_discover()

        expected_names = [
            "community_pulse",
            "content_repurpose",
            "draft_email",
            "invoice_reminder",
            "meeting_prep",
            "proposal_writer",
            "research",
            "schedule_check",
        ]
        for name in expected_names:
            skill = registry.get_skill(name)
            assert skill is not None, f"Skill '{name}' was not discovered"


# ============================================================================
# IntentDetector tests
# ============================================================================


class TestIntentDetector:
    """Tests for LLM-powered intent classification."""

    @pytest.mark.asyncio
    async def test_intent_classification_match(self):
        """Mock provider returns a matching skill -- verify confidence > 0.7."""
        registry = SkillRegistry()
        registry.auto_discover()

        # Create a mock provider that returns a high-confidence classification.
        canned_json = json.dumps({
            "skill_name": "draft_email",
            "confidence": 0.95,
            "parameters": {"recipient": "Sarah", "topic": "project update"},
            "reasoning": "User explicitly asks to draft an email.",
        })
        provider = MockLLMProvider(canned_response=canned_json)

        detector = IntentDetector()
        result = await detector.classify(
            message="Draft an email to Sarah about the project update",
            skill_registry=registry,
            provider=provider,
        )

        assert result["skill_name"] == "draft_email"
        assert result["confidence"] > 0.7
        assert result["parameters"]["recipient"] == "Sarah"

    @pytest.mark.asyncio
    async def test_intent_classification_no_match(self):
        """Mock provider returns low confidence -- verify skill_name is None."""
        registry = SkillRegistry()
        registry.auto_discover()

        canned_json = json.dumps({
            "skill_name": "draft_email",
            "confidence": 0.3,
            "parameters": {},
            "reasoning": "The message is ambiguous.",
        })
        provider = MockLLMProvider(canned_response=canned_json)

        detector = IntentDetector()
        result = await detector.classify(
            message="What's the weather like today?",
            skill_registry=registry,
            provider=provider,
        )

        # Confidence below 0.7 threshold should result in None skill_name.
        assert result["skill_name"] is None
        assert result["confidence"] < 0.7

    @pytest.mark.asyncio
    async def test_intent_classification_null_skill(self):
        """Provider returns null skill_name explicitly."""
        registry = SkillRegistry()
        registry.auto_discover()

        canned_json = json.dumps({
            "skill_name": None,
            "confidence": 0.1,
            "parameters": {},
            "reasoning": "No skill matches the message.",
        })
        provider = MockLLMProvider(canned_response=canned_json)

        detector = IntentDetector()
        result = await detector.classify(
            message="Just chatting",
            skill_registry=registry,
            provider=provider,
        )

        assert result["skill_name"] is None

    @pytest.mark.asyncio
    async def test_intent_classification_invalid_json(self):
        """Provider returns invalid JSON -- should gracefully handle."""
        registry = SkillRegistry()
        registry.auto_discover()

        provider = MockLLMProvider(canned_response="This is not valid JSON at all!")

        detector = IntentDetector()
        result = await detector.classify(
            message="Something random",
            skill_registry=registry,
            provider=provider,
        )

        assert result["skill_name"] is None
        assert result["confidence"] == 0.0

    @pytest.mark.asyncio
    async def test_intent_classification_json_with_code_fences(self):
        """Provider returns JSON wrapped in markdown code fences."""
        registry = SkillRegistry()
        registry.auto_discover()

        inner_json = json.dumps({
            "skill_name": "meeting_prep",
            "confidence": 0.9,
            "parameters": {"client": "Acme"},
            "reasoning": "User wants to prepare for a meeting.",
        })
        canned = f"```json\n{inner_json}\n```"
        provider = MockLLMProvider(canned_response=canned)

        detector = IntentDetector()
        result = await detector.classify(
            message="Prepare for my meeting with Acme",
            skill_registry=registry,
            provider=provider,
        )

        assert result["skill_name"] == "meeting_prep"
        assert result["confidence"] == 0.9


# ============================================================================
# Individual skill execution tests
# ============================================================================


class TestDraftEmailSkill:
    """Tests for the draft_email skill."""

    @pytest.mark.asyncio
    async def test_draft_email_skill(self):
        """Execute draft_email skill with mock provider, verify output."""
        registry = SkillRegistry()
        registry.auto_discover()
        skill = registry.get_skill("draft_email")
        assert skill is not None

        provider = MockLLMProvider(
            canned_response="Subject: Project Update\n\nDear Sarah,\n\nHere is the update..."
        )

        store = MemoryStore(db_path=":memory:")
        await store.init_db()
        memory = LongTermMemory(store=store)
        gate = ApprovalGate(timeout=5)

        result = await skill.execute(
            message="Draft an email to Sarah about the project update",
            session_id="test",
            provider=provider,
            memory=memory,
            approval_gate=gate,
        )

        assert isinstance(result, SkillResult)
        assert "Subject:" in result.content
        assert result.metadata["skill"] == "draft_email"
        assert result.requires_approval is False

        await store.close()


class TestContentRepurposeSkill:
    """Tests for the content_repurpose skill."""

    @pytest.mark.asyncio
    async def test_content_repurpose_skill(self):
        """Execute content_repurpose with mock provider, verify platform detection."""
        registry = SkillRegistry()
        registry.auto_discover()
        skill = registry.get_skill("content_repurpose")
        assert skill is not None

        provider = MockLLMProvider(
            canned_response="Check out our latest AI insights! #AI #LLM"
        )

        store = MemoryStore(db_path=":memory:")
        await store.init_db()
        memory = LongTermMemory(store=store)
        gate = ApprovalGate(timeout=5)

        result = await skill.execute(
            message="Repurpose this blog post for Twitter: AI is changing consulting.",
            session_id="test",
            provider=provider,
            memory=memory,
            approval_gate=gate,
        )

        assert isinstance(result, SkillResult)
        assert result.metadata["platform"] == "twitter"
        assert result.requires_approval is False

        await store.close()

    def test_content_repurpose_platform_detection(self):
        """Verify platform detection from message text."""
        registry = SkillRegistry()
        registry.auto_discover()
        skill = registry.get_skill("content_repurpose")

        # Access the _detect_platform static method.
        assert skill._detect_platform("Rewrite this for LinkedIn") == "linkedin"
        assert skill._detect_platform("Make a tweet about AI") == "twitter"
        assert skill._detect_platform("Post on Instagram") == "instagram"
        assert skill._detect_platform("Share on Facebook") == "facebook"
        assert skill._detect_platform("Write a blog post") == "blog"
        # Default is linkedin.
        assert skill._detect_platform("Repurpose this content") == "linkedin"


class TestMeetingPrepSkill:
    """Tests for the meeting_prep skill."""

    @pytest.mark.asyncio
    async def test_meeting_prep_skill(self):
        """Execute meeting_prep with mock provider."""
        registry = SkillRegistry()
        registry.auto_discover()
        skill = registry.get_skill("meeting_prep")
        assert skill is not None

        provider = MockLLMProvider(
            canned_response=(
                "### Meeting Overview\n"
                "Purpose: Discuss AI integration project\n\n"
                "### Agenda\n"
                "1. Introduction (5 min)\n"
                "2. Project status (15 min)"
            )
        )

        store = MemoryStore(db_path=":memory:")
        await store.init_db()
        memory = LongTermMemory(store=store)
        gate = ApprovalGate(timeout=5)

        result = await skill.execute(
            message="Prepare for meeting with Acme Corp about AI integration",
            session_id="test",
            provider=provider,
            memory=memory,
            approval_gate=gate,
        )

        assert isinstance(result, SkillResult)
        assert "Meeting" in result.content or "Agenda" in result.content
        assert result.metadata["skill"] == "meeting_prep"
        assert result.metadata["client_name"] == "Acme Corp"
        assert result.requires_approval is False

        await store.close()


class TestProposalWriterSkill:
    """Tests for the proposal_writer skill."""

    @pytest.mark.asyncio
    async def test_proposal_writer_approval(self):
        """Verify proposal_writer returns requires_approval=True."""
        registry = SkillRegistry()
        registry.auto_discover()
        skill = registry.get_skill("proposal_writer")
        assert skill is not None

        provider = MockLLMProvider(
            canned_response="# Project Proposal\n\n## Executive Summary\n..."
        )

        store = MemoryStore(db_path=":memory:")
        await store.init_db()
        memory = LongTermMemory(store=store)
        gate = ApprovalGate(timeout=5)

        result = await skill.execute(
            message="Write a proposal for Acme Corp's AI chatbot project",
            session_id="test",
            provider=provider,
            memory=memory,
            approval_gate=gate,
        )

        assert isinstance(result, SkillResult)
        assert result.requires_approval is True
        assert result.approval_description is not None
        assert "proposal" in result.approval_description.lower()

        await store.close()


class TestInvoiceReminderSkill:
    """Tests for the invoice_reminder skill."""

    @pytest.mark.asyncio
    async def test_invoice_reminder_approval(self):
        """Verify invoice_reminder returns requires_approval=True."""
        registry = SkillRegistry()
        registry.auto_discover()
        skill = registry.get_skill("invoice_reminder")
        assert skill is not None

        provider = MockLLMProvider(
            canned_response=(
                "Subject: Invoice Reminder - INV-001\n\n"
                "Dear Client,\n\n"
                "This is a friendly reminder about outstanding invoice..."
            )
        )

        store = MemoryStore(db_path=":memory:")
        await store.init_db()
        memory = LongTermMemory(store=store)
        gate = ApprovalGate(timeout=5)

        result = await skill.execute(
            message="Send an invoice reminder to Acme Corp for invoice #INV-001",
            session_id="test",
            provider=provider,
            memory=memory,
            approval_gate=gate,
        )

        assert isinstance(result, SkillResult)
        assert result.requires_approval is True
        assert result.approval_description is not None
        assert "invoice" in result.approval_description.lower()
        assert result.metadata["skill"] == "invoice_reminder"

        await store.close()
