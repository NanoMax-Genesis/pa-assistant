"""
Tests for the memory subsystem.

Covers MemoryStore (SQLite tables, messages, facts, FTS5), ShortTermMemory
(in-memory deque buffer), LongTermMemory (learn/search facade), and
ContextBuilder (multi-layer system prompt assembly).
"""

import json
import sys
import tempfile
from pathlib import Path

import pytest
import pytest_asyncio

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.memory.store import MemoryStore
from src.memory.short_term import ShortTermMemory
from src.memory.long_term import LongTermMemory
from src.memory.context import ContextBuilder
from src.providers.base import LLMMessage


# ============================================================================
# MemoryStore tests
# ============================================================================


class TestMemoryStoreInit:
    """Tests for database initialisation."""

    @pytest.mark.asyncio
    async def test_init_db(self):
        """Verify that init_db creates the required tables."""
        store = MemoryStore(db_path=":memory:")
        await store.init_db()

        db = store._ensure_db()
        # Check that the sessions table exists.
        cursor = await db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='sessions'"
        )
        row = await cursor.fetchone()
        assert row is not None

        # Check that the messages table exists.
        cursor = await db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='messages'"
        )
        row = await cursor.fetchone()
        assert row is not None

        # Check that the facts table exists.
        cursor = await db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='facts'"
        )
        row = await cursor.fetchone()
        assert row is not None

        # Check that the FTS5 virtual table exists.
        cursor = await db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='facts_fts'"
        )
        row = await cursor.fetchone()
        assert row is not None

        await store.close()

    @pytest.mark.asyncio
    async def test_init_db_idempotent(self):
        """Calling init_db twice should not raise."""
        store = MemoryStore(db_path=":memory:")
        await store.init_db()
        await store.init_db()  # Should not raise.
        await store.close()


class TestMemoryStoreMessages:
    """Tests for message storage and retrieval."""

    @pytest.mark.asyncio
    async def test_save_and_get_messages(self, memory_store: MemoryStore):
        """Save messages and retrieve them by session."""
        await memory_store.save_message("sess1", "user", "Hello")
        await memory_store.save_message("sess1", "assistant", "Hi there!")

        messages = await memory_store.get_messages("sess1")
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "Hello"
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == "Hi there!"

    @pytest.mark.asyncio
    async def test_message_ordering(self, memory_store: MemoryStore):
        """Verify messages come back in chronological order (oldest first)."""
        for i in range(5):
            await memory_store.save_message("sess_order", "user", f"Message {i}")

        messages = await memory_store.get_messages("sess_order")
        assert len(messages) == 5
        for i, msg in enumerate(messages):
            assert msg["content"] == f"Message {i}"

    @pytest.mark.asyncio
    async def test_get_messages_limit(self, memory_store: MemoryStore):
        """Verify the limit parameter works correctly."""
        for i in range(10):
            await memory_store.save_message("sess_limit", "user", f"Msg {i}")

        messages = await memory_store.get_messages("sess_limit", limit=3)
        # Should return the 3 most recent messages.
        assert len(messages) == 3
        # They should be the last 3 chronologically.
        assert messages[0]["content"] == "Msg 7"
        assert messages[1]["content"] == "Msg 8"
        assert messages[2]["content"] == "Msg 9"

    @pytest.mark.asyncio
    async def test_get_messages_empty_session(self, memory_store: MemoryStore):
        """Retrieving messages from a non-existent session returns empty list."""
        messages = await memory_store.get_messages("nonexistent")
        assert messages == []

    @pytest.mark.asyncio
    async def test_save_message_with_metadata(self, memory_store: MemoryStore):
        """Verify metadata is stored as JSON."""
        meta = {"channel": "telegram", "user_id": 12345}
        await memory_store.save_message("sess_meta", "user", "Hello", metadata=meta)

        messages = await memory_store.get_messages("sess_meta")
        assert len(messages) == 1
        stored_meta = json.loads(messages[0]["metadata"])
        assert stored_meta["channel"] == "telegram"


class TestMemoryStoreFacts:
    """Tests for fact storage and full-text search."""

    @pytest.mark.asyncio
    async def test_save_and_search_facts(self, memory_store: MemoryStore):
        """Save facts and search via FTS5."""
        await memory_store.save_fact("business", "company_name", "Prompt Advisers")
        await memory_store.save_fact("business", "industry", "AI consulting")

        results = await memory_store.search_facts("Prompt Advisers")
        assert len(results) >= 1
        found_names = [r["key"] for r in results]
        assert "company_name" in found_names

    @pytest.mark.asyncio
    async def test_fts5_search_relevance(self, memory_store: MemoryStore):
        """Multiple facts -- verify search returns relevant ones."""
        await memory_store.save_fact("business", "company_name", "Prompt Advisers")
        await memory_store.save_fact("clients", "client_alpha", "Alpha Corp - AI integration project")
        await memory_store.save_fact("clients", "client_beta", "Beta Inc - data pipeline")
        await memory_store.save_fact("general", "meeting_tool", "Google Meet")

        # Search for "Alpha" should find client_alpha.
        results = await memory_store.search_facts("Alpha")
        assert len(results) >= 1
        found_keys = [r["key"] for r in results]
        assert "client_alpha" in found_keys

        # Search for "pipeline" should find client_beta.
        results = await memory_store.search_facts("pipeline")
        assert len(results) >= 1
        found_keys = [r["key"] for r in results]
        assert "client_beta" in found_keys

    @pytest.mark.asyncio
    async def test_get_facts_by_category(self, memory_store: MemoryStore):
        """Filter facts by category."""
        await memory_store.save_fact("business", "name", "Prompt Advisers")
        await memory_store.save_fact("business", "industry", "AI consulting")
        await memory_store.save_fact("clients", "client_1", "Acme Corp")

        business_facts = await memory_store.get_facts_by_category("business")
        assert len(business_facts) == 2
        categories = {f["category"] for f in business_facts}
        assert categories == {"business"}

        client_facts = await memory_store.get_facts_by_category("clients")
        assert len(client_facts) == 1
        assert client_facts[0]["key"] == "client_1"

    @pytest.mark.asyncio
    async def test_save_fact_upsert(self, memory_store: MemoryStore):
        """Saving a fact with the same (category, key) updates the value."""
        await memory_store.save_fact("business", "name", "Old Name")
        await memory_store.save_fact("business", "name", "New Name")

        facts = await memory_store.get_facts_by_category("business")
        assert len(facts) == 1
        assert facts[0]["value"] == "New Name"

    @pytest.mark.asyncio
    async def test_search_facts_empty_query(self, memory_store: MemoryStore):
        """Searching with an empty query returns empty list."""
        results = await memory_store.search_facts("")
        assert results == []

        results = await memory_store.search_facts("   ")
        assert results == []


class TestMemoryStoreSessions:
    """Tests for session management."""

    @pytest.mark.asyncio
    async def test_session_creation(self, memory_store: MemoryStore):
        """get_or_create_session creates a new session if none exists."""
        session = await memory_store.get_or_create_session("test_session")
        assert session["id"] == "test_session"
        assert "created_at" in session

    @pytest.mark.asyncio
    async def test_session_get_existing(self, memory_store: MemoryStore):
        """get_or_create_session returns existing session on second call."""
        session1 = await memory_store.get_or_create_session("test_sess2")
        session2 = await memory_store.get_or_create_session("test_sess2")
        assert session1["id"] == session2["id"]
        assert session1["created_at"] == session2["created_at"]


# ============================================================================
# ShortTermMemory tests
# ============================================================================


class TestShortTermMemory:
    """Tests for the in-memory conversation buffer."""

    def test_short_term_memory_add_and_get(self):
        """Add messages to the buffer and get recent ones."""
        stm = ShortTermMemory(maxlen=50)
        stm.add("s1", "user", "Hello")
        stm.add("s1", "assistant", "Hi there!")

        recent = stm.get_recent("s1", count=10)
        assert len(recent) == 2
        assert isinstance(recent[0], LLMMessage)
        assert recent[0].role == "user"
        assert recent[0].content == "Hello"
        assert recent[1].role == "assistant"

    def test_short_term_memory_overflow(self):
        """Verify maxlen works -- adding more than max drops oldest."""
        stm = ShortTermMemory(maxlen=3)
        for i in range(5):
            stm.add("s1", "user", f"Message {i}")

        recent = stm.get_recent("s1", count=10)
        assert len(recent) == 3
        # Should have the last 3 messages.
        assert recent[0].content == "Message 2"
        assert recent[1].content == "Message 3"
        assert recent[2].content == "Message 4"

    def test_short_term_memory_clear(self):
        """Clear a session buffer."""
        stm = ShortTermMemory(maxlen=50)
        stm.add("s1", "user", "Hello")
        stm.add("s1", "assistant", "Hi")
        stm.clear("s1")

        recent = stm.get_recent("s1", count=10)
        assert len(recent) == 0

    def test_short_term_memory_separate_sessions(self):
        """Different sessions have independent buffers."""
        stm = ShortTermMemory(maxlen=50)
        stm.add("s1", "user", "Hello from s1")
        stm.add("s2", "user", "Hello from s2")

        s1_msgs = stm.get_recent("s1")
        s2_msgs = stm.get_recent("s2")
        assert len(s1_msgs) == 1
        assert len(s2_msgs) == 1
        assert s1_msgs[0].content == "Hello from s1"
        assert s2_msgs[0].content == "Hello from s2"

    def test_short_term_memory_sessions_property(self):
        """sessions property returns list of session IDs."""
        stm = ShortTermMemory()
        stm.add("alpha", "user", "a")
        stm.add("beta", "user", "b")
        assert set(stm.sessions) == {"alpha", "beta"}

    def test_short_term_memory_len(self):
        """__len__ returns total messages across all sessions."""
        stm = ShortTermMemory()
        stm.add("s1", "user", "a")
        stm.add("s1", "user", "b")
        stm.add("s2", "user", "c")
        assert len(stm) == 3


# ============================================================================
# LongTermMemory tests
# ============================================================================


class TestLongTermMemory:
    """Tests for the LongTermMemory facade."""

    @pytest.mark.asyncio
    async def test_long_term_memory_learn(self, long_term_memory: LongTermMemory):
        """Learn a fact and verify it is stored."""
        await long_term_memory.learn(
            key="preferred_meeting_tool",
            value="Google Meet",
            category="general",
        )
        results = await long_term_memory.search("meeting tool")
        assert len(results) >= 1
        found_keys = [r["key"] for r in results]
        assert "preferred_meeting_tool" in found_keys

    @pytest.mark.asyncio
    async def test_long_term_memory_search(self, long_term_memory: LongTermMemory):
        """Learn multiple facts and search for them."""
        await long_term_memory.learn(key="service_1", value="AI Strategy Consulting", category="business")
        await long_term_memory.learn(key="service_2", value="Prompt Engineering", category="business")
        await long_term_memory.learn(key="coffee", value="Espresso", category="preferences")

        results = await long_term_memory.search("strategy consulting")
        assert len(results) >= 1
        found_keys = [r["key"] for r in results]
        assert "service_1" in found_keys

    @pytest.mark.asyncio
    async def test_long_term_memory_business_context(
        self, long_term_memory: LongTermMemory, tmp_path: Path
    ):
        """Load business_context.json and verify facts are stored."""
        # Create a temporary business context file.
        business_data = {
            "company_name": "Prompt Advisers",
            "industry": "AI Consulting",
            "services": ["AI Strategy", "LLM Development"],
        }
        json_file = tmp_path / "business_context.json"
        json_file.write_text(json.dumps(business_data), encoding="utf-8")

        count = await long_term_memory.load_business_context(str(json_file))
        assert count == 3

        # Verify facts are in the business category.
        facts = await long_term_memory.get_business_context()
        assert len(facts) == 3
        keys = {f["key"] for f in facts}
        assert "company_name" in keys
        assert "industry" in keys
        assert "services" in keys

    @pytest.mark.asyncio
    async def test_long_term_memory_business_context_missing_file(
        self, long_term_memory: LongTermMemory
    ):
        """Loading from a non-existent file returns 0."""
        count = await long_term_memory.load_business_context("/nonexistent/path.json")
        assert count == 0

    @pytest.mark.asyncio
    async def test_long_term_memory_get_client_info(
        self, long_term_memory: LongTermMemory
    ):
        """Search for client-specific information."""
        await long_term_memory.learn(
            key="acme_project", value="AI chatbot integration", category="clients"
        )
        await long_term_memory.learn(
            key="beta_project", value="Data pipeline automation", category="clients"
        )

        results = await long_term_memory.get_client_info("acme")
        # Should find at least the acme entry.
        assert len(results) >= 1
        assert any(r["key"] == "acme_project" for r in results)


# ============================================================================
# ContextBuilder tests
# ============================================================================


class TestContextBuilder:
    """Tests for the multi-layer system prompt builder."""

    @pytest.mark.asyncio
    async def test_context_builder(self, context_builder: ContextBuilder):
        """Verify system prompt contains all expected layers."""
        prompt = await context_builder.build(
            session_id="test_sess",
            user_message="Tell me about our services",
        )
        # Layer 1: Base persona.
        assert "PA" in prompt
        assert "personal AI assistant" in prompt

        # Layer 5: Current date/time.
        assert "Current Date & Time" in prompt

    @pytest.mark.asyncio
    async def test_context_builder_with_skill_instructions(
        self, context_builder: ContextBuilder
    ):
        """Verify skill instructions are included when provided."""
        prompt = await context_builder.build(
            session_id="test_sess",
            user_message="Draft an email",
            skill_instructions="Focus on email formatting and professional tone.",
        )
        assert "Active Skill Instructions" in prompt
        assert "email formatting" in prompt

    @pytest.mark.asyncio
    async def test_context_builder_with_business_context(
        self, long_term_memory: LongTermMemory, context_builder: ContextBuilder
    ):
        """When business facts exist, they appear in the prompt."""
        await long_term_memory.learn(
            key="company_name", value="Prompt Advisers", category="business"
        )
        prompt = await context_builder.build(
            session_id="test_sess",
            user_message="Tell me about the company",
        )
        assert "Business Context" in prompt
        assert "Prompt Advisers" in prompt

    @pytest.mark.asyncio
    async def test_context_builder_with_relevant_memories(
        self, long_term_memory: LongTermMemory, context_builder: ContextBuilder
    ):
        """When relevant facts exist, they appear under Relevant Memories."""
        await long_term_memory.learn(
            key="preferred_tool", value="Slack", category="preferences"
        )
        prompt = await context_builder.build(
            session_id="test_sess",
            user_message="What tool do we prefer?",
        )
        # The relevant memories layer should include the fact we added.
        assert "Relevant Memories" in prompt or "Slack" in prompt
