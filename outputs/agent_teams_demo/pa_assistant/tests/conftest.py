"""
Shared pytest fixtures for the PA Assistant test suite.

Provides mock LLM providers, in-memory SQLite stores, memory subsystems,
approval gates, and skill registries for isolated, fast unit tests.
"""

import sys
import os
from pathlib import Path
from typing import AsyncIterator, Optional

import pytest
import pytest_asyncio

# ---------------------------------------------------------------------------
# Ensure the src/ package is importable regardless of working directory.
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = str(_PROJECT_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Imports from the project
# ---------------------------------------------------------------------------

from src.config import Settings
from src.providers.base import (
    LLMMessage,
    LLMProvider,
    LLMResponse,
    StreamChunk,
    ToolCall,
    ToolDefinition,
)
from src.memory.store import MemoryStore
from src.memory.short_term import ShortTermMemory
from src.memory.long_term import LongTermMemory
from src.memory.context import ContextBuilder
from src.gateway.approval import ApprovalGate
from src.skills.registry import SkillRegistry


# ---------------------------------------------------------------------------
# Mock LLM Provider
# ---------------------------------------------------------------------------

class MockLLMProvider(LLMProvider):
    """
    A mock LLM provider that returns canned responses and tracks all calls.

    Attributes
    ----------
    calls : list[dict]
        A log of every ``complete()`` and ``stream()`` invocation with the
        arguments that were passed.
    canned_response : str
        The text content returned by ``complete()``.
    canned_tool_calls : list[ToolCall] | None
        Optional tool calls to include in the response.
    """

    def __init__(
        self,
        canned_response: str = "Mock response from LLM.",
        canned_tool_calls: Optional[list[ToolCall]] = None,
    ) -> None:
        self.canned_response = canned_response
        self.canned_tool_calls = canned_tool_calls
        self.calls: list[dict] = []

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolDefinition]] = None,
        system: Optional[str] = None,
        temperature: float = 0.7,
    ) -> LLMResponse:
        self.calls.append(
            {
                "method": "complete",
                "messages": messages,
                "tools": tools,
                "system": system,
                "temperature": temperature,
            }
        )
        stop_reason = "tool_use" if self.canned_tool_calls else "end_turn"
        return LLMResponse(
            content=self.canned_response,
            tool_calls=self.canned_tool_calls,
            stop_reason=stop_reason,
            usage={"input_tokens": 10, "output_tokens": 20},
        )

    async def stream(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolDefinition]] = None,
        system: Optional[str] = None,
        temperature: float = 0.7,
    ) -> AsyncIterator[StreamChunk]:
        self.calls.append(
            {
                "method": "stream",
                "messages": messages,
                "tools": tools,
                "system": system,
                "temperature": temperature,
            }
        )
        # Yield the canned response as a single chunk then a final chunk.
        yield StreamChunk(content=self.canned_response, is_final=False)
        yield StreamChunk(
            content="",
            is_final=True,
            tool_calls=self.canned_tool_calls,
        )

    async def health_check(self) -> bool:
        self.calls.append({"method": "health_check"})
        return True

    @property
    def name(self) -> str:
        return "mock"

    @property
    def supports_tools(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_settings() -> Settings:
    """Settings with test defaults -- in-memory SQLite, no external services."""
    return Settings(
        ANTHROPIC_API_KEY=None,
        OLLAMA_BASE_URL="http://localhost:11434",
        OLLAMA_MODEL="llama3.2",
        DEFAULT_PROVIDER="ollama",
        SQLITE_PATH=":memory:",
        DATA_DIR="data/",
        WHATSAPP_ENABLED=False,
        TELEGRAM_ENABLED=False,
        TELEGRAM_BOT_TOKEN=None,
        TELEGRAM_ALLOWED_USERS=[],
        LOG_LEVEL="DEBUG",
        MAX_AGENT_STEPS=5,
        APPROVAL_TIMEOUT=10,
        BROWSER_HEADLESS=True,
    )


@pytest.fixture
def mock_provider() -> MockLLMProvider:
    """A MockLLMProvider that returns canned text and tracks calls."""
    return MockLLMProvider()


@pytest_asyncio.fixture
async def memory_store() -> AsyncIterator[MemoryStore]:
    """An initialised MemoryStore backed by in-memory SQLite."""
    store = MemoryStore(db_path=":memory:")
    await store.init_db()
    yield store
    await store.close()


@pytest.fixture
def short_term_memory() -> ShortTermMemory:
    """A ShortTermMemory instance with default settings."""
    return ShortTermMemory(maxlen=50)


@pytest_asyncio.fixture
async def long_term_memory(memory_store: MemoryStore) -> LongTermMemory:
    """A LongTermMemory wrapping the in-memory MemoryStore fixture."""
    return LongTermMemory(store=memory_store)


@pytest_asyncio.fixture
async def context_builder(long_term_memory: LongTermMemory) -> ContextBuilder:
    """A ContextBuilder wired to the long-term memory fixture."""
    return ContextBuilder(long_term_memory=long_term_memory)


@pytest.fixture
def approval_gate() -> ApprovalGate:
    """An ApprovalGate that auto-approves everything for testing.

    We register a callback for the 'cli' channel that always returns True,
    so WRITE and other non-READ actions are also approved.
    """
    gate = ApprovalGate(timeout=5)

    async def _always_approve(description: str, details: dict) -> bool:
        return True

    gate.register_channel("cli", _always_approve)
    gate.register_channel("test", _always_approve)
    return gate


@pytest.fixture
def skill_registry() -> SkillRegistry:
    """A fresh SkillRegistry instance (skills are NOT auto-discovered)."""
    return SkillRegistry()
