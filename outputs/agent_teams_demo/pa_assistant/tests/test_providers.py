"""
Tests for the LLM provider layer.

Covers the data structures (LLMMessage, ToolCall, ToolDefinition, LLMResponse),
the Claude and Ollama provider initialisation, Ollama tool injection, and the
provider factory function.
"""

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.providers.base import (
    LLMMessage,
    LLMProvider,
    LLMResponse,
    StreamChunk,
    ToolCall,
    ToolDefinition,
    ToolResult,
)
from src.providers.ollama_provider import OllamaProvider
from src.config import Settings


# ============================================================================
# Data structure tests
# ============================================================================


class TestLLMMessage:
    """Tests for LLMMessage dataclass."""

    def test_llm_message_creation(self):
        """Create an LLMMessage and verify all fields."""
        msg = LLMMessage(role="user", content="Hello, world!")
        assert msg.role == "user"
        assert msg.content == "Hello, world!"
        assert msg.tool_calls is None
        assert msg.tool_results is None

    def test_llm_message_with_tool_calls(self):
        """Create an LLMMessage with tool_calls attached."""
        tc = ToolCall(id="tc_1", name="read_file", arguments={"path": "foo.py"})
        msg = LLMMessage(role="assistant", content="", tool_calls=[tc])
        assert len(msg.tool_calls) == 1
        assert msg.tool_calls[0].name == "read_file"

    def test_llm_message_with_tool_results(self):
        """Create an LLMMessage with tool_results attached."""
        tr = ToolResult(tool_call_id="tc_1", content="file contents here")
        msg = LLMMessage(role="tool", content="", tool_results=[tr])
        assert len(msg.tool_results) == 1
        assert msg.tool_results[0].content == "file contents here"


class TestToolCall:
    """Tests for ToolCall dataclass."""

    def test_tool_call_creation(self):
        """Create a ToolCall and verify fields."""
        tc = ToolCall(id="tc_abc123", name="search_files", arguments={"pattern": "*.py"})
        assert tc.id == "tc_abc123"
        assert tc.name == "search_files"
        assert tc.arguments == {"pattern": "*.py"}

    def test_tool_call_empty_arguments(self):
        """ToolCall with empty arguments dict."""
        tc = ToolCall(id="tc_1", name="get_page_content", arguments={})
        assert tc.arguments == {}


class TestToolDefinition:
    """Tests for ToolDefinition dataclass."""

    def test_tool_definition_creation(self):
        """Create a ToolDefinition and verify fields."""
        td = ToolDefinition(
            name="read_file",
            description="Read the contents of a file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path."},
                },
                "required": ["path"],
            },
        )
        assert td.name == "read_file"
        assert td.description == "Read the contents of a file."
        assert "properties" in td.parameters
        assert "path" in td.parameters["properties"]


class TestLLMResponse:
    """Tests for LLMResponse dataclass."""

    def test_llm_response_creation(self):
        """Create an LLMResponse and verify fields."""
        resp = LLMResponse(
            content="Here is the answer.",
            tool_calls=None,
            stop_reason="end_turn",
            usage={"input_tokens": 50, "output_tokens": 100},
        )
        assert resp.content == "Here is the answer."
        assert resp.tool_calls is None
        assert resp.stop_reason == "end_turn"
        assert resp.usage["input_tokens"] == 50

    def test_llm_response_defaults(self):
        """Verify LLMResponse defaults."""
        resp = LLMResponse(content="text")
        assert resp.stop_reason == "end_turn"
        assert resp.usage is None
        assert resp.tool_calls is None

    def test_llm_response_with_tool_calls(self):
        """LLMResponse that includes tool calls."""
        tc = ToolCall(id="tc_1", name="navigate", arguments={"url": "https://example.com"})
        resp = LLMResponse(content="", tool_calls=[tc], stop_reason="tool_use")
        assert resp.stop_reason == "tool_use"
        assert len(resp.tool_calls) == 1


# ============================================================================
# Claude provider tests
# ============================================================================


class TestClaudeProvider:
    """Tests for ClaudeProvider initialisation with mocked anthropic SDK."""

    def test_claude_provider_init(self):
        """Verify ClaudeProvider initialises with an API key (mock anthropic)."""
        # Mock the entire anthropic package in sys.modules so the import succeeds.
        mock_anthropic_module = MagicMock()
        mock_anthropic_module.AsyncAnthropic = MagicMock()
        mock_anthropic_module.types = MagicMock()

        with patch.dict(sys.modules, {"anthropic": mock_anthropic_module, "anthropic.types": mock_anthropic_module.types}):
            # Force re-import by removing any cached module.
            sys.modules.pop("src.providers.claude_provider", None)
            from src.providers.claude_provider import ClaudeProvider

            provider = ClaudeProvider(api_key="sk-test-key-12345")
            assert provider.name == "claude"
            assert provider.supports_tools is True
            mock_anthropic_module.AsyncAnthropic.assert_called_once_with(api_key="sk-test-key-12345")


# ============================================================================
# Ollama provider tests
# ============================================================================


class TestOllamaProvider:
    """Tests for OllamaProvider."""

    def test_ollama_provider_init(self):
        """Verify OllamaProvider initialises with base URL and model."""
        provider = OllamaProvider(
            base_url="http://localhost:11434",
            model="llama3.2",
        )
        assert provider.name == "ollama"
        assert provider.supports_tools is False
        assert provider._base_url == "http://localhost:11434"
        assert provider._model == "llama3.2"

    def test_ollama_provider_strips_trailing_slash(self):
        """Verify trailing slash is stripped from base URL."""
        provider = OllamaProvider(base_url="http://localhost:11434/")
        assert provider._base_url == "http://localhost:11434"

    def test_ollama_tool_injection(self):
        """Verify OllamaProvider injects tool descriptions into system prompt."""
        provider = OllamaProvider()
        tools = [
            ToolDefinition(
                name="read_file",
                description="Read a file from disk.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                    },
                    "required": ["path"],
                },
            ),
        ]
        tool_block = provider._build_tool_system_block(tools)

        # The tool system block should contain the tool name and description.
        assert "read_file" in tool_block
        assert "Read a file from disk." in tool_block
        assert "tool_call" in tool_block
        # It should contain the parameters schema.
        assert '"path"' in tool_block

    def test_ollama_tool_injection_multiple_tools(self):
        """Verify multiple tools are all present in the system block."""
        provider = OllamaProvider()
        tools = [
            ToolDefinition(name="tool_a", description="First tool.", parameters={}),
            ToolDefinition(name="tool_b", description="Second tool.", parameters={}),
        ]
        tool_block = provider._build_tool_system_block(tools)
        assert "tool_a" in tool_block
        assert "tool_b" in tool_block
        assert "First tool." in tool_block
        assert "Second tool." in tool_block

    def test_ollama_parse_tool_calls_from_text(self):
        """Verify tool call parsing from model output."""
        text = (
            'Some preamble text.\n'
            '```tool_call\n'
            '{"name": "read_file", "arguments": {"path": "foo.py"}}\n'
            '```\n'
        )
        cleaned, tool_calls = OllamaProvider._parse_tool_calls_from_text(text)
        assert len(tool_calls) == 1
        assert tool_calls[0].name == "read_file"
        assert tool_calls[0].arguments == {"path": "foo.py"}
        assert "```tool_call" not in cleaned

    def test_ollama_parse_no_tool_calls(self):
        """Verify parsing returns empty list when no tool calls present."""
        text = "Just a normal response with no tool calls."
        cleaned, tool_calls = OllamaProvider._parse_tool_calls_from_text(text)
        assert len(tool_calls) == 0
        assert cleaned == text

    def test_ollama_build_messages_with_system(self):
        """Verify system prompt is correctly placed in message list."""
        provider = OllamaProvider()
        messages = [LLMMessage(role="user", content="Hello")]
        result = provider._build_ollama_messages(messages, system="Be helpful.", tools=None)
        assert result[0]["role"] == "system"
        assert "Be helpful." in result[0]["content"]
        assert result[1]["role"] == "user"
        assert result[1]["content"] == "Hello"


# ============================================================================
# Provider factory tests
# ============================================================================


def _mock_anthropic_context():
    """Helper: return a context manager that mocks the anthropic package."""
    mock_mod = MagicMock()
    mock_mod.AsyncAnthropic = MagicMock()
    mock_mod.types = MagicMock()
    return patch.dict(
        sys.modules,
        {
            "anthropic": mock_mod,
            "anthropic.types": mock_mod.types,
        },
    ), mock_mod


class TestProviderFactory:
    """Tests for the get_provider factory function."""

    def test_provider_factory_with_api_key(self):
        """Verify get_provider returns Claude when API key is present."""
        ctx, mock_mod = _mock_anthropic_context()
        with ctx:
            # Force re-import of claude_provider so it picks up the mock.
            sys.modules.pop("src.providers.claude_provider", None)
            from src.providers import get_provider

            settings = Settings(
                ANTHROPIC_API_KEY="sk-test-key",
                DEFAULT_PROVIDER="claude",
            )
            provider = get_provider(settings)
            assert provider.name == "claude"

    def test_provider_factory_without_api_key(self):
        """Verify get_provider returns Ollama when no API key."""
        from src.providers import get_provider

        settings = Settings(
            ANTHROPIC_API_KEY=None,
            DEFAULT_PROVIDER="ollama",
        )
        provider = get_provider(settings)
        assert provider.name == "ollama"

    def test_provider_factory_auto_detect_ollama(self):
        """Verify auto-detection falls back to Ollama without API key."""
        from src.providers import get_provider

        settings = Settings(
            ANTHROPIC_API_KEY=None,
            DEFAULT_PROVIDER="auto",
        )
        provider = get_provider(settings)
        assert provider.name == "ollama"

    def test_provider_factory_auto_detect_claude(self):
        """Verify auto-detection selects Claude when API key is set."""
        ctx, mock_mod = _mock_anthropic_context()
        with ctx:
            sys.modules.pop("src.providers.claude_provider", None)
            from src.providers import get_provider

            settings = Settings(
                ANTHROPIC_API_KEY="sk-test-key",
                DEFAULT_PROVIDER="auto",
            )
            provider = get_provider(settings)
            assert provider.name == "claude"

    def test_provider_factory_claude_no_key_fallback(self):
        """If DEFAULT_PROVIDER is claude but no key, fall back to ollama."""
        from src.providers import get_provider

        settings = Settings(
            ANTHROPIC_API_KEY=None,
            DEFAULT_PROVIDER="claude",
        )
        provider = get_provider(settings)
        assert provider.name == "ollama"
