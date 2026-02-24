"""
Tests for the agent subsystem.

Covers BaseAgent execution loop (simple responses, tool calls, max_steps),
CodingAgent and BrowserAgent tool definitions and execution, SwarmCoordinator
delegation, ApprovalGate policies, and SocialMediaAgent platform coverage.
"""

import sys
from pathlib import Path
from typing import AsyncIterator, Optional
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
from src.agents.base import BaseAgent
from src.agents.coding import CodingAgent
from src.agents.browser import BrowserAgent
from src.agents.social_media import SocialMediaAgent
from src.agents.swarm import SwarmCoordinator
from src.gateway.approval import ActionType, ApprovalGate

from tests.conftest import MockLLMProvider


# ============================================================================
# Concrete test agent (minimal subclass of BaseAgent for testing)
# ============================================================================


class SimpleTestAgent(BaseAgent):
    """Minimal concrete agent for testing the BaseAgent run loop."""

    @property
    def name(self) -> str:
        return "test_agent"

    def get_system_prompt(self) -> str:
        return "You are a test agent."

    def get_tools(self) -> list[ToolDefinition]:
        return [
            ToolDefinition(
                name="echo",
                description="Echoes back the input.",
                parameters={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                    },
                    "required": ["text"],
                },
            ),
        ]

    async def _execute_tool(self, tool_call: ToolCall) -> str:
        if tool_call.name == "echo":
            return f"Echo: {tool_call.arguments.get('text', '')}"
        return f"Error: Unknown tool '{tool_call.name}'"


# ============================================================================
# BaseAgent tests
# ============================================================================


class TestBaseAgent:
    """Tests for the BaseAgent tool-calling loop."""

    @pytest.mark.asyncio
    async def test_base_agent_run_simple(self):
        """Agent with no tool calls returns response directly."""
        provider = MockLLMProvider(canned_response="Hello, I'm the assistant!")
        gate = ApprovalGate(timeout=5)
        agent = SimpleTestAgent(provider=provider, approval_gate=gate, max_steps=5)

        result = await agent.run("Say hello")
        assert result == "Hello, I'm the assistant!"
        # Provider should have been called exactly once.
        assert len(provider.calls) == 1
        assert provider.calls[0]["method"] == "complete"

    @pytest.mark.asyncio
    async def test_base_agent_run_with_tools(self):
        """Agent makes a tool call, gets result, returns final response."""
        tc = ToolCall(id="tc_1", name="echo", arguments={"text": "test input"})

        # First call returns a tool call; second call returns final text.
        call_count = 0
        original_complete = MockLLMProvider.complete

        provider = MockLLMProvider()

        async def _dynamic_complete(self_inner, messages, tools=None, system=None, temperature=0.7):
            nonlocal call_count
            call_count += 1
            provider.calls.append({
                "method": "complete",
                "messages": messages,
                "call_number": call_count,
            })
            if call_count == 1:
                return LLMResponse(
                    content="Let me echo that.",
                    tool_calls=[tc],
                    stop_reason="tool_use",
                )
            else:
                return LLMResponse(
                    content="The echo result was: Echo: test input",
                    tool_calls=None,
                    stop_reason="end_turn",
                )

        provider.complete = lambda *args, **kwargs: _dynamic_complete(provider, *args, **kwargs)

        gate = ApprovalGate(timeout=5)
        agent = SimpleTestAgent(provider=provider, approval_gate=gate, max_steps=5)

        result = await agent.run("Echo something for me")
        assert "Echo: test input" in result
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_base_agent_max_steps(self):
        """Verify agent stops after max_steps."""
        tc = ToolCall(id="tc_loop", name="echo", arguments={"text": "loop"})

        # Provider always returns a tool call, forcing the loop.
        provider = MockLLMProvider(
            canned_response="Still working...",
            canned_tool_calls=[tc],
        )

        gate = ApprovalGate(timeout=5)
        agent = SimpleTestAgent(provider=provider, approval_gate=gate, max_steps=3)

        result = await agent.run("Keep looping")
        # Should have called complete exactly max_steps times.
        assert len(provider.calls) == 3
        # The result should be whatever the last content was.
        assert result == "Still working..."

    @pytest.mark.asyncio
    async def test_base_agent_on_step_callback(self):
        """Verify the on_step callback is called at each step."""
        provider = MockLLMProvider(canned_response="Done!")
        gate = ApprovalGate(timeout=5)
        agent = SimpleTestAgent(provider=provider, approval_gate=gate, max_steps=5)

        steps_received = []

        async def on_step(agent_name, step_number, details):
            steps_received.append((agent_name, step_number, details))

        await agent.run("Test callback", on_step=on_step)
        assert len(steps_received) == 1
        assert steps_received[0][0] == "test_agent"
        assert steps_received[0][1] == 1


# ============================================================================
# CodingAgent tests
# ============================================================================


class TestCodingAgent:
    """Tests for the CodingAgent."""

    def test_coding_agent_tools(self):
        """Verify CodingAgent provides the correct tool definitions."""
        provider = MockLLMProvider()
        agent = CodingAgent(provider=provider)

        tools = agent.get_tools()
        tool_names = {t.name for t in tools}

        # Should include file system tools, shell, and the code search wrapper.
        assert "read_file" in tool_names
        assert "write_file" in tool_names
        assert "list_directory" in tool_names
        assert "search_files" in tool_names
        assert "execute_shell" in tool_names
        assert "search_code" in tool_names

    def test_coding_agent_name(self):
        """Verify agent name."""
        provider = MockLLMProvider()
        agent = CodingAgent(provider=provider)
        assert agent.name == "coding"

    def test_coding_agent_system_prompt(self):
        """Verify system prompt mentions coding tasks."""
        provider = MockLLMProvider()
        agent = CodingAgent(provider=provider)
        prompt = agent.get_system_prompt()
        assert "software engineer" in prompt.lower() or "coding" in prompt.lower()

    @pytest.mark.asyncio
    async def test_coding_agent_read_file(self, tmp_path: Path):
        """Execute read_file tool through the CodingAgent."""
        # Create a temporary file to read.
        test_file = tmp_path / "test.txt"
        test_file.write_text("Hello from test file!", encoding="utf-8")

        provider = MockLLMProvider()
        gate = ApprovalGate(timeout=5)

        # Register an auto-approve callback for the cli channel.
        async def _always_approve(desc, details):
            return True

        gate.register_channel("cli", _always_approve)

        agent = CodingAgent(provider=provider, approval_gate=gate)

        tc = ToolCall(
            id="tc_read",
            name="read_file",
            arguments={"path": str(test_file)},
        )
        result = await agent._execute_tool(tc)
        assert "Hello from test file!" in result


# ============================================================================
# BrowserAgent tests
# ============================================================================


class TestBrowserAgent:
    """Tests for the BrowserAgent."""

    def test_browser_agent_tools(self):
        """Verify BrowserAgent provides correct tool definitions."""
        provider = MockLLMProvider()
        agent = BrowserAgent(provider=provider)

        tools = agent.get_tools()
        tool_names = {t.name for t in tools}

        assert "navigate" in tool_names
        assert "get_page_content" in tool_names
        assert "click" in tool_names
        assert "fill" in tool_names
        assert "screenshot" in tool_names
        assert "get_links" in tool_names
        assert "search_web" in tool_names

    def test_browser_agent_name(self):
        """Verify agent name."""
        provider = MockLLMProvider()
        agent = BrowserAgent(provider=provider)
        assert agent.name == "browser"

    def test_browser_agent_system_prompt(self):
        """Verify system prompt mentions web browsing."""
        provider = MockLLMProvider()
        agent = BrowserAgent(provider=provider)
        prompt = agent.get_system_prompt()
        assert "web" in prompt.lower() or "browse" in prompt.lower()

    def test_browser_agent_tool_count(self):
        """Verify correct number of tools."""
        provider = MockLLMProvider()
        agent = BrowserAgent(provider=provider)
        tools = agent.get_tools()
        assert len(tools) == 7


# ============================================================================
# SwarmCoordinator tests
# ============================================================================


class TestSwarmCoordinator:
    """Tests for the SwarmCoordinator."""

    @pytest.mark.asyncio
    async def test_swarm_coordinator_delegation(self):
        """Test delegate_to_agent executes the sub-agent and returns result."""
        # Create a mock sub-agent.
        sub_provider = MockLLMProvider(canned_response="Sub-agent result here.")
        sub_gate = ApprovalGate(timeout=5)
        sub_agent = SimpleTestAgent(
            provider=sub_provider, approval_gate=sub_gate, max_steps=5
        )

        # Create the coordinator.
        coord_provider = MockLLMProvider()
        coordinator = SwarmCoordinator(
            provider=coord_provider,
            agents={"test_agent": sub_agent},
        )

        # Directly test the _delegate_to_agent method.
        result = await coordinator._delegate_to_agent("test_agent", "Do something")
        assert "completed" in result.lower() or "Sub-agent result" in result

    @pytest.mark.asyncio
    async def test_swarm_coordinator_delegation_unknown_agent(self):
        """Delegating to an unknown agent returns an error."""
        provider = MockLLMProvider()
        coordinator = SwarmCoordinator(provider=provider, agents={})

        result = await coordinator._delegate_to_agent("nonexistent", "Do something")
        assert "error" in result.lower() or "not registered" in result.lower()

    def test_swarm_coordinator_register_agent(self):
        """Verify agent registration."""
        provider = MockLLMProvider()
        coordinator = SwarmCoordinator(provider=provider)
        sub_agent = SimpleTestAgent(provider=provider)

        coordinator.register_agent(sub_agent)
        assert "test_agent" in coordinator.available_agents

    def test_swarm_coordinator_unregister_agent(self):
        """Verify agent unregistration."""
        provider = MockLLMProvider()
        sub_agent = SimpleTestAgent(provider=provider)
        coordinator = SwarmCoordinator(
            provider=provider, agents={"test_agent": sub_agent}
        )
        assert "test_agent" in coordinator.available_agents

        coordinator.unregister_agent("test_agent")
        assert "test_agent" not in coordinator.available_agents

    def test_swarm_coordinator_name(self):
        """Verify coordinator name."""
        provider = MockLLMProvider()
        coordinator = SwarmCoordinator(provider=provider)
        assert coordinator.name == "swarm"

    def test_swarm_coordinator_tools(self):
        """Verify coordinator exposes the expected tools."""
        provider = MockLLMProvider()
        coordinator = SwarmCoordinator(provider=provider)
        tools = coordinator.get_tools()
        tool_names = {t.name for t in tools}
        assert "delegate_to_agent" in tool_names
        assert "check_agent_status" in tool_names
        assert "synthesize_results" in tool_names
        assert "list_agents" in tool_names

    def test_swarm_list_agents_empty(self):
        """Listing agents when none are registered."""
        provider = MockLLMProvider()
        coordinator = SwarmCoordinator(provider=provider, agents={})
        result = coordinator._list_agents()
        assert "no agents" in result.lower()


# ============================================================================
# ApprovalGate tests
# ============================================================================


class TestApprovalGate:
    """Tests for the ApprovalGate approval policies."""

    @pytest.mark.asyncio
    async def test_approval_gate_auto_approve_read(self):
        """Verify READ actions are auto-approved."""
        gate = ApprovalGate(timeout=5)

        result = await gate.request_approval(
            action_type=ActionType.READ,
            description="Read a file",
            details={"path": "/tmp/test.txt"},
        )
        assert result is True

    @pytest.mark.asyncio
    async def test_approval_gate_requires_approval_write(self):
        """Verify WRITE actions need approval (times out without callback)."""
        gate = ApprovalGate(timeout=1)  # Very short timeout.

        # No channel callback registered, so it should fall through to the
        # event-based wait, which will time out.
        result = await gate.request_approval(
            action_type=ActionType.WRITE,
            description="Write a file",
            details={"path": "/tmp/test.txt"},
            channel_id="cli",
        )
        # Without a callback, it waits on the event which times out -> False.
        assert result is False

    @pytest.mark.asyncio
    async def test_approval_gate_with_callback_approve(self):
        """Verify approval callback returning True results in approval."""
        gate = ApprovalGate(timeout=5)

        async def _approve(desc, details):
            return True

        gate.register_channel("test_channel", _approve)

        result = await gate.request_approval(
            action_type=ActionType.FILE_WRITE,
            description="Write file.py",
            details={},
            channel_id="test_channel",
        )
        assert result is True

    @pytest.mark.asyncio
    async def test_approval_gate_with_callback_deny(self):
        """Verify approval callback returning False results in denial."""
        gate = ApprovalGate(timeout=5)

        async def _deny(desc, details):
            return False

        gate.register_channel("test_channel", _deny)

        result = await gate.request_approval(
            action_type=ActionType.SHELL_COMMAND,
            description="rm -rf /",
            details={},
            channel_id="test_channel",
        )
        assert result is False

    @pytest.mark.asyncio
    async def test_approval_gate_programmatic_approve(self):
        """Verify approve() method resolves a pending request."""
        import asyncio

        gate = ApprovalGate(timeout=5)

        async def _request_and_wait():
            return await gate.request_approval(
                action_type=ActionType.SEND_MESSAGE,
                description="Send message",
                details={},
                channel_id="unknown_channel",
            )

        # Start the request in a task.
        task = asyncio.create_task(_request_and_wait())

        # Give it a moment to register the pending request.
        await asyncio.sleep(0.1)

        # Find the pending request and approve it.
        pending = gate.pending_requests
        assert len(pending) == 1
        request_id = list(pending.keys())[0]
        gate.approve(request_id)

        result = await task
        assert result is True

    @pytest.mark.asyncio
    async def test_approval_gate_auto_approve_categories(self):
        """READ actions should always auto-approve."""
        gate = ApprovalGate(timeout=1)

        # Test with ActionType.READ.
        result = await gate.request_approval(
            action_type=ActionType.READ,
            description="Read operation",
        )
        assert result is True


# ============================================================================
# SocialMediaAgent tests
# ============================================================================


class TestSocialMediaAgent:
    """Tests for the SocialMediaAgent."""

    def test_social_media_agent_platforms(self):
        """Verify all 4 platforms are covered in tool definitions."""
        provider = MockLLMProvider()
        agent = SocialMediaAgent(provider=provider)

        tools = agent.get_tools()
        tool_names = {t.name for t in tools}

        # The agent should have read_feed, draft_post, publish_post, get_analytics.
        assert "read_feed" in tool_names
        assert "draft_post" in tool_names
        assert "publish_post" in tool_names
        assert "get_analytics" in tool_names

        # Check that platform enum includes all 4 platforms.
        for tool in tools:
            if tool.name == "draft_post":
                platform_enum = tool.parameters["properties"]["platform"]["enum"]
                platform_set = set(platform_enum)
                assert "twitter" in platform_set
                assert "linkedin" in platform_set
                assert "instagram" in platform_set
                assert "facebook" in platform_set

    def test_social_media_agent_name(self):
        """Verify agent name."""
        provider = MockLLMProvider()
        agent = SocialMediaAgent(provider=provider)
        assert agent.name == "social_media"

    def test_social_media_agent_draft_post(self):
        """Verify _draft_post formats content correctly."""
        provider = MockLLMProvider()
        agent = SocialMediaAgent(provider=provider)

        result = agent._draft_post(
            platform="twitter",
            content="AI is the future!",
            hashtags=["AI", "LLM"],
        )
        assert "AI is the future!" in result
        assert "#AI" in result
        assert "#LLM" in result
        assert "twitter" in result.lower()

    def test_social_media_agent_draft_post_over_limit(self):
        """Verify warning when content exceeds platform char limit."""
        provider = MockLLMProvider()
        agent = SocialMediaAgent(provider=provider)

        long_content = "A" * 300  # Exceeds Twitter's 280 limit.
        result = agent._draft_post(
            platform="twitter",
            content=long_content,
            hashtags=[],
        )
        assert "WARNING" in result
        assert "exceeds" in result.lower()

    def test_social_media_agent_system_prompt(self):
        """Verify system prompt mentions social media management."""
        provider = MockLLMProvider()
        agent = SocialMediaAgent(provider=provider)
        prompt = agent.get_system_prompt()
        assert "social media" in prompt.lower()
        assert "Twitter" in prompt or "twitter" in prompt.lower()
