"""
Abstract base class for all PA Assistant agents.

:class:`BaseAgent` defines the tool-calling loop that every concrete agent
inherits.  Subclasses provide their own system prompt, tool set, and tool
execution logic while the base class manages the conversation-with-tools
loop, step callbacks, and interaction with the LLM provider and approval
gate.
"""

from __future__ import annotations

import abc
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine, Optional

from src.gateway.approval import ActionType, ApprovalGate
from src.memory.store import MemoryStore
from src.providers.base import (
    LLMMessage,
    LLMProvider,
    LLMResponse,
    ToolCall,
    ToolDefinition,
    ToolResult,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step tracking
# ---------------------------------------------------------------------------

@dataclass
class StepInfo:
    """Information about a single step in the agent's execution loop."""

    agent_name: str
    step_number: int
    action: str
    details: dict[str, Any] = field(default_factory=dict)


# Type alias for the on_step callback.
OnStepCallback = Callable[[str, int, dict[str, Any]], Coroutine[Any, Any, None] | None]


# ---------------------------------------------------------------------------
# BaseAgent ABC
# ---------------------------------------------------------------------------

class BaseAgent(abc.ABC):
    """
    Abstract base class for all agents.

    The :meth:`run` method implements a general-purpose tool-calling loop:

    1. Build messages with the system prompt.
    2. Call ``provider.complete()`` with the agent's tool definitions.
    3. If the response contains tool calls, request approval (when needed),
       execute each tool, and append the results to the conversation.
    4. Loop until no more tool calls or *max_steps* is reached.
    5. Return the final text content.

    Subclasses must implement:
    - :attr:`name` -- unique identifier for the agent.
    - :meth:`get_tools` -- return the tool definitions the LLM may invoke.
    - :meth:`get_system_prompt` -- return the system prompt for this agent.
    - :meth:`_execute_tool` -- dispatch a :class:`ToolCall` to the right handler.

    Parameters
    ----------
    provider:
        The LLM backend.
    memory:
        Persistent memory store (optional; used for context enrichment).
    approval_gate:
        Human-in-the-loop approval gate.
    max_steps:
        Maximum number of tool-calling iterations before the loop terminates.
    """

    def __init__(
        self,
        provider: LLMProvider,
        memory: Optional[MemoryStore] = None,
        approval_gate: Optional[ApprovalGate] = None,
        max_steps: int = 10,
    ) -> None:
        self.provider = provider
        self.memory = memory
        self.approval_gate = approval_gate or ApprovalGate()
        self.max_steps = max_steps

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Unique identifier for this agent (e.g. ``"coding"``, ``"browser"``)."""
        ...

    @abc.abstractmethod
    def get_tools(self) -> list[ToolDefinition]:
        """Return the list of tool definitions the LLM may call."""
        ...

    @abc.abstractmethod
    def get_system_prompt(self) -> str:
        """Return the system prompt tailored for this agent's role."""
        ...

    @abc.abstractmethod
    async def _execute_tool(self, tool_call: ToolCall) -> str:
        """
        Execute a single tool call and return the result as a string.

        Subclasses route the call to the appropriate handler based on
        ``tool_call.name``.
        """
        ...

    # ------------------------------------------------------------------
    # Approval helpers
    # ------------------------------------------------------------------

    async def _request_approval(
        self,
        action_type: ActionType,
        description: str,
        details: Optional[dict[str, Any]] = None,
        channel_id: str = "cli",
    ) -> bool:
        """
        Convenience wrapper around the approval gate.

        Returns ``True`` if the action is approved.
        """
        return await self.approval_gate.request_approval(
            action_type=action_type,
            description=description,
            details=details or {},
            channel_id=channel_id,
        )

    # ------------------------------------------------------------------
    # Main execution loop
    # ------------------------------------------------------------------

    async def run(
        self,
        message: str,
        session_id: str = "main",
        on_step: Optional[OnStepCallback] = None,
    ) -> str:
        """
        Process a user message through the tool-calling loop.

        Parameters
        ----------
        message:
            The user's message / task description.
        session_id:
            Session identifier for memory and context.
        on_step:
            Optional callback invoked at each iteration with
            ``(agent_name, step_number, details_dict)``.  The callback may
            be a regular function or an async coroutine.

        Returns
        -------
        str
            The agent's final text response.
        """
        system_prompt = self.get_system_prompt()
        tools = self.get_tools()

        messages: list[LLMMessage] = [
            LLMMessage(role="user", content=message),
        ]

        final_text = ""

        for step in range(1, self.max_steps + 1):
            logger.debug(
                "[%s] Step %d/%d -- sending %d message(s) with %d tool(s)",
                self.name,
                step,
                self.max_steps,
                len(messages),
                len(tools),
            )

            # Call the LLM.
            response: LLMResponse = await self.provider.complete(
                messages=messages,
                tools=tools if tools else None,
                system=system_prompt,
            )

            # Fire the step callback.
            step_details: dict[str, Any] = {
                "content_preview": (response.content or "")[:200],
                "tool_calls": (
                    [tc.name for tc in response.tool_calls]
                    if response.tool_calls
                    else []
                ),
                "stop_reason": response.stop_reason,
            }
            await self._fire_step_callback(on_step, step, step_details)

            # If there are no tool calls, we are done.
            if not response.tool_calls:
                final_text = response.content or ""
                logger.info(
                    "[%s] Completed after %d step(s) (no tool calls in response)",
                    self.name,
                    step,
                )
                break

            # Append the assistant message with tool calls.
            messages.append(
                LLMMessage(
                    role="assistant",
                    content=response.content or "",
                    tool_calls=response.tool_calls,
                )
            )

            # Execute each tool call and collect results.
            tool_results: list[ToolResult] = []
            for tc in response.tool_calls:
                logger.debug(
                    "[%s] Executing tool: %s(%s)",
                    self.name,
                    tc.name,
                    json.dumps(tc.arguments, default=str)[:200],
                )
                try:
                    result_text = await self._execute_tool(tc)
                    tool_results.append(
                        ToolResult(tool_call_id=tc.id, content=result_text)
                    )
                except Exception as exc:
                    logger.exception(
                        "[%s] Tool execution error for %s", self.name, tc.name
                    )
                    tool_results.append(
                        ToolResult(
                            tool_call_id=tc.id,
                            content=f"Error: {exc}",
                            is_error=True,
                        )
                    )

            # Append tool results as a tool message.
            messages.append(
                LLMMessage(
                    role="tool",
                    content="",
                    tool_results=tool_results,
                )
            )

            # Capture the latest content in case we hit max_steps.
            if response.content:
                final_text = response.content

        else:
            logger.warning(
                "[%s] Reached max_steps (%d) without completing",
                self.name,
                self.max_steps,
            )

        return final_text

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _fire_step_callback(
        self,
        on_step: Optional[OnStepCallback],
        step_number: int,
        details: dict[str, Any],
    ) -> None:
        """Invoke the on_step callback, handling both sync and async."""
        if on_step is None:
            return

        try:
            result = on_step(self.name, step_number, details)
            # If the callback returned a coroutine, await it.
            if result is not None and hasattr(result, "__await__"):
                await result
        except Exception:
            logger.exception(
                "[%s] Error in on_step callback at step %d",
                self.name,
                step_number,
            )

    def __repr__(self) -> str:
        return (
            f"<{type(self).__name__} name={self.name!r} "
            f"max_steps={self.max_steps}>"
        )
