"""
Abstract base classes and data structures for LLM providers.

Every concrete provider (Claude, Ollama, etc.) must implement the
:class:`LLMProvider` interface defined here.  The dataclasses in this module
form the canonical internal representation of messages, tool calls, and
responses -- providers are responsible for converting to/from their own
wire formats.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import AsyncIterator, Optional


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ToolCall:
    """A request from the model to invoke a tool."""

    id: str
    name: str
    arguments: dict


@dataclass
class ToolResult:
    """The result of a tool invocation, sent back to the model."""

    tool_call_id: str
    content: str
    is_error: bool = False


@dataclass
class LLMMessage:
    """
    A single message in a conversation.

    *role* is one of ``"system"``, ``"user"``, ``"assistant"``, or ``"tool"``.
    For assistant messages that include tool invocations, *tool_calls* is set.
    For tool-result messages, *tool_results* is set and *role* is ``"tool"``.
    """

    role: str
    content: str
    tool_calls: Optional[list[ToolCall]] = None
    tool_results: Optional[list[ToolResult]] = None


@dataclass
class ToolDefinition:
    """
    Schema describing a tool the model may call.

    *parameters* should be a JSON-Schema-compatible dict describing the
    function's input parameters.
    """

    name: str
    description: str
    parameters: dict


@dataclass
class LLMResponse:
    """A non-streaming response from the model."""

    content: str
    tool_calls: Optional[list[ToolCall]] = None
    stop_reason: str = "end_turn"
    usage: Optional[dict] = None


@dataclass
class StreamChunk:
    """One piece of a streaming response."""

    content: str = ""
    is_final: bool = False
    tool_calls: Optional[list[ToolCall]] = None


# ---------------------------------------------------------------------------
# Abstract provider
# ---------------------------------------------------------------------------

class LLMProvider(abc.ABC):
    """
    Abstract interface that every LLM backend must implement.

    Concrete subclasses handle authentication, wire-format conversion, and
    transport details for a specific model host (Anthropic API, Ollama, etc.).
    """

    # -- required abstract methods ------------------------------------------

    @abc.abstractmethod
    async def complete(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolDefinition]] = None,
        system: Optional[str] = None,
        temperature: float = 0.7,
    ) -> LLMResponse:
        """
        Send a (possibly multi-turn) conversation and return a single response.

        Parameters
        ----------
        messages:
            The conversation history.
        tools:
            Tool definitions the model may invoke.
        system:
            An optional system prompt prepended to the conversation.
        temperature:
            Sampling temperature.

        Returns
        -------
        LLMResponse
        """
        ...

    @abc.abstractmethod
    async def stream(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolDefinition]] = None,
        system: Optional[str] = None,
        temperature: float = 0.7,
    ) -> AsyncIterator[StreamChunk]:
        """
        Stream a response token-by-token.

        Yields
        ------
        StreamChunk
            Incremental pieces of the response.  The last chunk has
            ``is_final=True``.
        """
        ...
        # Make the method a proper async generator for type-checkers.
        yield StreamChunk()  # pragma: no cover

    @abc.abstractmethod
    async def health_check(self) -> bool:
        """
        Return True if the provider is reachable and operational.

        Implementations should make a lightweight request (e.g. list-models)
        and return False on any exception.
        """
        ...

    # -- required properties ------------------------------------------------

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Human-readable identifier for this provider (e.g. ``"claude"``)."""
        ...

    @property
    @abc.abstractmethod
    def supports_tools(self) -> bool:
        """Whether the provider natively supports tool/function calling."""
        ...

    # -- convenience --------------------------------------------------------

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r} tools={self.supports_tools}>"
