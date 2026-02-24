"""
Anthropic Claude provider implementation.

Translates between the internal :mod:`base` dataclasses and the Anthropic
Python SDK's wire format, supporting both synchronous ``complete()`` and
streaming ``stream()`` calls with native tool use.
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import AsyncIterator, Optional

import anthropic

from .base import (
    LLMMessage,
    LLMProvider,
    LLMResponse,
    StreamChunk,
    ToolCall,
    ToolDefinition,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-sonnet-4-20250514"
MAX_TOKENS = 4096


class ClaudeProvider(LLMProvider):
    """LLM provider backed by the Anthropic Messages API."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        max_tokens: int = MAX_TOKENS,
    ) -> None:
        self._client = anthropic.AsyncAnthropic(api_key=api_key)
        self._model = model
        self._max_tokens = max_tokens

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _convert_tools(tools: list[ToolDefinition]) -> list[dict]:
        """Convert internal ToolDefinitions to the Anthropic tools format."""
        converted: list[dict] = []
        for tool in tools:
            converted.append(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                }
            )
        return converted

    @staticmethod
    def _convert_messages(messages: list[LLMMessage]) -> list[dict]:
        """
        Convert internal LLMMessages to Anthropic API message dicts.

        Handles three cases:
        1. Plain text messages (user / assistant).
        2. Assistant messages that contain tool_calls -> content blocks with
           type ``tool_use``.
        3. Tool-result messages -> role ``user`` with ``tool_result`` content
           blocks (Anthropic models expect tool results as user messages).
        """
        converted: list[dict] = []

        for msg in messages:
            # --- tool results come back as a user message -----------------
            if msg.tool_results:
                result_blocks: list[dict] = []
                for tr in msg.tool_results:
                    block: dict = {
                        "type": "tool_result",
                        "tool_use_id": tr.tool_call_id,
                        "content": tr.content,
                    }
                    if tr.is_error:
                        block["is_error"] = True
                    result_blocks.append(block)
                converted.append({"role": "user", "content": result_blocks})
                continue

            # --- assistant message with tool calls ------------------------
            if msg.role == "assistant" and msg.tool_calls:
                content_blocks: list[dict] = []
                # Include any text the assistant produced before the calls.
                if msg.content:
                    content_blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    content_blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                converted.append({"role": "assistant", "content": content_blocks})
                continue

            # --- plain text message ---------------------------------------
            converted.append({"role": msg.role, "content": msg.content})

        return converted

    @staticmethod
    def _parse_response(raw: anthropic.types.Message) -> LLMResponse:
        """Parse an Anthropic Message into an LLMResponse."""
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for block in raw.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.id,
                        name=block.name,
                        arguments=block.input if isinstance(block.input, dict) else {},
                    )
                )

        usage_dict: Optional[dict] = None
        if raw.usage:
            usage_dict = {
                "input_tokens": raw.usage.input_tokens,
                "output_tokens": raw.usage.output_tokens,
            }

        return LLMResponse(
            content="\n".join(text_parts),
            tool_calls=tool_calls if tool_calls else None,
            stop_reason=raw.stop_reason or "end_turn",
            usage=usage_dict,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolDefinition]] = None,
        system: Optional[str] = None,
        temperature: float = 0.7,
    ) -> LLMResponse:
        kwargs: dict = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "messages": self._convert_messages(messages),
            "temperature": temperature,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = self._convert_tools(tools)

        logger.debug("Claude complete() with %d messages, %d tools",
                      len(messages), len(tools) if tools else 0)

        raw = await self._client.messages.create(**kwargs)
        return self._parse_response(raw)

    async def stream(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolDefinition]] = None,
        system: Optional[str] = None,
        temperature: float = 0.7,
    ) -> AsyncIterator[StreamChunk]:
        kwargs: dict = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "messages": self._convert_messages(messages),
            "temperature": temperature,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = self._convert_tools(tools)

        logger.debug("Claude stream() with %d messages, %d tools",
                      len(messages), len(tools) if tools else 0)

        # Accumulate tool-use blocks across the stream so we can yield them
        # on the final chunk.
        pending_tool_calls: list[ToolCall] = []
        current_tool_id: Optional[str] = None
        current_tool_name: Optional[str] = None
        current_tool_json: str = ""

        async with self._client.messages.stream(**kwargs) as stream:
            async for event in stream:
                # -- content_block_start: may begin a tool_use block -------
                if event.type == "content_block_start":
                    block = event.content_block
                    if hasattr(block, "type") and block.type == "tool_use":
                        current_tool_id = block.id
                        current_tool_name = block.name
                        current_tool_json = ""
                    continue

                # -- content_block_delta: text or tool-input JSON ----------
                if event.type == "content_block_delta":
                    delta = event.delta
                    if hasattr(delta, "type"):
                        if delta.type == "text_delta":
                            yield StreamChunk(content=delta.text, is_final=False)
                        elif delta.type == "input_json_delta":
                            current_tool_json += delta.partial_json
                    continue

                # -- content_block_stop: finalise a tool_use block ---------
                if event.type == "content_block_stop":
                    if current_tool_id is not None:
                        try:
                            arguments = json.loads(current_tool_json) if current_tool_json else {}
                        except json.JSONDecodeError:
                            arguments = {}
                        pending_tool_calls.append(
                            ToolCall(
                                id=current_tool_id,
                                name=current_tool_name or "unknown",
                                arguments=arguments,
                            )
                        )
                        current_tool_id = None
                        current_tool_name = None
                        current_tool_json = ""
                    continue

                # -- message_stop: final event -----------------------------
                if event.type == "message_stop":
                    yield StreamChunk(
                        content="",
                        is_final=True,
                        tool_calls=pending_tool_calls if pending_tool_calls else None,
                    )
                    return

        # Safety net: if the loop ends without message_stop, still emit final.
        yield StreamChunk(
            content="",
            is_final=True,
            tool_calls=pending_tool_calls if pending_tool_calls else None,
        )

    async def health_check(self) -> bool:
        """Verify API connectivity with a minimal one-token request."""
        try:
            resp = await self._client.messages.create(
                model=self._model,
                max_tokens=1,
                messages=[{"role": "user", "content": "hi"}],
            )
            return resp is not None
        except Exception:
            logger.warning("Claude health check failed", exc_info=True)
            return False

    @property
    def name(self) -> str:
        return "claude"

    @property
    def supports_tools(self) -> bool:
        return True
