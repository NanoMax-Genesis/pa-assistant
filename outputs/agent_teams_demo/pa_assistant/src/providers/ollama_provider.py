"""
Ollama provider implementation.

Communicates with a local Ollama instance over its HTTP API.  Because many
Ollama-hosted models lack native tool/function-calling support, this provider
injects tool definitions into the system prompt and parses structured JSON
tool calls from the model's text output.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any, AsyncIterator, Optional

import httpx

from .base import (
    LLMMessage,
    LLMProvider,
    LLMResponse,
    StreamChunk,
    ToolCall,
    ToolDefinition,
)

logger = logging.getLogger(__name__)

# Template injected into the system prompt so the model knows how to call tools.
_TOOL_SYSTEM_TEMPLATE = """
You have access to the following tools. To use a tool, respond with a JSON block
in **exactly** this format (no other text around it):

```tool_call
{{"name": "<tool_name>", "arguments": {{<key>: <value>, ...}}}}
```

Available tools:
{tool_descriptions}

IMPORTANT:
- You may call ONE tool per response.
- If you need to call a tool, output ONLY the ```tool_call``` block.
- If you do NOT need a tool, respond with normal text.
"""

_TOOL_CALL_PATTERN = re.compile(
    r"```tool_call\s*\n?\s*(\{.*?\})\s*\n?\s*```",
    re.DOTALL,
)


class OllamaProvider(LLMProvider):
    """LLM provider backed by a local Ollama instance."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
        timeout: float = 120.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout, connect=10.0),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_tool_system_block(tools: list[ToolDefinition]) -> str:
        """Render tool definitions into a system-prompt fragment."""
        descriptions: list[str] = []
        for tool in tools:
            params_json = json.dumps(tool.parameters, indent=2)
            descriptions.append(
                f"### {tool.name}\n{tool.description}\nParameters (JSON Schema):\n{params_json}"
            )
        return _TOOL_SYSTEM_TEMPLATE.format(tool_descriptions="\n\n".join(descriptions))

    @staticmethod
    def _parse_tool_calls_from_text(text: str) -> tuple[str, list[ToolCall]]:
        """
        Extract tool-call JSON blocks from the model's raw text output.

        Returns
        -------
        tuple[str, list[ToolCall]]
            The cleaned text (with tool blocks removed) and any parsed ToolCalls.
        """
        tool_calls: list[ToolCall] = []
        cleaned = text

        for match in _TOOL_CALL_PATTERN.finditer(text):
            raw_json = match.group(1)
            try:
                data = json.loads(raw_json)
                name = data.get("name", "unknown")
                arguments = data.get("arguments", {})
                if not isinstance(arguments, dict):
                    arguments = {}
                tool_calls.append(
                    ToolCall(
                        id=f"tc_{uuid.uuid4().hex[:12]}",
                        name=name,
                        arguments=arguments,
                    )
                )
            except (json.JSONDecodeError, AttributeError):
                logger.warning("Failed to parse tool call JSON: %s", raw_json)

        if tool_calls:
            cleaned = _TOOL_CALL_PATTERN.sub("", text).strip()

        return cleaned, tool_calls

    def _build_ollama_messages(
        self,
        messages: list[LLMMessage],
        system: Optional[str],
        tools: Optional[list[ToolDefinition]],
    ) -> list[dict[str, str]]:
        """Convert internal messages to the Ollama /api/chat format."""
        ollama_msgs: list[dict[str, str]] = []

        # Build combined system prompt.
        system_parts: list[str] = []
        if system:
            system_parts.append(system)
        if tools:
            system_parts.append(self._build_tool_system_block(tools))
        if system_parts:
            ollama_msgs.append({"role": "system", "content": "\n\n".join(system_parts)})

        for msg in messages:
            # Tool results -> user message with context.
            if msg.tool_results:
                for tr in msg.tool_results:
                    prefix = "[ERROR] " if tr.is_error else ""
                    ollama_msgs.append(
                        {
                            "role": "user",
                            "content": f"Tool result for call {tr.tool_call_id}:\n{prefix}{tr.content}",
                        }
                    )
                continue

            # Assistant messages with tool calls: reconstruct the tool_call block
            # so the model sees its own prior output.
            if msg.role == "assistant" and msg.tool_calls:
                parts: list[str] = []
                if msg.content:
                    parts.append(msg.content)
                for tc in msg.tool_calls:
                    block = json.dumps({"name": tc.name, "arguments": tc.arguments})
                    parts.append(f"```tool_call\n{block}\n```")
                ollama_msgs.append({"role": "assistant", "content": "\n".join(parts)})
                continue

            # Skip system messages -- we already merged them above.
            if msg.role == "system":
                continue

            ollama_msgs.append({"role": msg.role, "content": msg.content})

        return ollama_msgs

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
        ollama_msgs = self._build_ollama_messages(messages, system, tools)

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": ollama_msgs,
            "stream": False,
            "options": {
                "temperature": temperature,
            },
        }

        logger.debug("Ollama complete() model=%s messages=%d", self._model, len(ollama_msgs))

        resp = await self._client.post("/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()

        raw_content: str = data.get("message", {}).get("content", "")

        # Attempt to extract tool calls from the text.
        cleaned_content, tool_calls = self._parse_tool_calls_from_text(raw_content)

        # Build usage dict from Ollama's eval metrics if available.
        usage: Optional[dict] = None
        if "prompt_eval_count" in data or "eval_count" in data:
            usage = {
                "input_tokens": data.get("prompt_eval_count", 0),
                "output_tokens": data.get("eval_count", 0),
            }

        stop_reason = "tool_use" if tool_calls else "end_turn"

        return LLMResponse(
            content=cleaned_content,
            tool_calls=tool_calls if tool_calls else None,
            stop_reason=stop_reason,
            usage=usage,
        )

    async def stream(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolDefinition]] = None,
        system: Optional[str] = None,
        temperature: float = 0.7,
    ) -> AsyncIterator[StreamChunk]:
        ollama_msgs = self._build_ollama_messages(messages, system, tools)

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": ollama_msgs,
            "stream": True,
            "options": {
                "temperature": temperature,
            },
        }

        logger.debug("Ollama stream() model=%s messages=%d", self._model, len(ollama_msgs))

        accumulated_text = ""

        async with self._client.stream("POST", "/api/chat", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue

                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                token = data.get("message", {}).get("content", "")
                done = data.get("done", False)

                accumulated_text += token

                if done:
                    # On the final chunk, parse the full accumulated text for
                    # any tool calls.
                    cleaned, tool_calls = self._parse_tool_calls_from_text(accumulated_text)
                    yield StreamChunk(
                        content=token,
                        is_final=True,
                        tool_calls=tool_calls if tool_calls else None,
                    )
                    return
                else:
                    yield StreamChunk(content=token, is_final=False)

        # Safety net if we never got done=True.
        cleaned, tool_calls = self._parse_tool_calls_from_text(accumulated_text)
        yield StreamChunk(
            content="",
            is_final=True,
            tool_calls=tool_calls if tool_calls else None,
        )

    async def health_check(self) -> bool:
        """Check that Ollama is running by hitting the /api/tags endpoint."""
        try:
            resp = await self._client.get("/api/tags")
            resp.raise_for_status()
            data = resp.json()
            models = data.get("models", [])
            logger.info("Ollama health OK -- %d models available", len(models))
            return True
        except Exception:
            logger.warning("Ollama health check failed", exc_info=True)
            return False

    @property
    def name(self) -> str:
        return "ollama"

    @property
    def supports_tools(self) -> bool:
        # Tool calls are emulated via prompt injection, not native.
        return False

    async def close(self) -> None:
        """Shut down the underlying HTTP client."""
        await self._client.aclose()
