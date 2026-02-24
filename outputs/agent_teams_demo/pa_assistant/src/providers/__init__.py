"""
Provider factory and public re-exports.

Usage::

    from src.providers import get_provider
    from src.config import get_settings

    settings = get_settings()
    provider = get_provider(settings)
    response = await provider.complete([...])
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .base import (
    LLMMessage,
    LLMProvider,
    LLMResponse,
    StreamChunk,
    ToolCall,
    ToolDefinition,
    ToolResult,
)

if TYPE_CHECKING:
    from src.config import Settings

logger = logging.getLogger(__name__)

__all__ = [
    "LLMMessage",
    "LLMProvider",
    "LLMResponse",
    "StreamChunk",
    "ToolCall",
    "ToolDefinition",
    "ToolResult",
    "get_provider",
]


def get_provider(settings: "Settings") -> LLMProvider:
    """
    Instantiate and return the appropriate :class:`LLMProvider`.

    Selection logic:

    1. If ``settings.DEFAULT_PROVIDER`` is ``"claude"`` **and** an
       ``ANTHROPIC_API_KEY`` is configured, use :class:`ClaudeProvider`.
    2. If ``settings.DEFAULT_PROVIDER`` is ``"ollama"``, use
       :class:`OllamaProvider`.
    3. Otherwise, auto-detect: prefer Claude when an API key is present,
       fall back to Ollama.

    A log message is emitted indicating which provider was selected.
    """
    explicit = settings.DEFAULT_PROVIDER.lower().strip()

    # --- Explicit selection ---------------------------------------------------
    if explicit == "claude":
        if settings.ANTHROPIC_API_KEY:
            logger.info("Provider selected: Claude (explicit)")
            return _make_claude(settings)
        logger.warning(
            "DEFAULT_PROVIDER is 'claude' but ANTHROPIC_API_KEY is not set; "
            "falling back to Ollama."
        )
        return _make_ollama(settings)

    if explicit == "ollama":
        logger.info("Provider selected: Ollama (explicit)")
        return _make_ollama(settings)

    # --- Auto-detect ----------------------------------------------------------
    if settings.ANTHROPIC_API_KEY:
        logger.info("Provider selected: Claude (auto-detected via API key)")
        return _make_claude(settings)

    logger.info("Provider selected: Ollama (auto-detected, no Anthropic key)")
    return _make_ollama(settings)


# ---------------------------------------------------------------------------
# Private constructors
# ---------------------------------------------------------------------------

def _make_claude(settings: "Settings") -> LLMProvider:
    from .claude_provider import ClaudeProvider

    if not settings.ANTHROPIC_API_KEY:
        raise ValueError("Cannot create ClaudeProvider without ANTHROPIC_API_KEY")

    return ClaudeProvider(api_key=settings.ANTHROPIC_API_KEY)


def _make_ollama(settings: "Settings") -> LLMProvider:
    from .ollama_provider import OllamaProvider

    return OllamaProvider(
        base_url=settings.OLLAMA_BASE_URL,
        model=settings.OLLAMA_MODEL,
    )
