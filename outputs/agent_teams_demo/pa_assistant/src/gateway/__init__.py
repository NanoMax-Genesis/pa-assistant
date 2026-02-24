"""
Gateway subsystem for the PA Assistant.

The gateway is the central message hub that connects channels (CLI, Telegram,
WhatsApp) to the processing pipeline (skills, agents, LLM).  It also houses
the human-in-the-loop approval gate for sensitive actions.

Usage::

    from src.gateway import Gateway, ApprovalGate, InboundMessage, OutboundMessage
"""

from __future__ import annotations

from .approval import ApprovalGate
from .router import Gateway, InboundMessage, OutboundMessage

__all__ = [
    "Gateway",
    "ApprovalGate",
    "InboundMessage",
    "OutboundMessage",
]
