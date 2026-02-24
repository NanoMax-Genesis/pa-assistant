"""
Messaging channel integrations for the PA Assistant.

Provides WhatsApp and Telegram channel implementations that conform to the
:class:`~src.gateway.router.Channel` protocol, enabling multi-platform
communication through the central gateway.

Usage::

    from src.channels import WhatsAppChannel, TelegramChannel
"""

from __future__ import annotations

from .telegram import TelegramChannel
from .whatsapp import WhatsAppChannel

__all__ = [
    "WhatsAppChannel",
    "TelegramChannel",
]
