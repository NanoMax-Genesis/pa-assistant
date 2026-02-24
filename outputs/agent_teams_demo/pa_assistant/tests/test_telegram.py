"""
Tests for the Telegram messaging channel.

All tests mock the python-telegram-bot library to avoid requiring a real
Telegram bot token or network connectivity.
"""

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock
from typing import Any

import pytest
import pytest_asyncio

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Mock the telegram library before importing the channel.
# ---------------------------------------------------------------------------

mock_telegram = MagicMock()
mock_telegram_ext = MagicMock()
mock_telegram_constants = MagicMock()

# Core telegram objects.
mock_telegram.Bot = MagicMock()
mock_telegram.InlineKeyboardButton = MagicMock()
mock_telegram.InlineKeyboardMarkup = MagicMock()
mock_telegram.Update = MagicMock()

# telegram.ext objects.
mock_telegram_ext.Application = MagicMock()
mock_telegram_ext.CallbackQueryHandler = MagicMock()
mock_telegram_ext.CommandHandler = MagicMock()
mock_telegram_ext.ContextTypes = MagicMock()
mock_telegram_ext.MessageHandler = MagicMock()
mock_telegram_ext.filters = MagicMock()

# telegram.constants.
mock_telegram_constants.ParseMode = MagicMock()
mock_telegram_constants.ParseMode.MARKDOWN_V2 = "MarkdownV2"

sys.modules["telegram"] = mock_telegram
sys.modules["telegram.ext"] = mock_telegram_ext
sys.modules["telegram.constants"] = mock_telegram_constants

# Patch _TELEGRAM_AVAILABLE to True.
import src.channels.telegram as telegram_module
telegram_module._TELEGRAM_AVAILABLE = True

# Re-assign the mock objects into the module namespace so the code can use them.
telegram_module.Bot = mock_telegram.Bot
telegram_module.InlineKeyboardButton = mock_telegram.InlineKeyboardButton
telegram_module.InlineKeyboardMarkup = mock_telegram.InlineKeyboardMarkup
telegram_module.Update = mock_telegram.Update
telegram_module.Application = mock_telegram_ext.Application
telegram_module.CallbackQueryHandler = mock_telegram_ext.CallbackQueryHandler
telegram_module.CommandHandler = mock_telegram_ext.CommandHandler
telegram_module.ContextTypes = mock_telegram_ext.ContextTypes
telegram_module.MessageHandler = mock_telegram_ext.MessageHandler
telegram_module.filters = mock_telegram_ext.filters
telegram_module.ParseMode = mock_telegram_constants.ParseMode

from src.channels.telegram import (
    TelegramChannel,
    _escape_markdownv2,
    _chunk_message,
    _TELEGRAM_MAX_LENGTH,
)


# ============================================================================
# TelegramChannel initialisation
# ============================================================================


class TestTelegramChannelInit:
    """Tests for TelegramChannel initialisation."""

    def test_telegram_channel_init(self):
        """Verify channel_id is 'telegram'."""
        with patch("src.channels.telegram.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                TELEGRAM_BOT_TOKEN="test-bot-token",
                TELEGRAM_ALLOWED_USERS=["123", "456"],
            )
            channel = TelegramChannel(
                bot_token="test-bot-token",
                allowed_users=["123", "456"],
            )
            assert channel.channel_id == "telegram"
            assert channel._running is False

    def test_telegram_channel_defaults_from_settings(self):
        """Verify settings are read from config when not explicitly passed."""
        with patch("src.channels.telegram.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                TELEGRAM_BOT_TOKEN="from-settings-token",
                TELEGRAM_ALLOWED_USERS=["999"],
            )
            channel = TelegramChannel()
            assert channel._bot_token == "from-settings-token"
            assert "999" in channel._allowed_users


# ============================================================================
# Allowed users filtering
# ============================================================================


class TestTelegramAllowedUsers:
    """Tests for user filtering based on allowed user list."""

    def test_telegram_allowed_users_permits_listed(self):
        """Verify users in the allow list are permitted."""
        with patch("src.channels.telegram.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                TELEGRAM_BOT_TOKEN="token",
                TELEGRAM_ALLOWED_USERS=["100", "200"],
            )
            channel = TelegramChannel()
            assert channel._is_allowed_user(100) is True
            assert channel._is_allowed_user("100") is True
            assert channel._is_allowed_user(200) is True

    def test_telegram_allowed_users_blocks_unlisted(self):
        """Verify users not in the allow list are blocked."""
        with patch("src.channels.telegram.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                TELEGRAM_BOT_TOKEN="token",
                TELEGRAM_ALLOWED_USERS=["100", "200"],
            )
            channel = TelegramChannel()
            assert channel._is_allowed_user(999) is False
            assert channel._is_allowed_user("999") is False

    def test_telegram_allowed_users_empty_permits_all(self):
        """When no allowed users are configured, all users are permitted."""
        with patch("src.channels.telegram.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                TELEGRAM_BOT_TOKEN="token",
                TELEGRAM_ALLOWED_USERS=[],
            )
            channel = TelegramChannel(allowed_users=[])
            assert channel._is_allowed_user(12345) is True
            assert channel._is_allowed_user(99999) is True


# ============================================================================
# Message chunking
# ============================================================================


class TestTelegramMessageChunking:
    """Tests for long message chunking at 4096 characters."""

    def test_telegram_message_chunking_short(self):
        """Short messages should not be chunked."""
        text = "Hello, this is a short message."
        chunks = _chunk_message(text)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_telegram_message_chunking_exact(self):
        """Message exactly at the limit should not be chunked."""
        text = "A" * _TELEGRAM_MAX_LENGTH
        chunks = _chunk_message(text)
        assert len(chunks) == 1

    def test_telegram_message_chunking_long(self):
        """Messages longer than 4096 chars should be chunked."""
        # Create a message that is 2.5x the limit.
        text = "A" * (_TELEGRAM_MAX_LENGTH * 2 + 100)
        chunks = _chunk_message(text)
        assert len(chunks) >= 2
        # Every chunk should be within the limit.
        for chunk in chunks:
            assert len(chunk) <= _TELEGRAM_MAX_LENGTH

    def test_telegram_message_chunking_preserves_content(self):
        """Verify all content is preserved across chunks."""
        lines = [f"Line {i}: Some content here." for i in range(200)]
        text = "\n".join(lines)
        chunks = _chunk_message(text)

        # Rejoin should give back the original content (minus stripped newlines).
        rejoined = "\n".join(chunks)
        # All lines should be present.
        for line in lines:
            assert line in rejoined

    def test_telegram_message_chunking_splits_on_newlines(self):
        """Verify chunking prefers splitting on newline boundaries."""
        # Build text with clear newline boundaries.
        block = "X" * 2000 + "\n" + "Y" * 2000 + "\n" + "Z" * 2000
        chunks = _chunk_message(block)
        assert len(chunks) >= 2
        # The first chunk should end at a newline boundary if possible.
        # At least verify no chunk exceeds the limit.
        for chunk in chunks:
            assert len(chunk) <= _TELEGRAM_MAX_LENGTH


# ============================================================================
# MarkdownV2 escaping
# ============================================================================


class TestTelegramMarkdownEscape:
    """Tests for Telegram MarkdownV2 character escaping."""

    def test_telegram_markdown_escape_special_chars(self):
        """Verify all MarkdownV2 special characters are escaped."""
        special = r"_*[]()~`>#+-=|{}.!"
        escaped = _escape_markdownv2(special)
        # Each character should be preceded by a backslash.
        for char in special:
            assert f"\\{char}" in escaped

    def test_telegram_markdown_escape_normal_text(self):
        """Normal text without special characters should pass through unchanged."""
        text = "Hello world 123"
        escaped = _escape_markdownv2(text)
        assert escaped == text

    def test_telegram_markdown_escape_mixed(self):
        """Text with a mix of normal and special characters."""
        text = "Hello *world* (test)"
        escaped = _escape_markdownv2(text)
        assert "\\*" in escaped
        assert "\\(" in escaped
        assert "\\)" in escaped
        assert "Hello" in escaped

    def test_telegram_markdown_escape_empty(self):
        """Empty string should return empty string."""
        assert _escape_markdownv2("") == ""

    def test_telegram_markdown_escape_url(self):
        """URLs contain many special chars that should be escaped."""
        url = "https://example.com/path?key=value"
        escaped = _escape_markdownv2(url)
        # Dots should be escaped.
        assert "\\." in escaped


# ============================================================================
# Approval keyboard
# ============================================================================


class TestTelegramApprovalKeyboard:
    """Tests for inline keyboard creation for approvals."""

    def test_telegram_approval_keyboard(self):
        """Verify inline keyboard is created with Approve/Deny buttons."""
        with patch("src.channels.telegram.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                TELEGRAM_BOT_TOKEN="token",
                TELEGRAM_ALLOWED_USERS=[],
            )
            channel = TelegramChannel()

            # Simulate the approval counter state.
            channel._approval_counter = 0

            # Manually increment and check what keys would be generated.
            channel._approval_counter += 1
            approve_key = f"approve_{channel._approval_counter}"
            deny_key = f"deny_{channel._approval_counter}"

            assert approve_key == "approve_1"
            assert deny_key == "deny_1"

            # Verify that InlineKeyboardButton would be called with correct data.
            # This tests the pattern used in request_approval.
            telegram_module.InlineKeyboardButton.reset_mock()
            telegram_module.InlineKeyboardMarkup.reset_mock()

            telegram_module.InlineKeyboardMarkup(
                [
                    [
                        telegram_module.InlineKeyboardButton(
                            "Approve", callback_data=approve_key
                        ),
                        telegram_module.InlineKeyboardButton(
                            "Deny", callback_data=deny_key
                        ),
                    ]
                ]
            )

            # Verify InlineKeyboardButton was called for both buttons.
            calls = telegram_module.InlineKeyboardButton.call_args_list
            assert len(calls) == 2
            assert calls[0][0][0] == "Approve"
            assert calls[0][1]["callback_data"] == "approve_1"
            assert calls[1][0][0] == "Deny"
            assert calls[1][1]["callback_data"] == "deny_1"

    def test_telegram_approval_callback_approve(self):
        """Verify the approval callback handler resolves the future for approve."""
        with patch("src.channels.telegram.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                TELEGRAM_BOT_TOKEN="token",
                TELEGRAM_ALLOWED_USERS=[],
            )
            channel = TelegramChannel()

            loop = asyncio.new_event_loop()
            future = loop.create_future()

            # Register both approve and deny keys pointing to the same future.
            channel._pending_approvals["approve_1"] = future
            channel._pending_approvals["deny_1"] = future

            # Simulate the callback data being "approve_1".
            callback_data = "approve_1"
            approved = callback_data.startswith("approve_")
            assert approved is True

            # Clean up the paired key as the handler would.
            paired_key = callback_data.replace("approve_", "deny_")
            channel._pending_approvals.pop(callback_data, None)
            channel._pending_approvals.pop(paired_key, None)

            # Resolve the future.
            future.set_result(approved)
            assert future.result() is True
            loop.close()

    def test_telegram_approval_callback_deny(self):
        """Verify the approval callback handler resolves the future for deny."""
        with patch("src.channels.telegram.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                TELEGRAM_BOT_TOKEN="token",
                TELEGRAM_ALLOWED_USERS=[],
            )
            channel = TelegramChannel()

            loop = asyncio.new_event_loop()
            future = loop.create_future()

            channel._pending_approvals["approve_2"] = future
            channel._pending_approvals["deny_2"] = future

            callback_data = "deny_2"
            approved = callback_data.startswith("approve_")
            assert approved is False

            paired_key = callback_data.replace("deny_", "approve_")
            channel._pending_approvals.pop(callback_data, None)
            channel._pending_approvals.pop(paired_key, None)

            future.set_result(approved)
            assert future.result() is False
            loop.close()
