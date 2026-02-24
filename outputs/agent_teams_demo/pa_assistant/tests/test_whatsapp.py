"""
Tests for the WhatsApp messaging channel.

All tests mock the neonize library to avoid requiring WhatsApp Web
connectivity or the neonize native Go bindings.
"""

import asyncio
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock
from dataclasses import dataclass
from typing import Any

import pytest
import pytest_asyncio

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Mock neonize modules before importing the channel.
# ---------------------------------------------------------------------------

# Create mock neonize modules so the import succeeds without the real package.
mock_neonize_client = MagicMock()
mock_neonize_events = MagicMock()
mock_neonize_utils_enum = MagicMock()
mock_neonize_proto = MagicMock()

sys.modules["neonize"] = MagicMock()
sys.modules["neonize.client"] = mock_neonize_client
sys.modules["neonize.events"] = mock_neonize_events
sys.modules["neonize.utils"] = MagicMock()
sys.modules["neonize.utils.enum"] = mock_neonize_utils_enum
sys.modules["neonize.proto"] = MagicMock()
sys.modules["neonize.proto.waE2E"] = MagicMock()
sys.modules["neonize.proto.waE2E.WAWebProtobufsE2E_pb2"] = mock_neonize_proto

# Set up the mock classes/objects needed by the channel.
mock_neonize_client.NewClient = MagicMock()
mock_neonize_events.MessageEv = type("MessageEv", (), {})
mock_neonize_events.ConnectedEv = type("ConnectedEv", (), {})
mock_neonize_events.PairStatusEv = type("PairStatusEv", (), {})
mock_neonize_utils_enum.ReceiptType = MagicMock()
mock_neonize_utils_enum.ReceiptType.READ = "read"
mock_neonize_proto.Message = MagicMock()

# Patch _NEONIZE_AVAILABLE to True in the module.
import src.channels.whatsapp as whatsapp_module
whatsapp_module._NEONIZE_AVAILABLE = True
from src.channels.whatsapp import WhatsAppChannel


# ============================================================================
# WhatsApp Channel tests
# ============================================================================


class TestWhatsAppChannelInit:
    """Tests for WhatsAppChannel initialisation."""

    def test_whatsapp_channel_init(self):
        """Verify channel_id is 'whatsapp'."""
        channel = WhatsAppChannel(session_path="data/test_session.db")
        assert channel.channel_id == "whatsapp"

    def test_whatsapp_channel_defaults(self):
        """Verify default configuration values."""
        channel = WhatsAppChannel()
        assert channel._min_send_interval >= 1.0
        assert channel._running is False
        assert channel._client is None


class TestWhatsAppMessageNormalization:
    """Tests for message normalisation into InboundMessage format."""

    def test_whatsapp_message_normalization(self):
        """Verify the _on_message handler normalises messages correctly."""
        channel = WhatsAppChannel()

        # Set up a mock gateway.
        mock_gateway = MagicMock()
        mock_gateway.ingest = AsyncMock()
        channel._gateway = mock_gateway
        channel._running = True

        # Create a mock message event.
        mock_event = MagicMock()
        mock_event.Info.MessageSource.Sender = "1234567890@s.whatsapp.net"
        mock_event.Info.MessageSource.Chat = "1234567890@s.whatsapp.net"
        mock_event.Info.ID = "msg_id_123"
        mock_event.Message.conversation = "Hello from WhatsApp"
        mock_event.Message.extendedTextMessage = None
        mock_event.Message.imageMessage = None
        mock_event.Message.videoMessage = None
        mock_event.Message.audioMessage = None
        mock_event.Message.documentMessage = None
        mock_event.Message.stickerMessage = None

        # Mock the client for mark_read.
        mock_client = MagicMock()

        # Patch asyncio to capture the coroutine submission.
        with patch("asyncio.get_event_loop") as mock_loop, \
             patch("asyncio.run_coroutine_threadsafe") as mock_run:
            mock_loop.return_value = MagicMock()
            channel._on_message(mock_client, mock_event)

            # Verify run_coroutine_threadsafe was called with the gateway's ingest.
            mock_run.assert_called_once()
            # The first argument should be a coroutine for gateway.ingest.
            call_args = mock_run.call_args
            assert call_args is not None

    def test_whatsapp_extended_text_message(self):
        """Verify extended text messages are also handled."""
        channel = WhatsAppChannel()
        mock_gateway = MagicMock()
        mock_gateway.ingest = AsyncMock()
        channel._gateway = mock_gateway
        channel._running = True

        mock_event = MagicMock()
        mock_event.Info.MessageSource.Sender = "user@s.whatsapp.net"
        mock_event.Info.MessageSource.Chat = "user@s.whatsapp.net"
        mock_event.Info.ID = "msg_id_456"
        # conversation is falsy, extended text is set.
        mock_event.Message.conversation = ""
        mock_event.Message.extendedTextMessage.text = "Extended text message"
        mock_event.Message.imageMessage = None
        mock_event.Message.videoMessage = None
        mock_event.Message.audioMessage = None
        mock_event.Message.documentMessage = None
        mock_event.Message.stickerMessage = None

        mock_client = MagicMock()

        with patch("asyncio.get_event_loop") as mock_loop, \
             patch("asyncio.run_coroutine_threadsafe") as mock_run:
            mock_loop.return_value = MagicMock()
            channel._on_message(mock_client, mock_event)
            mock_run.assert_called_once()


class TestWhatsAppRateLimiting:
    """Tests for rate limiting between messages."""

    def test_whatsapp_rate_limiting_min_interval(self):
        """Verify minimum delay is enforced (at least 1.0s)."""
        channel = WhatsAppChannel(min_send_interval=0.5)
        # Even if user passes 0.5, the minimum should be clamped to 1.0.
        assert channel._min_send_interval >= 1.0

    def test_whatsapp_rate_limiting_custom_interval(self):
        """Verify custom interval above 1.0 is accepted."""
        channel = WhatsAppChannel(min_send_interval=2.5)
        assert channel._min_send_interval == 2.5

    @pytest.mark.asyncio
    async def test_whatsapp_rate_limiting_sends(self):
        """Verify the send method enforces the delay (mock client)."""
        channel = WhatsAppChannel(min_send_interval=1.0)
        channel._client = MagicMock()
        channel._client.send_message = MagicMock()

        # Simulate that the last send was 0.5 seconds ago.
        channel._last_send_time = time.monotonic() - 0.5

        # Create a mock OutboundMessage.
        mock_message = MagicMock()
        mock_message.session_id = "whatsapp:user@s.whatsapp.net"
        mock_message.content = "Test message"

        # The send should introduce a delay. We can verify by checking the
        # time before and after (allowing some tolerance).
        start = time.monotonic()
        with patch("asyncio.get_running_loop") as mock_loop:
            mock_loop.return_value.run_in_executor = AsyncMock()
            await channel.send(mock_message)
        elapsed = time.monotonic() - start
        # It should have waited at least 0.4 seconds (1.0 - 0.5 - tolerance).
        assert elapsed >= 0.3


class TestWhatsAppApprovalFlow:
    """Tests for the approval request/response flow."""

    def test_whatsapp_approval_response_yes(self):
        """Verify 'yes' reply resolves approval to True."""
        channel = WhatsAppChannel()
        loop = asyncio.new_event_loop()
        future = loop.create_future()
        sender_jid = "user@s.whatsapp.net"
        channel._pending_approvals[sender_jid] = future

        channel._handle_approval_response(sender_jid, "yes")
        assert future.done()
        assert future.result() is True
        loop.close()

    def test_whatsapp_approval_response_no(self):
        """Verify 'no' reply resolves approval to False."""
        channel = WhatsAppChannel()
        loop = asyncio.new_event_loop()
        future = loop.create_future()
        sender_jid = "user@s.whatsapp.net"
        channel._pending_approvals[sender_jid] = future

        channel._handle_approval_response(sender_jid, "no")
        assert future.done()
        assert future.result() is False
        loop.close()

    def test_whatsapp_approval_response_variations(self):
        """Verify various affirmative/negative responses."""
        channel = WhatsAppChannel()

        affirmative = ["yes", "y", "approve", "ok", "sure", "confirmed"]
        negative = ["no", "n", "deny", "nope", "cancel"]

        for text in affirmative:
            loop = asyncio.new_event_loop()
            future = loop.create_future()
            jid = f"user_{text}@s.whatsapp.net"
            channel._pending_approvals[jid] = future
            channel._handle_approval_response(jid, text)
            assert future.result() is True, f"Expected True for '{text}'"
            loop.close()

        for text in negative:
            loop = asyncio.new_event_loop()
            future = loop.create_future()
            jid = f"user_{text}@s.whatsapp.net"
            channel._pending_approvals[jid] = future
            channel._handle_approval_response(jid, text)
            assert future.result() is False, f"Expected False for '{text}'"
            loop.close()

    def test_whatsapp_approval_no_pending(self):
        """Calling _handle_approval_response with no pending request is a no-op."""
        channel = WhatsAppChannel()
        # Should not raise.
        channel._handle_approval_response("unknown@s.whatsapp.net", "yes")
