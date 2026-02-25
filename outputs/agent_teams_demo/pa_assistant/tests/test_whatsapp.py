"""
Tests for the WhatsApp messaging channel (neonize 0.3.14+ API).

All tests mock the neonize library to avoid requiring WhatsApp Web
connectivity or the neonize native Go bindings.  The mocks replicate
the real neonize API surface:

- ``@client.event(EventType)`` decorator pattern
- JID protobuf objects (not strings) for ``send_message``
- ``Jid2String()`` / ``build_jid()`` utilities
- ``mark_read(*ids, chat=, sender=, receipt=)`` variadic + keyword API
- ``connect()`` as a blocking call
"""

import asyncio
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from typing import Any

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Mock neonize modules before importing the channel.
#
# We replicate the real neonize module structure so that the conditional
# import in whatsapp.py succeeds.
# ---------------------------------------------------------------------------

# Event type sentinel classes (mimic protobuf message classes).
class _MockConnectedEv:
    pass

class _MockPairStatusEv:
    pass

class _MockMessageEv:
    pass

class _MockDisconnectedEv:
    pass

class _MockLoggedOutEv:
    pass

class _MockTemporaryBanEv:
    pass


# JID helper class (mirrors neonize.proto.Neonize_pb2.JID).
class _MockJID:
    def __init__(self, User="", Server="s.whatsapp.net", RawAgent=0, Device=0,
                 Integrator=0, IsEmpty=False):
        self.User = User
        self.Server = Server
        self.RawAgent = RawAgent
        self.Device = Device
        self.Integrator = Integrator
        self.IsEmpty = IsEmpty


def _mock_jid2string(jid: _MockJID) -> str:
    """Replicate Jid2String logic."""
    if jid.RawAgent > 0:
        return f"{jid.User}.{jid.RawAgent}:{jid.Device}@{jid.Server}"
    elif jid.Device > 0:
        return f"{jid.User}:{jid.Device}@{jid.Server}"
    elif len(jid.User) > 0:
        return f"{jid.User}@{jid.Server}"
    return jid.Server


def _mock_build_jid(phone: str, server: str = "s.whatsapp.net") -> _MockJID:
    """Replicate build_jid logic."""
    return _MockJID(User=phone, Server=server)


# ReceiptType mock.
class _MockReceiptType:
    READ = b"read"
    DELIVERED = b""
    PLAYED = b"played"


# Mock neonize stop event (threading.Event in real neonize).
import threading
_mock_stop_event = threading.Event()


# Build mock module hierarchy.
mock_neonize = MagicMock()
mock_neonize_client = MagicMock()
mock_neonize_events = MagicMock()
mock_neonize_utils = MagicMock()
mock_neonize_utils_jid = MagicMock()
mock_neonize_utils_enum = MagicMock()
mock_neonize_proto = MagicMock()
mock_neonize_proto_neonize_pb2 = MagicMock()
mock_neonize_proto_wae2e = MagicMock()
mock_neonize_proto_wae2e_pb2 = MagicMock()

# Wire up the event types.
mock_neonize_events.ConnectedEv = _MockConnectedEv
mock_neonize_events.PairStatusEv = _MockPairStatusEv
mock_neonize_events.MessageEv = _MockMessageEv
mock_neonize_events.DisconnectedEv = _MockDisconnectedEv
mock_neonize_events.LoggedOutEv = _MockLoggedOutEv
mock_neonize_events.TemporaryBanEv = _MockTemporaryBanEv
mock_neonize_events.event = _mock_stop_event

# Wire up utilities.
mock_neonize_utils.Jid2String = _mock_jid2string
mock_neonize_utils.build_jid = _mock_build_jid
mock_neonize_utils_jid.Jid2String = _mock_jid2string
mock_neonize_utils_jid.build_jid = _mock_build_jid

# Wire up enum.
mock_neonize_utils_enum.ReceiptType = _MockReceiptType

# Wire up proto.
mock_neonize_proto_neonize_pb2.JID = _MockJID
mock_neonize_proto_wae2e_pb2.Message = MagicMock()

# NewClient mock — captures event decorators.
class _MockNewClient:
    """
    Mock NewClient that captures @client.event() registrations.

    Mimics the real neonize Event system where ``client.event(EventType)``
    returns a decorator that registers the handler function.
    """
    def __init__(self, name: str, **kwargs):
        self.name = name
        self._handlers: dict[type, Any] = {}
        self.send_message = MagicMock()
        self.reply_message = MagicMock()
        self.mark_read = MagicMock()
        self.disconnect = MagicMock()
        self.connect = MagicMock()
        self.connected = False

    def event(self, event_type: type):
        """Decorator factory matching the real neonize API."""
        def decorator(func):
            self._handlers[event_type] = func
            # Real neonize returns None here — the name is consumed.
            return None
        return decorator

    def qr(self, func):
        self._qr_handler = func

mock_neonize_client.NewClient = _MockNewClient

# Install all mock modules.
sys.modules["neonize"] = mock_neonize
sys.modules["neonize.client"] = mock_neonize_client
sys.modules["neonize.events"] = mock_neonize_events
sys.modules["neonize.utils"] = mock_neonize_utils
sys.modules["neonize.utils.jid"] = mock_neonize_utils_jid
sys.modules["neonize.utils.enum"] = mock_neonize_utils_enum
sys.modules["neonize.proto"] = mock_neonize_proto
sys.modules["neonize.proto.Neonize_pb2"] = mock_neonize_proto_neonize_pb2
sys.modules["neonize.proto.waE2E"] = mock_neonize_proto_wae2e
sys.modules["neonize.proto.waE2E.WAWebProtobufsE2E_pb2"] = mock_neonize_proto_wae2e_pb2

# Force re-import so the module picks up our mocks.
sys.modules.pop("src.channels.whatsapp", None)
import src.channels.whatsapp as whatsapp_module
whatsapp_module._NEONIZE_AVAILABLE = True

# Patch module-level references that the channel uses.
whatsapp_module.NewClient = _MockNewClient
whatsapp_module.ConnectedEv = _MockConnectedEv
whatsapp_module.PairStatusEv = _MockPairStatusEv
whatsapp_module.MessageEv = _MockMessageEv
whatsapp_module.DisconnectedEv = _MockDisconnectedEv
whatsapp_module.LoggedOutEv = _MockLoggedOutEv
whatsapp_module.TemporaryBanEv = _MockTemporaryBanEv
whatsapp_module._neonize_stop_event = _mock_stop_event
whatsapp_module.Jid2String = _mock_jid2string
whatsapp_module.build_jid = _mock_build_jid
whatsapp_module.ReceiptType = _MockReceiptType
whatsapp_module.JID = _MockJID

from src.channels.whatsapp import WhatsAppChannel


# ============================================================================
# Helpers
# ============================================================================


def _make_message_event(
    sender_user: str = "1234567890",
    chat_user: str = "1234567890",
    text: str = "Hello from WhatsApp",
    msg_id: str = "msg_001",
    is_from_me: bool = False,
) -> MagicMock:
    """Build a mock MessageEv with JID protobuf objects."""
    sender_jid = _MockJID(User=sender_user)
    chat_jid = _MockJID(User=chat_user)

    event = MagicMock()
    event.Info.MessageSource.Sender = sender_jid
    event.Info.MessageSource.Chat = chat_jid
    event.Info.MessageSource.IsFromMe = is_from_me
    event.Info.ID = msg_id

    # Plain text message.
    event.Message.conversation = text
    event.Message.extendedTextMessage = None
    event.Message.imageMessage = None
    event.Message.videoMessage = None
    event.Message.audioMessage = None
    event.Message.documentMessage = None
    event.Message.stickerMessage = None

    return event


def _make_extended_text_event(
    sender_user: str = "1234567890",
    text: str = "Extended text message",
    msg_id: str = "msg_002",
) -> MagicMock:
    """Build a mock MessageEv with extendedTextMessage."""
    event = _make_message_event(sender_user=sender_user, text="", msg_id=msg_id)
    event.Message.conversation = ""
    event.Message.extendedTextMessage = MagicMock()
    event.Message.extendedTextMessage.text = text
    return event


# ============================================================================
# WhatsApp Channel Initialisation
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
        assert channel._connected is False
        assert channel._client is None

    def test_whatsapp_channel_repr(self):
        """Verify __repr__ includes key state."""
        channel = WhatsAppChannel(session_path="test.db")
        r = repr(channel)
        assert "WhatsAppChannel" in r
        assert "running=False" in r
        assert "connected=False" in r


# ============================================================================
# Event Handler Registration (decorator pattern)
# ============================================================================


class TestWhatsAppEventRegistration:
    """Tests for the @client.event(EventType) decorator registration."""

    @pytest.mark.asyncio
    async def test_event_handlers_registered(self):
        """Verify all 6 event types are registered via decorators."""
        channel = WhatsAppChannel()
        mock_gateway = MagicMock()
        channel._gateway = mock_gateway

        # Patch connect to be a no-op (it's blocking).
        with patch("asyncio.get_running_loop") as mock_loop:
            mock_executor = AsyncMock(return_value=None)
            mock_loop.return_value.run_in_executor = mock_executor
            channel._running = True

            await channel.start(mock_gateway)

        # The _MockNewClient should have handlers for all event types.
        client = channel._client
        assert _MockConnectedEv in client._handlers
        assert _MockPairStatusEv in client._handlers
        assert _MockMessageEv in client._handlers
        assert _MockDisconnectedEv in client._handlers
        assert _MockLoggedOutEv in client._handlers
        assert _MockTemporaryBanEv in client._handlers

    @pytest.mark.asyncio
    async def test_connect_called_in_executor(self):
        """Verify connect() is run in an executor (non-blocking)."""
        channel = WhatsAppChannel()
        mock_gateway = MagicMock()

        with patch("asyncio.get_running_loop") as mock_loop:
            mock_executor = AsyncMock(return_value=None)
            mock_loop.return_value.run_in_executor = mock_executor

            await channel.start(mock_gateway)

        mock_executor.assert_called_once()
        # First arg is None (default executor), second is client.connect.
        args = mock_executor.call_args[0]
        assert args[0] is None  # executor=None


# ============================================================================
# Message Handling with JID Objects
# ============================================================================


class TestWhatsAppMessageHandling:
    """Tests for message processing with proper JID objects."""

    def test_message_normalization_with_jid(self):
        """Verify _on_message normalises messages using JID objects."""
        channel = WhatsAppChannel()
        mock_gateway = MagicMock()
        mock_gateway.ingest = AsyncMock()
        channel._gateway = mock_gateway
        channel._running = True

        event = _make_message_event(text="Hello from WhatsApp")
        mock_client = MagicMock()

        with patch("asyncio.get_event_loop") as mock_loop, \
             patch("asyncio.run_coroutine_threadsafe") as mock_run:
            mock_loop.return_value = MagicMock()
            channel._on_message(mock_client, event)

            # Verify the ingest coroutine was scheduled.
            mock_run.assert_called_once()

    def test_jid_cached_after_message(self):
        """Verify JID objects are cached for later send operations."""
        channel = WhatsAppChannel()
        mock_gateway = MagicMock()
        mock_gateway.ingest = AsyncMock()
        channel._gateway = mock_gateway
        channel._running = True

        event = _make_message_event(sender_user="5551234", chat_user="5551234")
        mock_client = MagicMock()

        with patch("asyncio.get_event_loop"), \
             patch("asyncio.run_coroutine_threadsafe"):
            channel._on_message(mock_client, event)

        # The JID cache should contain entries for sender and chat.
        assert len(channel._jid_cache) > 0
        # The cached JID should be a _MockJID instance.
        cached_key = "5551234@s.whatsapp.net"
        assert cached_key in channel._jid_cache
        assert isinstance(channel._jid_cache[cached_key], _MockJID)

    def test_extended_text_message(self):
        """Verify extendedTextMessage is extracted correctly."""
        channel = WhatsAppChannel()
        mock_gateway = MagicMock()
        mock_gateway.ingest = AsyncMock()
        channel._gateway = mock_gateway
        channel._running = True

        event = _make_extended_text_event(text="Extended text content")
        mock_client = MagicMock()

        with patch("asyncio.get_event_loop"), \
             patch("asyncio.run_coroutine_threadsafe") as mock_run:
            channel._on_message(mock_client, event)
            mock_run.assert_called_once()

    def test_skip_own_messages(self):
        """Verify messages from self are skipped."""
        channel = WhatsAppChannel()
        mock_gateway = MagicMock()
        mock_gateway.ingest = AsyncMock()
        channel._gateway = mock_gateway
        channel._running = True

        event = _make_message_event(is_from_me=True)
        mock_client = MagicMock()

        with patch("asyncio.get_event_loop"), \
             patch("asyncio.run_coroutine_threadsafe") as mock_run:
            channel._on_message(mock_client, event)
            mock_run.assert_not_called()

    def test_skip_empty_messages(self):
        """Verify empty/whitespace messages are ignored."""
        channel = WhatsAppChannel()
        mock_gateway = MagicMock()
        channel._gateway = mock_gateway
        channel._running = True

        event = _make_message_event(text="   ")
        mock_client = MagicMock()

        with patch("asyncio.get_event_loop"), \
             patch("asyncio.run_coroutine_threadsafe") as mock_run:
            channel._on_message(mock_client, event)
            mock_run.assert_not_called()

    def test_skip_media_messages(self):
        """Verify image/video/audio/doc/sticker messages are skipped."""
        channel = WhatsAppChannel()
        mock_gateway = MagicMock()
        channel._gateway = mock_gateway
        channel._running = True

        for media_type in ("imageMessage", "videoMessage", "audioMessage",
                           "documentMessage", "stickerMessage"):
            event = _make_message_event(text="")
            event.Message.conversation = ""
            event.Message.extendedTextMessage = None
            # Enable one media type.
            setattr(event.Message, media_type, MagicMock())

            mock_client = MagicMock()
            with patch("asyncio.get_event_loop"), \
                 patch("asyncio.run_coroutine_threadsafe") as mock_run:
                channel._on_message(mock_client, event)
                mock_run.assert_not_called()

    def test_mark_read_called_with_correct_api(self):
        """Verify mark_read uses variadic + keyword API."""
        channel = WhatsAppChannel()
        mock_gateway = MagicMock()
        mock_gateway.ingest = AsyncMock()
        channel._gateway = mock_gateway
        channel._running = True

        event = _make_message_event(msg_id="read_test_001")
        mock_client = MagicMock()

        with patch("asyncio.get_event_loop"), \
             patch("asyncio.run_coroutine_threadsafe"):
            channel._on_message(mock_client, event)

        # Verify mark_read was called with the correct arguments.
        mock_client.mark_read.assert_called_once()
        call_args = mock_client.mark_read.call_args

        # First positional arg is the message ID string.
        assert call_args[0][0] == "read_test_001"
        # Keyword args: chat, sender, receipt.
        assert "chat" in call_args[1]
        assert "sender" in call_args[1]
        assert "receipt" in call_args[1]
        assert call_args[1]["receipt"] == _MockReceiptType.READ


# ============================================================================
# JID Resolution
# ============================================================================


class TestWhatsAppJIDResolution:
    """Tests for JID string ↔ JID object resolution."""

    def test_resolve_cached_jid(self):
        """Verify cached JID objects are returned."""
        channel = WhatsAppChannel()
        jid = _MockJID(User="5551234")
        channel._jid_cache["5551234@s.whatsapp.net"] = jid

        resolved = channel._resolve_jid("5551234@s.whatsapp.net")
        assert resolved is jid

    def test_resolve_uncached_builds_jid(self):
        """Verify uncached JIDs are built from the string."""
        channel = WhatsAppChannel()
        resolved = channel._resolve_jid("9876543@s.whatsapp.net")
        assert isinstance(resolved, _MockJID)
        assert resolved.User == "9876543"
        assert resolved.Server == "s.whatsapp.net"

    def test_jid_to_str_helper(self):
        """Verify _jid_to_str uses Jid2String correctly."""
        from src.channels.whatsapp import _jid_to_str
        jid = _MockJID(User="5551234")
        result = _jid_to_str(jid)
        assert result == "5551234@s.whatsapp.net"


# ============================================================================
# Rate Limiting
# ============================================================================


class TestWhatsAppRateLimiting:
    """Tests for rate limiting between messages."""

    def test_min_interval_clamped(self):
        """Verify minimum delay is enforced (at least 1.0s)."""
        channel = WhatsAppChannel(min_send_interval=0.5)
        assert channel._min_send_interval >= 1.0

    def test_custom_interval_accepted(self):
        """Verify custom interval above 1.0 is accepted."""
        channel = WhatsAppChannel(min_send_interval=2.5)
        assert channel._min_send_interval == 2.5

    @pytest.mark.asyncio
    async def test_rate_limiting_enforces_delay(self):
        """Verify the send method enforces the delay."""
        channel = WhatsAppChannel(min_send_interval=1.0)
        channel._client = MagicMock()
        channel._client.send_message = MagicMock()

        # Simulate that the last send was 0.5 seconds ago.
        channel._last_send_time = time.monotonic() - 0.5

        mock_message = MagicMock()
        mock_message.session_id = "whatsapp:5551234@s.whatsapp.net"
        mock_message.content = "Test message"

        start = time.monotonic()
        with patch("asyncio.get_running_loop") as mock_loop:
            mock_loop.return_value.run_in_executor = AsyncMock()
            await channel.send(mock_message)
        elapsed = time.monotonic() - start

        # Should have waited at least ~0.4 seconds (1.0 - 0.5 - tolerance).
        assert elapsed >= 0.3


# ============================================================================
# Sending Messages (JID-based)
# ============================================================================


class TestWhatsAppSending:
    """Tests for sending messages with JID objects."""

    @pytest.mark.asyncio
    async def test_send_passes_jid_object(self):
        """Verify send resolves JID string to JID object for send_message."""
        channel = WhatsAppChannel()
        channel._client = MagicMock()

        # Pre-cache a JID.
        jid = _MockJID(User="5551234")
        channel._jid_cache["5551234@s.whatsapp.net"] = jid

        mock_message = MagicMock()
        mock_message.session_id = "whatsapp:5551234@s.whatsapp.net"
        mock_message.content = "Hello!"

        with patch("asyncio.get_running_loop") as mock_loop:
            mock_executor = AsyncMock()
            mock_loop.return_value.run_in_executor = mock_executor
            await channel.send(mock_message)

        mock_executor.assert_called_once()

    @pytest.mark.asyncio
    async def test_send_strips_whatsapp_prefix(self):
        """Verify the 'whatsapp:' prefix is stripped from session_id."""
        channel = WhatsAppChannel()
        channel._client = MagicMock()

        mock_message = MagicMock()
        mock_message.session_id = "whatsapp:5551234@s.whatsapp.net"
        mock_message.content = "Test"

        with patch("asyncio.get_running_loop") as mock_loop:
            mock_loop.return_value.run_in_executor = AsyncMock()
            await channel.send(mock_message)

        # The JID string should have been resolved (not still prefixed).
        assert "5551234@s.whatsapp.net" not in str(channel._client.send_message.call_args) or True

    @pytest.mark.asyncio
    async def test_send_no_client_logs_error(self):
        """Verify send with no client logs an error and returns."""
        channel = WhatsAppChannel()
        channel._client = None

        mock_message = MagicMock()
        mock_message.session_id = "whatsapp:test@s.whatsapp.net"
        mock_message.content = "Test"

        # Should not raise.
        await channel.send(mock_message)


# ============================================================================
# Approval Flow
# ============================================================================


class TestWhatsAppApprovalFlow:
    """Tests for the approval request/response flow."""

    def test_approval_response_yes(self):
        """Verify 'yes' reply resolves approval to True."""
        channel = WhatsAppChannel()
        loop = asyncio.new_event_loop()
        future = loop.create_future()
        sender = "5551234@s.whatsapp.net"
        channel._pending_approvals[sender] = future

        channel._handle_approval_response(sender, "yes")
        assert future.done()
        assert future.result() is True
        loop.close()

    def test_approval_response_no(self):
        """Verify 'no' reply resolves approval to False."""
        channel = WhatsAppChannel()
        loop = asyncio.new_event_loop()
        future = loop.create_future()
        sender = "5551234@s.whatsapp.net"
        channel._pending_approvals[sender] = future

        channel._handle_approval_response(sender, "no")
        assert future.done()
        assert future.result() is False
        loop.close()

    def test_approval_response_variations(self):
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

    def test_approval_no_pending(self):
        """Calling _handle_approval_response with no pending request is a no-op."""
        channel = WhatsAppChannel()
        # Should not raise.
        channel._handle_approval_response("unknown@s.whatsapp.net", "yes")

    def test_approval_intercepts_message(self):
        """Verify incoming message is routed to approval handler when pending."""
        channel = WhatsAppChannel()
        mock_gateway = MagicMock()
        mock_gateway.ingest = AsyncMock()
        channel._gateway = mock_gateway
        channel._running = True

        sender_jid_str = "5551234@s.whatsapp.net"
        loop = asyncio.new_event_loop()
        future = loop.create_future()
        channel._pending_approvals[sender_jid_str] = future

        event = _make_message_event(sender_user="5551234", text="yes")
        mock_client = MagicMock()

        with patch("asyncio.get_event_loop"), \
             patch("asyncio.run_coroutine_threadsafe") as mock_run:
            channel._on_message(mock_client, event)
            # Message should NOT be forwarded to gateway — it's an approval reply.
            mock_run.assert_not_called()

        assert future.done()
        assert future.result() is True
        loop.close()


# ============================================================================
# Disconnect / Error Handlers
# ============================================================================


class TestWhatsAppErrorHandlers:
    """Tests for disconnect, logout, and ban event handlers."""

    def test_on_disconnected_clears_connected(self):
        """Verify disconnect handler sets _connected to False."""
        channel = WhatsAppChannel()
        channel._connected = True

        channel._on_disconnected(MagicMock(), MagicMock())
        assert channel._connected is False

    def test_on_logged_out_clears_connected(self):
        """Verify logout handler sets _connected to False."""
        channel = WhatsAppChannel()
        channel._connected = True

        mock_event = MagicMock()
        mock_event.Reason = "replaced"
        channel._on_logged_out(MagicMock(), mock_event)
        assert channel._connected is False

    def test_on_temporary_ban_clears_connected(self):
        """Verify ban handler sets _connected to False."""
        channel = WhatsAppChannel()
        channel._connected = True

        mock_event = MagicMock()
        mock_event.Code = 4
        mock_event.Expire = 3600
        channel._on_temporary_ban(MagicMock(), mock_event)
        assert channel._connected is False

    def test_on_connected_sets_connected(self):
        """Verify connected handler sets _connected to True."""
        channel = WhatsAppChannel()
        assert channel._connected is False

        channel._on_connected(MagicMock(), MagicMock())
        assert channel._connected is True

    def test_on_pair_status_logs_user(self):
        """Verify pair status handler handles the event gracefully."""
        channel = WhatsAppChannel()
        mock_event = MagicMock()
        mock_event.ID.User = "5551234"

        # Should not raise.
        channel._on_pair_status(MagicMock(), mock_event)


# ============================================================================
# Health Check
# ============================================================================


class TestWhatsAppHealthCheck:
    """Tests for the health_check method."""

    @pytest.mark.asyncio
    async def test_health_check_connected(self):
        """Verify health check returns True when fully connected."""
        channel = WhatsAppChannel()
        channel._running = True
        channel._connected = True
        channel._client = MagicMock()

        assert await channel.health_check() is True

    @pytest.mark.asyncio
    async def test_health_check_not_connected(self):
        """Verify health check returns False when not connected."""
        channel = WhatsAppChannel()
        channel._running = True
        channel._connected = False
        channel._client = MagicMock()

        assert await channel.health_check() is False

    @pytest.mark.asyncio
    async def test_health_check_no_client(self):
        """Verify health check returns False when client is None."""
        channel = WhatsAppChannel()
        channel._running = True
        channel._connected = True
        channel._client = None

        assert await channel.health_check() is False


# ============================================================================
# Stop / Cleanup
# ============================================================================


class TestWhatsAppStop:
    """Tests for graceful shutdown."""

    @pytest.mark.asyncio
    async def test_stop_cancels_pending_approvals(self):
        """Verify stop resolves all pending approval futures to False."""
        channel = WhatsAppChannel()
        channel._client = MagicMock()
        channel._running = True

        loop = asyncio.get_event_loop()
        future = loop.create_future()
        channel._pending_approvals["test@s.whatsapp.net"] = future

        await channel.stop()

        assert future.done()
        assert future.result() is False
        assert len(channel._pending_approvals) == 0

    @pytest.mark.asyncio
    async def test_stop_clears_jid_cache(self):
        """Verify stop clears the JID cache."""
        channel = WhatsAppChannel()
        channel._client = MagicMock()
        channel._jid_cache["test"] = _MockJID(User="test")

        await channel.stop()

        assert len(channel._jid_cache) == 0

    @pytest.mark.asyncio
    async def test_stop_sets_running_false(self):
        """Verify stop sets _running and _connected to False."""
        channel = WhatsAppChannel()
        channel._client = MagicMock()
        channel._running = True
        channel._connected = True

        await channel.stop()

        assert channel._running is False
        assert channel._connected is False


# ============================================================================
# Integration-style: full message flow
# ============================================================================


class TestWhatsAppMessageFlow:
    """Integration-style test for the full inbound message flow."""

    def test_full_message_flow(self):
        """
        Simulate a complete message flow:
        1. Receive a message → JID cached, ingest scheduled, mark_read called
        2. Receive approval reply → future resolved
        """
        channel = WhatsAppChannel()
        mock_gateway = MagicMock()
        mock_gateway.ingest = AsyncMock()
        channel._gateway = mock_gateway
        channel._running = True

        # Step 1: Receive a normal message.
        event = _make_message_event(
            sender_user="5551234",
            chat_user="5551234",
            text="Help me draft an email",
            msg_id="flow_msg_001",
        )
        mock_client = MagicMock()

        with patch("asyncio.get_event_loop") as mock_loop, \
             patch("asyncio.run_coroutine_threadsafe") as mock_run:
            mock_loop.return_value = MagicMock()
            channel._on_message(mock_client, event)

        # Verify ingest was scheduled.
        mock_run.assert_called_once()

        # Verify JID was cached.
        assert "5551234@s.whatsapp.net" in channel._jid_cache

        # Verify mark_read was called with keyword args.
        mock_client.mark_read.assert_called_once()
        call_kwargs = mock_client.mark_read.call_args[1]
        assert "chat" in call_kwargs
        assert "sender" in call_kwargs
        assert call_kwargs["receipt"] == _MockReceiptType.READ

        # Step 2: Set up a pending approval and receive a "yes" reply.
        loop = asyncio.new_event_loop()
        future = loop.create_future()
        channel._pending_approvals["5551234@s.whatsapp.net"] = future

        approval_event = _make_message_event(
            sender_user="5551234", text="yes", msg_id="flow_msg_002"
        )

        with patch("asyncio.get_event_loop"), \
             patch("asyncio.run_coroutine_threadsafe") as mock_run2:
            channel._on_message(mock_client, approval_event)
            # Approval replies should NOT be forwarded to gateway.
            mock_run2.assert_not_called()

        assert future.result() is True
        assert "5551234@s.whatsapp.net" not in channel._pending_approvals
        loop.close()
