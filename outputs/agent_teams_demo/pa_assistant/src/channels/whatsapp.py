"""
WhatsApp messaging channel via the neonize library (v0.3.14+).

Uses neonize (Python bindings for the Whatsmeow Go library) to connect to
WhatsApp Web and send/receive messages.  Implements the
:class:`~src.gateway.router.Channel` protocol so the gateway can route
messages to and from WhatsApp seamlessly.

Neonize API notes (v0.3.14)
---------------------------
- Event handlers are registered with the ``@client.event(EventType)``
  decorator.  Handlers receive exactly two arguments: ``(client, event)``.
- ``send_message()`` requires a JID protobuf object, not a string.
- ``mark_read()`` uses variadic ``*message_ids``; all other parameters
  (``chat``, ``sender``, ``receipt``) are keyword-only.
- ``client.connect()`` is a **blocking** call (ctypes into Go) and must be
  run inside ``run_in_executor`` to avoid blocking the asyncio loop.
- QR codes are displayed automatically via *segno* unless overridden.

.. warning::

    WhatsApp does **not** officially support third-party automation.  Using
    this channel may carry a risk of account suspension.  To minimise risk:

    - Always enable rate limiting (enforced at a minimum of 1 second between
      sends).
    - Do not send bulk or unsolicited messages.
    - Keep interactions conversational and user-initiated.
    - Review WhatsApp's Terms of Service before deploying.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Conditional neonize import
# ---------------------------------------------------------------------------

_NEONIZE_AVAILABLE = False

try:
    from neonize.client import NewClient
    from neonize.events import (
        ConnectedEv,
        DisconnectedEv,
        LoggedOutEv,
        MessageEv,
        PairStatusEv,
        TemporaryBanEv,
        event as _neonize_stop_event,
    )
    from neonize.utils import Jid2String, build_jid
    from neonize.utils.enum import ReceiptType
    from neonize.proto.Neonize_pb2 import JID
    from neonize.proto.waE2E.WAWebProtobufsE2E_pb2 import (
        Message as WAMessage,
    )

    _NEONIZE_AVAILABLE = True
except ImportError:
    logger.debug(
        "neonize is not installed. WhatsApp channel will not be available. "
        "Install with: pip install neonize"
    )

if TYPE_CHECKING:
    from src.gateway.router import Gateway, InboundMessage, OutboundMessage


def _jid_to_str(jid: Any) -> str:
    """Convert a JID protobuf object to a string, with fallback."""
    if _NEONIZE_AVAILABLE:
        try:
            return Jid2String(jid)
        except Exception:
            return str(jid)
    return str(jid)


class WhatsAppChannel:
    """
    WhatsApp messaging channel powered by the neonize library.

    Implements the :class:`~src.gateway.router.Channel` protocol:

    - :meth:`send` -- deliver an outbound message to a WhatsApp contact.
    - :meth:`request_approval` -- send an approval prompt and wait for a
      yes/no reply.

    Rate limiting is enforced with a configurable minimum interval between
    outbound messages (default: 1 second).

    Parameters
    ----------
    session_path:
        Filesystem path for the neonize session store (SQLite database that
        holds encryption keys and session state).
    min_send_interval:
        Minimum number of seconds between consecutive outbound messages.
    """

    channel_id: str = "whatsapp"

    def __init__(
        self,
        session_path: str = "data/whatsapp_session.db",
        min_send_interval: float = 1.0,
    ) -> None:
        if not _NEONIZE_AVAILABLE:
            raise RuntimeError(
                "The neonize library is required for WhatsApp integration but "
                "is not installed.  Install it with:\n\n"
                "    pip install neonize\n\n"
                "Note: neonize requires Go to be installed for CGo bindings."
            )

        self._session_path = session_path
        self._min_send_interval = max(min_send_interval, 1.0)
        self._last_send_time: float = 0.0
        self._client: Any = None  # neonize.NewClient
        self._gateway: Gateway | None = None
        self._running = False
        self._connected = False

        # Pending approval requests: mapping from JID string -> asyncio.Future[bool]
        self._pending_approvals: dict[str, asyncio.Future[bool]] = {}

        # Store JID objects for sending replies back (JID string -> JID protobuf)
        self._jid_cache: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self, gateway: "Gateway") -> None:
        """
        Initialise the neonize client, register event handlers via the
        ``@client.event()`` decorator, and connect.

        Parameters
        ----------
        gateway:
            The :class:`Gateway` instance to route inbound messages through.
        """
        self._gateway = gateway
        self._running = True

        logger.info("Starting WhatsApp channel (session=%s)", self._session_path)

        # Create the neonize client with the session database path.
        self._client = NewClient(self._session_path)

        # Register event handlers using the @client.event() decorator pattern.
        # We use closures to capture `self` since neonize handlers must have
        # the signature (client, event) with exactly 2 arguments.
        channel = self  # capture for closures

        @self._client.event(ConnectedEv)
        def on_connected(client: Any, event: Any) -> None:
            channel._on_connected(client, event)

        @self._client.event(PairStatusEv)
        def on_pair_status(client: Any, event: Any) -> None:
            channel._on_pair_status(client, event)

        @self._client.event(MessageEv)
        def on_message(client: Any, event: Any) -> None:
            channel._on_message(client, event)

        @self._client.event(DisconnectedEv)
        def on_disconnected(client: Any, event: Any) -> None:
            channel._on_disconnected(client, event)

        @self._client.event(LoggedOutEv)
        def on_logged_out(client: Any, event: Any) -> None:
            channel._on_logged_out(client, event)

        @self._client.event(TemporaryBanEv)
        def on_temporary_ban(client: Any, event: Any) -> None:
            channel._on_temporary_ban(client, event)

        # connect() is a blocking ctypes call into Go — run in executor.
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(None, self._client.connect)
        except Exception:
            logger.exception("WhatsApp client connection failed")
            self._running = False

    async def stop(self) -> None:
        """Disconnect cleanly from WhatsApp."""
        self._running = False
        self._connected = False

        # Signal the neonize stop event so connect() returns.
        if _NEONIZE_AVAILABLE:
            try:
                _neonize_stop_event.set()
            except Exception:
                pass

        if self._client is not None:
            try:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, self._client.disconnect)
            except Exception:
                logger.exception("Error disconnecting WhatsApp client")
            self._client = None

        # Cancel any pending approval futures.
        for jid_str, future in self._pending_approvals.items():
            if not future.done():
                future.set_result(False)
        self._pending_approvals.clear()
        self._jid_cache.clear()

        logger.info("WhatsApp channel stopped")

    # ------------------------------------------------------------------
    # Internal event handlers (called from neonize decorator closures)
    # ------------------------------------------------------------------

    def _on_connected(self, client: Any, event: Any) -> None:
        """Called when the client successfully connects to WhatsApp."""
        self._connected = True
        logger.info("WhatsApp connected successfully")

    def _on_pair_status(self, client: Any, event: Any) -> None:
        """Called during QR code pairing with status info."""
        try:
            user_id = event.ID.User if hasattr(event, "ID") else "unknown"
            logger.info("WhatsApp paired successfully as %s", user_id)
        except Exception:
            logger.info("WhatsApp pairing status received")

    def _on_disconnected(self, client: Any, event: Any) -> None:
        """Called when the connection to WhatsApp is lost."""
        self._connected = False
        logger.warning("WhatsApp disconnected")

    def _on_logged_out(self, client: Any, event: Any) -> None:
        """Called when the session is logged out (may need re-pairing)."""
        self._connected = False
        reason = getattr(event, "Reason", "unknown")
        logger.error(
            "WhatsApp logged out (reason=%s). You may need to re-pair "
            "by deleting the session database and restarting.",
            reason,
        )

    def _on_temporary_ban(self, client: Any, event: Any) -> None:
        """Called when WhatsApp issues a temporary ban."""
        self._connected = False
        code = getattr(event, "Code", "unknown")
        expire = getattr(event, "Expire", "unknown")
        logger.error(
            "WhatsApp temporary ban! Code=%s, Expires=%s. "
            "Reduce message frequency and review WhatsApp ToS.",
            code,
            expire,
        )

    def _on_message(self, client: Any, event: Any) -> None:
        """
        Handle an incoming WhatsApp message.

        Normalises the message into an :class:`InboundMessage` and sends it
        to the gateway for processing.
        """
        if not self._running or self._gateway is None:
            return

        try:
            # Extract message information from the neonize MessageEv.
            info = event.Info
            sender_jid = info.MessageSource.Sender  # JID protobuf object
            chat_jid = info.MessageSource.Chat       # JID protobuf object

            # Convert JIDs to strings for indexing.
            sender_str = _jid_to_str(sender_jid)
            chat_str = _jid_to_str(chat_jid)

            # Cache the JID objects for sending replies back.
            self._jid_cache[chat_str] = chat_jid
            self._jid_cache[sender_str] = sender_jid

            # Skip messages from self.
            if getattr(info.MessageSource, "IsFromMe", False):
                return

            # Extract text content from the protobuf Message.
            message = event.Message
            text_content: str | None = None

            if hasattr(message, "conversation") and message.conversation:
                text_content = message.conversation
            elif (
                hasattr(message, "extendedTextMessage")
                and message.extendedTextMessage
                and hasattr(message.extendedTextMessage, "text")
                and message.extendedTextMessage.text
            ):
                text_content = message.extendedTextMessage.text
            elif hasattr(message, "imageMessage") and message.imageMessage:
                logger.info("Received image from %s (not processed)", sender_str)
                return
            elif hasattr(message, "videoMessage") and message.videoMessage:
                logger.info("Received video from %s (not processed)", sender_str)
                return
            elif hasattr(message, "audioMessage") and message.audioMessage:
                logger.info("Received audio from %s (not processed)", sender_str)
                return
            elif hasattr(message, "documentMessage") and message.documentMessage:
                logger.info("Received document from %s (not processed)", sender_str)
                return
            elif hasattr(message, "stickerMessage") and message.stickerMessage:
                logger.info("Received sticker from %s (not processed)", sender_str)
                return
            else:
                logger.debug("Received unsupported message type from %s", sender_str)
                return

            if not text_content or not text_content.strip():
                return

            # Check if this is a response to a pending approval request.
            if sender_str in self._pending_approvals:
                self._handle_approval_response(sender_str, text_content.strip())
                return

            # Build an InboundMessage and route it through the gateway.
            from src.gateway.router import InboundMessage

            inbound = InboundMessage(
                content=text_content.strip(),
                channel_id=self.channel_id,
                session_id=f"whatsapp:{chat_str}",
                author=sender_str,
                metadata={
                    "sender_jid": sender_str,
                    "chat_jid": chat_str,
                },
            )

            # Schedule the async ingest on the running event loop.
            loop = asyncio.get_event_loop()
            asyncio.run_coroutine_threadsafe(
                self._gateway.ingest(inbound), loop
            )

            # Mark the message as read using the correct neonize API:
            # mark_read(*message_ids, chat=JID, sender=JID, receipt=ReceiptType)
            try:
                client.mark_read(
                    info.ID,
                    chat=chat_jid,
                    sender=sender_jid,
                    receipt=ReceiptType.READ,
                )
            except Exception:
                logger.debug("Failed to mark message as read")

        except Exception:
            logger.exception("Error processing incoming WhatsApp message")

    def _handle_approval_response(self, sender_str: str, text: str) -> None:
        """Process a yes/no reply to an approval request."""
        future = self._pending_approvals.pop(sender_str, None)
        if future is None or future.done():
            return

        normalised = text.lower().strip()
        approved = normalised in ("yes", "y", "approve", "ok", "sure", "confirmed")
        future.set_result(approved)

        logger.info(
            "Approval response from %s: %s (%s)",
            sender_str,
            text,
            "approved" if approved else "denied",
        )

    # ------------------------------------------------------------------
    # JID resolution
    # ------------------------------------------------------------------

    def _resolve_jid(self, jid_string: str) -> Any:
        """
        Resolve a JID string back to a JID protobuf object.

        First checks the cache (populated from incoming messages), then
        falls back to building a JID from the string.
        """
        if jid_string in self._jid_cache:
            return self._jid_cache[jid_string]

        # Attempt to build a JID from the string.
        # Format: "user@server" or "user:device@server"
        if _NEONIZE_AVAILABLE and "@" in jid_string:
            user_part, server = jid_string.split("@", 1)
            return build_jid(user_part, server)

        # Last resort: return the string (will likely fail at send time).
        logger.warning("Could not resolve JID for %s", jid_string)
        return jid_string

    # ------------------------------------------------------------------
    # Channel protocol: send
    # ------------------------------------------------------------------

    async def send(self, message: "OutboundMessage") -> None:
        """
        Send a text message back via WhatsApp.

        Enforces a minimum interval between sends for rate limiting.
        The ``send_message()`` call requires a JID protobuf object, not a
        string.

        Parameters
        ----------
        message:
            The outbound message to deliver.
        """
        if self._client is None:
            logger.error("Cannot send: WhatsApp client is not connected")
            return

        # Rate limiting: ensure minimum interval between sends.
        now = time.monotonic()
        elapsed = now - self._last_send_time
        if elapsed < self._min_send_interval:
            await asyncio.sleep(self._min_send_interval - elapsed)

        try:
            # Extract the target JID string from the session_id.
            # session_id format: "whatsapp:<chat_jid_string>"
            chat_jid_str = message.session_id
            if chat_jid_str.startswith("whatsapp:"):
                chat_jid_str = chat_jid_str[len("whatsapp:"):]

            # Resolve to a JID protobuf object for send_message().
            chat_jid = self._resolve_jid(chat_jid_str)

            # send_message() accepts a str or a Message protobuf.
            # Passing a str is simplest — neonize wraps it automatically.
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                None,
                lambda: self._client.send_message(
                    chat_jid,
                    message.content,
                ),
            )

            self._last_send_time = time.monotonic()
            logger.debug("Sent WhatsApp message to %s", chat_jid_str)

        except Exception:
            logger.exception("Failed to send WhatsApp message")

    # ------------------------------------------------------------------
    # Channel protocol: request_approval
    # ------------------------------------------------------------------

    async def request_approval(
        self, description: str, details: dict[str, Any]
    ) -> bool:
        """
        Send an approval request via WhatsApp and wait for a reply.

        Parameters
        ----------
        description:
            Human-readable summary of the action requiring approval.
        details:
            Key-value pairs providing additional context.

        Returns
        -------
        bool
            ``True`` if the user replies affirmatively, ``False`` otherwise
            or on timeout.
        """
        if self._client is None:
            logger.error("Cannot request approval: WhatsApp client not connected")
            return False

        # Build the approval prompt message.
        lines = [
            "--- APPROVAL REQUIRED ---",
            "",
            description,
            "",
        ]
        if details:
            for key, value in details.items():
                lines.append(f"  {key}: {value}")
            lines.append("")
        lines.append("Reply YES to approve or NO to deny.")

        prompt_text = "\n".join(lines)

        # Determine the target JID string.
        target_jid_str: str | None = None
        if details.get("chat_jid"):
            target_jid_str = str(details["chat_jid"])
        elif details.get("sender_jid"):
            target_jid_str = str(details["sender_jid"])

        if target_jid_str is None:
            logger.error("No target JID for approval request")
            return False

        # Create a future to wait on.
        loop = asyncio.get_running_loop()
        future: asyncio.Future[bool] = loop.create_future()
        self._pending_approvals[target_jid_str] = future

        # Send the approval prompt.
        try:
            from src.gateway.router import OutboundMessage

            approval_msg = OutboundMessage(
                content=prompt_text,
                channel_id=self.channel_id,
                session_id=f"whatsapp:{target_jid_str}",
                message_type="approval",
            )
            await self.send(approval_msg)
        except Exception:
            logger.exception("Failed to send approval request via WhatsApp")
            self._pending_approvals.pop(target_jid_str, None)
            return False

        # Wait for the response with a timeout.
        try:
            result = await asyncio.wait_for(future, timeout=300)
            return result
        except asyncio.TimeoutError:
            self._pending_approvals.pop(target_jid_str, None)
            logger.warning("Approval request timed out for %s", target_jid_str)
            return False

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    async def health_check(self) -> bool:
        """Return ``True`` if the WhatsApp client is connected."""
        return self._running and self._connected and self._client is not None

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"<WhatsAppChannel running={self._running} "
            f"connected={self._connected} "
            f"session={self._session_path!r}>"
        )
