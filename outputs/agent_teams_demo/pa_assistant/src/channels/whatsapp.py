"""
WhatsApp messaging channel via the neonize library.

Uses neonize (Python bindings for the Whatsmeow Go library) to connect to
WhatsApp Web and send/receive messages.  Implements the
:class:`~src.gateway.router.Channel` protocol so the gateway can route
messages to and from WhatsApp seamlessly.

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

try:
    from neonize.client import NewClient
    from neonize.events import MessageEv, ConnectedEv, PairStatusEv
    from neonize.utils.enum import ReceiptType
    from neonize.proto.waE2E.WAWebProtobufsE2E_pb2 import (
        Message as WAMessage,
    )

    _NEONIZE_AVAILABLE = True
except ImportError:
    _NEONIZE_AVAILABLE = False
    logger.debug(
        "neonize is not installed. WhatsApp channel will not be available. "
        "Install with: pip install neonize"
    )

if TYPE_CHECKING:
    from src.gateway.router import Gateway, InboundMessage, OutboundMessage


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

        # Pending approval requests: mapping from JID -> asyncio.Future[bool]
        self._pending_approvals: dict[str, asyncio.Future[bool]] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self, gateway: "Gateway") -> None:
        """
        Initialise the neonize client, handle QR code pairing, and register
        the message handler.

        Parameters
        ----------
        gateway:
            The :class:`Gateway` instance to route inbound messages through.
        """
        self._gateway = gateway
        self._running = True

        logger.info("Starting WhatsApp channel (session=%s)", self._session_path)

        # Create the neonize client with a session store.
        self._client = NewClient(self._session_path)

        # Register event handlers.
        self._client.on(ConnectedEv, self._on_connected)
        self._client.on(PairStatusEv, self._on_pair_status)
        self._client.on(MessageEv, self._on_message)

        # Connect -- this blocks until disconnect, so run in executor.
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(None, self._client.connect)
        except Exception:
            logger.exception("WhatsApp client connection failed")
            self._running = False

    async def stop(self) -> None:
        """Disconnect cleanly from WhatsApp."""
        self._running = False

        if self._client is not None:
            try:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, self._client.disconnect)
            except Exception:
                logger.exception("Error disconnecting WhatsApp client")
            self._client = None

        # Cancel any pending approval futures.
        for jid, future in self._pending_approvals.items():
            if not future.done():
                future.set_result(False)
        self._pending_approvals.clear()

        logger.info("WhatsApp channel stopped")

    # ------------------------------------------------------------------
    # Internal event handlers
    # ------------------------------------------------------------------

    def _on_connected(self, client: Any, event: Any) -> None:
        """Called when the client successfully connects to WhatsApp."""
        logger.info("WhatsApp connected successfully")

    def _on_pair_status(self, client: Any, event: Any) -> None:
        """
        Called during QR code pairing.

        The QR code is printed to the terminal for the user to scan.
        """
        logger.info("WhatsApp pairing status received")
        # neonize handles QR display internally via terminal output.
        # If a custom QR handler is needed, it can be injected here.

    def _on_message(self, client: Any, event: Any) -> None:
        """
        Handle an incoming WhatsApp message.

        Normalises the message into an :class:`InboundMessage` and sends it
        to the gateway for processing.  Media messages are logged but not
        currently processed.
        """
        if not self._running or self._gateway is None:
            return

        try:
            # Extract message information from the neonize event.
            info = event.Info
            sender_jid = str(info.MessageSource.Sender)
            chat_jid = str(info.MessageSource.Chat)

            # Extract text content.
            message = event.Message
            text_content: str | None = None

            if message.conversation:
                text_content = message.conversation
            elif message.extendedTextMessage and message.extendedTextMessage.text:
                text_content = message.extendedTextMessage.text
            elif message.imageMessage:
                logger.info("Received image message from %s (not processed)", sender_jid)
                return
            elif message.videoMessage:
                logger.info("Received video message from %s (not processed)", sender_jid)
                return
            elif message.audioMessage:
                logger.info("Received audio message from %s (not processed)", sender_jid)
                return
            elif message.documentMessage:
                logger.info("Received document message from %s (not processed)", sender_jid)
                return
            elif message.stickerMessage:
                logger.info("Received sticker from %s (not processed)", sender_jid)
                return
            else:
                logger.debug("Received unsupported message type from %s", sender_jid)
                return

            if not text_content or not text_content.strip():
                return

            # Check if this is a response to a pending approval request.
            if sender_jid in self._pending_approvals:
                self._handle_approval_response(sender_jid, text_content.strip())
                return

            # Build an InboundMessage and route it through the gateway.
            from src.gateway.router import InboundMessage

            inbound = InboundMessage(
                content=text_content.strip(),
                channel_id=self.channel_id,
                session_id=f"whatsapp:{chat_jid}",
                author=sender_jid,
                metadata={
                    "sender_jid": sender_jid,
                    "chat_jid": chat_jid,
                },
            )

            # Schedule the async ingest on the running event loop.
            loop = asyncio.get_event_loop()
            asyncio.run_coroutine_threadsafe(
                self._gateway.ingest(inbound), loop
            )

            # Mark the message as read.
            try:
                client.mark_read(
                    [info.ID],
                    info.MessageSource.Chat,
                    info.MessageSource.Sender,
                    receipt_type=ReceiptType.READ,
                )
            except Exception:
                logger.debug("Failed to mark message as read")

        except Exception:
            logger.exception("Error processing incoming WhatsApp message")

    def _handle_approval_response(self, sender_jid: str, text: str) -> None:
        """Process a yes/no reply to an approval request."""
        future = self._pending_approvals.pop(sender_jid, None)
        if future is None or future.done():
            return

        normalised = text.lower().strip()
        approved = normalised in ("yes", "y", "approve", "ok", "sure", "confirmed")
        future.set_result(approved)

        logger.info(
            "Approval response from %s: %s (%s)",
            sender_jid,
            text,
            "approved" if approved else "denied",
        )

    # ------------------------------------------------------------------
    # Channel protocol: send
    # ------------------------------------------------------------------

    async def send(self, message: "OutboundMessage") -> None:
        """
        Send a text message back via WhatsApp.

        Enforces a minimum interval between sends for rate limiting.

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
            # Extract the target JID from the session_id.
            # session_id format: "whatsapp:<chat_jid>"
            chat_jid = message.session_id
            if chat_jid.startswith("whatsapp:"):
                chat_jid = chat_jid[len("whatsapp:"):]

            # Build and send the WhatsApp message via neonize.
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                None,
                lambda: self._client.send_message(
                    chat_jid,
                    WAMessage(conversation=message.content),
                ),
            )

            self._last_send_time = time.monotonic()
            logger.debug("Sent WhatsApp message to %s", chat_jid)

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

        Formats the approval prompt as a text message with the action
        description and details, then waits for the user to reply with
        "yes" or "no".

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

        # Determine the target JID.  The approval is sent to the first
        # available session, since we may not have a specific target.
        # In practice, the gateway should provide the originating session.
        target_jid: str | None = None
        if details.get("chat_jid"):
            target_jid = str(details["chat_jid"])
        elif details.get("sender_jid"):
            target_jid = str(details["sender_jid"])

        if target_jid is None:
            logger.error("No target JID for approval request")
            return False

        # Create a future to wait on.
        loop = asyncio.get_running_loop()
        future: asyncio.Future[bool] = loop.create_future()
        self._pending_approvals[target_jid] = future

        # Send the approval prompt.
        try:
            from src.gateway.router import OutboundMessage

            approval_msg = OutboundMessage(
                content=prompt_text,
                channel_id=self.channel_id,
                session_id=f"whatsapp:{target_jid}",
                message_type="approval",
            )
            await self.send(approval_msg)
        except Exception:
            logger.exception("Failed to send approval request via WhatsApp")
            self._pending_approvals.pop(target_jid, None)
            return False

        # Wait for the response with a timeout.
        try:
            result = await asyncio.wait_for(future, timeout=300)
            return result
        except asyncio.TimeoutError:
            self._pending_approvals.pop(target_jid, None)
            logger.warning("Approval request timed out for %s", target_jid)
            return False

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"<WhatsAppChannel running={self._running} "
            f"session={self._session_path!r}>"
        )
