"""
Standalone WhatsApp demo script for verifying neonize connectivity.

This script connects to WhatsApp via neonize, displays the QR code for
pairing, and echoes back any received text messages.  It has **no dependency**
on the gateway, memory, or skills subsystems — it is a first-pass
verification tool.

Usage::

    python src/channels/whatsapp_demo.py

On first run a QR code will be printed to the terminal.  Scan it with
WhatsApp on your phone (Settings > Linked Devices > Link a Device).
Subsequent runs will reuse the stored session.

Press Ctrl+C to stop.
"""

from __future__ import annotations

import logging
import signal
import sys

# ---------------------------------------------------------------------------
# Check neonize is available
# ---------------------------------------------------------------------------

try:
    from neonize.client import NewClient
    from neonize.events import (
        ConnectedEv,
        DisconnectedEv,
        LoggedOutEv,
        MessageEv,
        PairStatusEv,
        TemporaryBanEv,
        event as stop_event,
    )
    from neonize.utils import Jid2String
    from neonize.utils.enum import ReceiptType
except ImportError:
    print(
        "ERROR: neonize is not installed.\n"
        "Install with:  pip install neonize\n"
        "Note: neonize requires Go for CGo bindings.",
        file=sys.stderr,
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("whatsapp_demo")

# ---------------------------------------------------------------------------
# Session database
# ---------------------------------------------------------------------------

SESSION_DB = "data/whatsapp_demo.db"

# ---------------------------------------------------------------------------
# Client setup
# ---------------------------------------------------------------------------

client = NewClient(SESSION_DB)


@client.event(ConnectedEv)
def on_connected(_: NewClient, __: ConnectedEv) -> None:
    """Called when the connection to WhatsApp is established."""
    log.info("Connected to WhatsApp!")


@client.event(PairStatusEv)
def on_pair_status(_: NewClient, event: PairStatusEv) -> None:
    """Called once pairing completes — logs the paired phone number."""
    try:
        log.info("Paired as: %s", event.ID.User)
    except Exception:
        log.info("Pairing status received")


@client.event(DisconnectedEv)
def on_disconnected(_: NewClient, __: DisconnectedEv) -> None:
    """Called when the connection drops."""
    log.warning("Disconnected from WhatsApp")


@client.event(LoggedOutEv)
def on_logged_out(_: NewClient, event: LoggedOutEv) -> None:
    """Called when the session is logged out."""
    reason = getattr(event, "Reason", "unknown")
    log.error("Logged out (reason=%s). Delete %s and re-pair.", reason, SESSION_DB)


@client.event(TemporaryBanEv)
def on_temporary_ban(_: NewClient, event: TemporaryBanEv) -> None:
    """Called when WhatsApp issues a temporary ban."""
    code = getattr(event, "Code", "?")
    expire = getattr(event, "Expire", "?")
    log.error("Temporary ban! Code=%s  Expires=%s", code, expire)


@client.event(MessageEv)
def on_message(client: NewClient, message: MessageEv) -> None:
    """
    Echo handler — replies with the same text prefixed by 'Echo: '.

    Demonstrates:
    - Extracting text from conversation / extendedTextMessage
    - Using JID objects directly (no string conversion for send)
    - Calling mark_read() with the correct variadic + keyword API
    - Using reply_message() for quoting the original message
    """
    # Skip own messages.
    if getattr(message.Info.MessageSource, "IsFromMe", False):
        return

    # Extract text.
    text: str | None = None
    if message.Message.conversation:
        text = message.Message.conversation
    elif (
        message.Message.extendedTextMessage
        and message.Message.extendedTextMessage.text
    ):
        text = message.Message.extendedTextMessage.text

    if not text:
        return

    sender_jid = message.Info.MessageSource.Sender
    chat_jid = message.Info.MessageSource.Chat
    sender_str = Jid2String(sender_jid)

    log.info("Message from %s: %s", sender_str, text[:100])

    # Mark as read (variadic message_ids, keyword-only chat/sender/receipt).
    try:
        client.mark_read(
            message.Info.ID,
            chat=chat_jid,
            sender=sender_jid,
            receipt=ReceiptType.READ,
        )
    except Exception:
        log.debug("Failed to mark message as read")

    # Echo back by replying to the original message.
    try:
        client.reply_message(f"Echo: {text}", message)
        log.info("Replied to %s", sender_str)
    except Exception:
        log.exception("Failed to reply")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the demo bot."""
    # Ctrl+C sets the stop event so connect() returns gracefully.
    signal.signal(signal.SIGINT, lambda *_: stop_event.set())

    log.info("Starting WhatsApp demo (session=%s)", SESSION_DB)
    log.info("Scan the QR code with your phone to pair.")
    log.info("Press Ctrl+C to stop.\n")

    # connect() is blocking — it runs the Go event loop until stop_event fires.
    client.connect()

    log.info("WhatsApp demo stopped.")


if __name__ == "__main__":
    main()
