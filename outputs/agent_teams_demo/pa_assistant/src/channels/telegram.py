"""
Telegram messaging channel via python-telegram-bot.

Uses the python-telegram-bot library (v22.6+, async-first) to receive and
send messages through a Telegram bot.  Implements the
:class:`~src.gateway.router.Channel` protocol for seamless integration with
the gateway routing engine.

Features:

- Filters messages to a configurable allow-list of Telegram user IDs.
- Handles slash commands (``/start``, ``/help``, ``/skills``, ``/learn``,
  ``/memory``).
- Supports MarkdownV2 formatting with automatic message chunking for the
  4096-character Telegram limit.
- Inline keyboard approval flow for human-in-the-loop actions.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import TYPE_CHECKING, Any

from src.config import get_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Conditional telegram import
# ---------------------------------------------------------------------------

try:
    from telegram import (
        Bot,
        InlineKeyboardButton,
        InlineKeyboardMarkup,
        Update,
    )
    from telegram.ext import (
        Application,
        CallbackQueryHandler,
        CommandHandler,
        ContextTypes,
        MessageHandler,
        filters,
    )
    from telegram.constants import ParseMode

    _TELEGRAM_AVAILABLE = True
except ImportError:
    _TELEGRAM_AVAILABLE = False
    logger.debug(
        "python-telegram-bot is not installed. Telegram channel will not be "
        "available. Install with: pip install 'python-telegram-bot>=22.6'"
    )

if TYPE_CHECKING:
    from src.gateway.router import Gateway, OutboundMessage


# ---------------------------------------------------------------------------
# MarkdownV2 escape helper
# ---------------------------------------------------------------------------

# Characters that must be escaped in Telegram MarkdownV2.
_MARKDOWNV2_ESCAPE_CHARS = r"_*[]()~`>#+-=|{}.!"


def _escape_markdownv2(text: str) -> str:
    """Escape special characters for Telegram MarkdownV2 formatting."""
    return re.sub(
        r"([" + re.escape(_MARKDOWNV2_ESCAPE_CHARS) + r"])",
        r"\\\1",
        text,
    )


# Maximum message length for a single Telegram message.
_TELEGRAM_MAX_LENGTH = 4096


def _chunk_message(text: str, max_length: int = _TELEGRAM_MAX_LENGTH) -> list[str]:
    """
    Split a long message into chunks that fit within Telegram's limit.

    Tries to split on newline boundaries when possible to preserve formatting.
    """
    if len(text) <= max_length:
        return [text]

    chunks: list[str] = []
    remaining = text

    while remaining:
        if len(remaining) <= max_length:
            chunks.append(remaining)
            break

        # Try to find a newline near the limit to split cleanly.
        split_at = remaining.rfind("\n", 0, max_length)
        if split_at == -1 or split_at < max_length // 2:
            # No good newline boundary; split at the limit.
            split_at = max_length

        chunks.append(remaining[:split_at])
        remaining = remaining[split_at:].lstrip("\n")

    return chunks


class TelegramChannel:
    """
    Telegram bot messaging channel.

    Implements the :class:`~src.gateway.router.Channel` protocol:

    - :meth:`send` -- deliver an outbound message to a Telegram chat.
    - :meth:`request_approval` -- present an inline keyboard with Approve /
      Deny buttons.

    Access is restricted to user IDs listed in the ``TELEGRAM_ALLOWED_USERS``
    configuration setting.

    Parameters
    ----------
    bot_token:
        Telegram bot token from @BotFather.  If ``None``, read from settings.
    allowed_users:
        List of allowed Telegram user ID strings.  If ``None``, read from
        settings.
    """

    channel_id: str = "telegram"

    def __init__(
        self,
        bot_token: str | None = None,
        allowed_users: list[str] | None = None,
    ) -> None:
        if not _TELEGRAM_AVAILABLE:
            raise RuntimeError(
                "The python-telegram-bot library is required for Telegram "
                "integration but is not installed.  Install it with:\n\n"
                "    pip install 'python-telegram-bot>=22.6'\n"
            )

        settings = get_settings()
        self._bot_token = bot_token or settings.TELEGRAM_BOT_TOKEN
        if not self._bot_token:
            raise ValueError(
                "Telegram bot token is required.  Set TELEGRAM_BOT_TOKEN in "
                "your .env file or pass bot_token to TelegramChannel."
            )

        self._allowed_users: set[str] = set(
            allowed_users if allowed_users is not None else settings.TELEGRAM_ALLOWED_USERS
        )
        self._gateway: Gateway | None = None
        self._application: Any = None  # telegram.ext.Application
        self._running = False

        # Pending approval requests: mapping from callback_data -> Future[bool]
        self._pending_approvals: dict[str, asyncio.Future[bool]] = {}
        self._approval_counter = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self, gateway: "Gateway") -> None:
        """
        Create the Telegram Application, register handlers, and start polling.

        Parameters
        ----------
        gateway:
            The :class:`Gateway` instance to route inbound messages through.
        """
        self._gateway = gateway
        self._running = True

        logger.info("Starting Telegram channel")

        # Build the Application.
        builder = Application.builder().token(self._bot_token)
        self._application = builder.build()

        # Register command handlers.
        self._application.add_handler(
            CommandHandler("start", self._handle_command)
        )
        self._application.add_handler(
            CommandHandler("help", self._handle_command)
        )
        self._application.add_handler(
            CommandHandler("skills", self._handle_command)
        )
        self._application.add_handler(
            CommandHandler("learn", self._handle_command)
        )
        self._application.add_handler(
            CommandHandler("memory", self._handle_command)
        )

        # Register callback query handler for approval buttons.
        self._application.add_handler(
            CallbackQueryHandler(self._handle_approval_callback)
        )

        # Register a general message handler for text messages.
        self._application.add_handler(
            MessageHandler(
                filters.TEXT & ~filters.COMMAND,
                self._handle_message,
            )
        )

        # Initialize and start polling.
        await self._application.initialize()
        await self._application.start()
        await self._application.updater.start_polling(
            drop_pending_updates=True,
        )

        logger.info("Telegram channel started (polling)")

    async def stop(self) -> None:
        """Stop the Telegram application gracefully."""
        self._running = False

        if self._application is not None:
            try:
                if self._application.updater and self._application.updater.running:
                    await self._application.updater.stop()
                await self._application.stop()
                await self._application.shutdown()
            except Exception:
                logger.exception("Error stopping Telegram application")
            self._application = None

        # Cancel pending approvals.
        for key, future in self._pending_approvals.items():
            if not future.done():
                future.set_result(False)
        self._pending_approvals.clear()

        logger.info("Telegram channel stopped")

    # ------------------------------------------------------------------
    # User filtering
    # ------------------------------------------------------------------

    def _is_allowed_user(self, user_id: int | str) -> bool:
        """Check whether a Telegram user ID is in the allow list."""
        if not self._allowed_users:
            # If no allow list is configured, permit all users.
            return True
        return str(user_id) in self._allowed_users

    # ------------------------------------------------------------------
    # Message handler
    # ------------------------------------------------------------------

    async def _handle_message(
        self,
        update: Any,  # telegram.Update
        context: Any,  # telegram.ext.ContextTypes.DEFAULT_TYPE
    ) -> None:
        """
        Handle an incoming text message from Telegram.

        Checks the allow list, normalises the message into an
        :class:`InboundMessage`, and routes it through the gateway.
        """
        if update.effective_message is None or update.effective_user is None:
            return

        user_id = update.effective_user.id
        if not self._is_allowed_user(user_id):
            logger.warning(
                "Blocked message from unauthorised Telegram user: %s", user_id
            )
            await update.effective_message.reply_text(
                "Sorry, you are not authorised to use this bot."
            )
            return

        text = update.effective_message.text
        if not text or not text.strip():
            return

        if self._gateway is None:
            logger.error("Gateway not set; cannot process Telegram message")
            return

        from src.gateway.router import InboundMessage

        chat_id = update.effective_chat.id if update.effective_chat else user_id
        inbound = InboundMessage(
            content=text.strip(),
            channel_id=self.channel_id,
            session_id=f"telegram:{chat_id}",
            author=str(user_id),
            metadata={
                "telegram_user_id": user_id,
                "telegram_chat_id": chat_id,
                "username": update.effective_user.username or "",
                "first_name": update.effective_user.first_name or "",
            },
        )

        await self._gateway.ingest(inbound)

    # ------------------------------------------------------------------
    # Command handler
    # ------------------------------------------------------------------

    async def _handle_command(
        self,
        update: Any,  # telegram.Update
        context: Any,  # telegram.ext.ContextTypes.DEFAULT_TYPE
    ) -> None:
        """
        Handle slash commands: /start, /help, /skills, /learn, /memory.

        These are forwarded to the gateway as regular messages prefixed with
        ``/`` so the gateway's command handling logic takes care of them.
        """
        if update.effective_message is None or update.effective_user is None:
            return

        user_id = update.effective_user.id
        if not self._is_allowed_user(user_id):
            await update.effective_message.reply_text(
                "Sorry, you are not authorised to use this bot."
            )
            return

        text = update.effective_message.text
        if not text:
            return

        # /start gets a friendly welcome instead of routing through gateway.
        command = text.split()[0].lower()
        if command == "/start":
            welcome = (
                "Hello! I'm PA Assistant, the AI personal assistant for "
                "Prompt Advisers.\n\n"
                "You can chat with me naturally, or use these commands:\n"
                "/help - Show available commands\n"
                "/skills - List registered skills\n"
                "/memory <query> - Search my memory\n"
                "/learn <category> <key> = <value> - Teach me something new"
            )
            await update.effective_message.reply_text(welcome)
            return

        if self._gateway is None:
            logger.error("Gateway not set; cannot process Telegram command")
            return

        # Forward the command to the gateway for unified handling.
        from src.gateway.router import InboundMessage

        chat_id = update.effective_chat.id if update.effective_chat else user_id
        inbound = InboundMessage(
            content=text.strip(),
            channel_id=self.channel_id,
            session_id=f"telegram:{chat_id}",
            author=str(user_id),
            metadata={
                "telegram_user_id": user_id,
                "telegram_chat_id": chat_id,
            },
        )

        await self._gateway.ingest(inbound)

    # ------------------------------------------------------------------
    # Channel protocol: send
    # ------------------------------------------------------------------

    async def send(self, message: "OutboundMessage") -> None:
        """
        Send a text message to a Telegram chat with MarkdownV2 formatting.

        Long messages are automatically chunked into multiple sends to stay
        within Telegram's 4096-character limit.

        Parameters
        ----------
        message:
            The outbound message to deliver.
        """
        if self._application is None:
            logger.error("Cannot send: Telegram application is not running")
            return

        # Extract chat_id from session_id (format: "telegram:<chat_id>").
        chat_id_str = message.session_id
        if chat_id_str.startswith("telegram:"):
            chat_id_str = chat_id_str[len("telegram:"):]

        try:
            chat_id = int(chat_id_str)
        except ValueError:
            logger.error("Invalid Telegram chat_id: %s", chat_id_str)
            return

        bot: Bot = self._application.bot
        content = message.content

        # Try sending with MarkdownV2 first; fall back to plain text.
        chunks = _chunk_message(content)

        for chunk in chunks:
            try:
                # Attempt MarkdownV2 formatted send.
                await bot.send_message(
                    chat_id=chat_id,
                    text=chunk,
                    parse_mode=ParseMode.MARKDOWN_V2,
                )
            except Exception:
                # MarkdownV2 can be fussy -- fall back to plain text.
                try:
                    await bot.send_message(
                        chat_id=chat_id,
                        text=chunk,
                    )
                except Exception:
                    logger.exception(
                        "Failed to send Telegram message to chat %s", chat_id
                    )

    # ------------------------------------------------------------------
    # Channel protocol: request_approval
    # ------------------------------------------------------------------

    async def request_approval(
        self, description: str, details: dict[str, Any]
    ) -> bool:
        """
        Present an inline keyboard with Approve / Deny buttons and wait
        for the user's decision.

        Parameters
        ----------
        description:
            Human-readable summary of the action requiring approval.
        details:
            Key-value pairs providing additional context.

        Returns
        -------
        bool
            ``True`` if approved, ``False`` if denied or timed out.
        """
        if self._application is None:
            logger.error("Cannot request approval: Telegram not running")
            return False

        # Determine the target chat_id from details or fall back.
        chat_id: int | None = None
        if details.get("telegram_chat_id"):
            chat_id = int(details["telegram_chat_id"])

        if chat_id is None:
            logger.error("No chat_id available for approval request")
            return False

        # Generate unique callback data keys.
        self._approval_counter += 1
        approve_key = f"approve_{self._approval_counter}"
        deny_key = f"deny_{self._approval_counter}"

        # Create the future to wait on.
        loop = asyncio.get_running_loop()
        future: asyncio.Future[bool] = loop.create_future()
        self._pending_approvals[approve_key] = future
        self._pending_approvals[deny_key] = future

        # Build the approval message text.
        lines = ["APPROVAL REQUIRED", "", description, ""]
        if details:
            for key, value in details.items():
                if key.startswith("telegram_"):
                    continue  # Skip internal metadata.
                lines.append(f"  {key}: {value}")
            lines.append("")

        text = "\n".join(lines)

        # Build inline keyboard.
        keyboard = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("Approve", callback_data=approve_key),
                    InlineKeyboardButton("Deny", callback_data=deny_key),
                ]
            ]
        )

        bot: Bot = self._application.bot
        try:
            await bot.send_message(
                chat_id=chat_id,
                text=text,
                reply_markup=keyboard,
            )
        except Exception:
            logger.exception("Failed to send approval request via Telegram")
            self._pending_approvals.pop(approve_key, None)
            self._pending_approvals.pop(deny_key, None)
            return False

        # Wait for the callback with a timeout.
        try:
            result = await asyncio.wait_for(future, timeout=300)
            return result
        except asyncio.TimeoutError:
            self._pending_approvals.pop(approve_key, None)
            self._pending_approvals.pop(deny_key, None)
            logger.warning("Approval request timed out for chat %s", chat_id)
            return False

    # ------------------------------------------------------------------
    # Approval callback handler
    # ------------------------------------------------------------------

    async def _handle_approval_callback(
        self,
        update: Any,  # telegram.Update
        context: Any,  # telegram.ext.ContextTypes.DEFAULT_TYPE
    ) -> None:
        """
        Process inline keyboard button presses for approval requests.

        Resolves the pending future based on whether the user pressed
        Approve or Deny.
        """
        query = update.callback_query
        if query is None:
            return

        await query.answer()

        callback_data = query.data
        if callback_data is None:
            return

        future = self._pending_approvals.pop(callback_data, None)

        if future is None or future.done():
            await query.edit_message_text(
                text="This approval request has already been handled or expired."
            )
            return

        # Determine approval based on callback_data prefix.
        approved = callback_data.startswith("approve_")

        # Clean up the paired key.
        if approved:
            paired_key = callback_data.replace("approve_", "deny_")
        else:
            paired_key = callback_data.replace("deny_", "approve_")
        self._pending_approvals.pop(paired_key, None)

        # Resolve the future.
        future.set_result(approved)

        # Update the message to reflect the decision.
        status = "APPROVED" if approved else "DENIED"
        try:
            original_text = query.message.text if query.message else ""
            await query.edit_message_text(
                text=f"{original_text}\n\n--- {status} ---"
            )
        except Exception:
            logger.debug("Could not edit approval message")

        logger.info(
            "Telegram approval callback: %s -> %s",
            callback_data,
            status,
        )

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"<TelegramChannel running={self._running} "
            f"allowed_users={len(self._allowed_users)}>"
        )
