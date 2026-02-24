"""
Interactive CLI channel for the PA Assistant.

Implements the :class:`Channel` protocol so the gateway can route messages
to and from the terminal.  Uses :class:`CLIDisplay` for all visual output
and ``asyncio.get_event_loop().run_in_executor`` to read blocking input
without stalling the event loop.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from .display import CLIDisplay

if TYPE_CHECKING:
    from src.gateway.router import Gateway, InboundMessage, OutboundMessage

logger = logging.getLogger(__name__)


class CLIInterface:
    """
    Terminal-based messaging channel.

    Presents an interactive prompt, converts user input into
    :class:`InboundMessage` objects, and delegates visual output to
    :class:`CLIDisplay`.

    Attributes
    ----------
    channel_id:
        Fixed identifier (``"cli"``) used to register with the gateway.
    """

    channel_id: str = "cli"

    def __init__(self, display: CLIDisplay | None = None) -> None:
        self.display = display or CLIDisplay()
        self._running = False

    # ------------------------------------------------------------------
    # Channel protocol: send
    # ------------------------------------------------------------------

    async def send(self, message: "OutboundMessage") -> None:
        """
        Deliver an outbound message to the terminal.

        Delegates rendering to :class:`CLIDisplay`.  The ``message_type``
        field determines the display style.
        """
        if message.message_type == "error":
            self.display.show_error(message.content)
        else:
            source = None
            if message.metadata:
                source = message.metadata.get("source")
            self.display.show_response(message.content, source=source)

    # ------------------------------------------------------------------
    # Channel protocol: request_approval
    # ------------------------------------------------------------------

    async def request_approval(
        self, description: str, details: dict[str, Any]
    ) -> bool:
        """
        Present an approval prompt in the terminal and return the decision.

        Delegates to :meth:`CLIDisplay.show_approval_request`.
        """
        return await self.display.show_approval_request(description, details)

    # ------------------------------------------------------------------
    # Main input loop
    # ------------------------------------------------------------------

    async def start(self, gateway: "Gateway") -> None:
        """
        Run the interactive input loop.

        Reads user input in an executor so the event loop is not blocked,
        wraps each line in an :class:`InboundMessage`, and sends it to the
        gateway for processing.

        The loop exits gracefully on ``KeyboardInterrupt`` (Ctrl+C) or
        ``EOFError`` (Ctrl+D).

        Parameters
        ----------
        gateway:
            The :class:`Gateway` instance to route messages through.
        """
        # Import here to avoid circular dependency at module level.
        from src.gateway.router import InboundMessage

        self._running = True
        self.display.show_welcome()

        loop = asyncio.get_running_loop()

        while self._running:
            try:
                # Run the blocking input() call in a thread pool executor
                # so the asyncio event loop remains free.
                user_input: str = await loop.run_in_executor(
                    None, lambda: input("You: ")
                )
            except (KeyboardInterrupt, EOFError):
                self.display.console.print(
                    "\n[dim]Goodbye![/dim]"
                )
                self._running = False
                break

            user_input = user_input.strip()
            if not user_input:
                continue

            # Check for local exit commands.
            if user_input.lower() in ("exit", "quit", "/exit", "/quit"):
                self.display.console.print("[dim]Goodbye![/dim]")
                self._running = False
                break

            message = InboundMessage(
                content=user_input,
                channel_id=self.channel_id,
                session_id="main",
                author="user",
            )

            await gateway.ingest(message)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def stop(self) -> None:
        """Signal the input loop to exit on its next iteration."""
        self._running = False
        logger.info("CLI interface stopping")

    def __repr__(self) -> str:
        return f"<CLIInterface channel_id={self.channel_id!r} running={self._running}>"
