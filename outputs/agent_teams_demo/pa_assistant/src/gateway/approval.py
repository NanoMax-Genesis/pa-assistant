"""
Human-in-the-loop approval gate for sensitive actions.

Actions are classified by category.  Read-only operations are auto-approved,
while write, execute, send, and social actions require explicit human
confirmation before they are carried out.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Action taxonomy
# ---------------------------------------------------------------------------

class ActionCategory(Enum):
    """Broad categories that determine the default approval policy."""

    READ = "read"
    WRITE = "write"
    EXECUTE = "execute"
    SEND = "send"
    SOCIAL = "social"


class ActionType(Enum):
    """Concrete action types that map to an :class:`ActionCategory`."""

    READ = "read"
    WRITE = "write"
    EXECUTE = "execute"
    SEND_MESSAGE = "send_message"
    SOCIAL_POST = "social_post"
    FILE_WRITE = "file_write"
    SHELL_COMMAND = "shell_command"


# Mapping from ActionType to its parent category.
_ACTION_CATEGORY_MAP: dict[ActionType, ActionCategory] = {
    ActionType.READ: ActionCategory.READ,
    ActionType.WRITE: ActionCategory.WRITE,
    ActionType.EXECUTE: ActionCategory.EXECUTE,
    ActionType.SEND_MESSAGE: ActionCategory.SEND,
    ActionType.SOCIAL_POST: ActionCategory.SOCIAL,
    ActionType.FILE_WRITE: ActionCategory.WRITE,
    ActionType.SHELL_COMMAND: ActionCategory.EXECUTE,
}

# Categories that are automatically approved without human intervention.
_AUTO_APPROVE_CATEGORIES: frozenset[ActionCategory] = frozenset({
    ActionCategory.READ,
})


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ApprovalRequest:
    """An individual request waiting for human approval."""

    id: str
    action_type: ActionType
    description: str
    details: dict[str, Any]
    channel_id: str
    event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    approved: Optional[bool] = None


# ---------------------------------------------------------------------------
# ApprovalGate
# ---------------------------------------------------------------------------

class ApprovalGate:
    """
    Manages human-in-the-loop approval for sensitive assistant actions.

    Read-only actions are auto-approved.  All other actions generate an
    :class:`ApprovalRequest` that is dispatched to the originating channel
    and awaited until the human responds or the timeout expires.

    Parameters
    ----------
    timeout:
        Maximum number of seconds to wait for a human response before the
        request is automatically denied.  Defaults to 300 (5 minutes).
    """

    def __init__(self, timeout: int = 300) -> None:
        self._timeout = timeout
        self._pending: dict[str, ApprovalRequest] = {}
        # Callback that channels register so the gate can push approval
        # requests to the user.  Signature:
        #   async def send_approval_request(channel_id, description, details) -> bool
        self._channel_callbacks: dict[
            str,
            Any,  # Callable[[str, dict], Awaitable[bool]]
        ] = {}

    # ------------------------------------------------------------------
    # Channel registration
    # ------------------------------------------------------------------

    def register_channel(
        self,
        channel_id: str,
        approval_callback: Any,
    ) -> None:
        """
        Register a channel-specific callback for presenting approval prompts.

        Parameters
        ----------
        channel_id:
            Identifier of the channel (e.g. ``"cli"``, ``"telegram"``).
        approval_callback:
            An async callable ``(description: str, details: dict) -> bool``
            that presents the approval prompt to the user and returns the
            decision.
        """
        self._channel_callbacks[channel_id] = approval_callback
        logger.debug("Approval callback registered for channel %s", channel_id)

    # ------------------------------------------------------------------
    # Core approval flow
    # ------------------------------------------------------------------

    async def request_approval(
        self,
        action_type: ActionType,
        description: str,
        details: dict[str, Any] | None = None,
        channel_id: str = "cli",
    ) -> bool:
        """
        Request approval for an action.

        Read actions are auto-approved.  For all other categories the request
        is forwarded to the originating channel and awaited.

        Parameters
        ----------
        action_type:
            The type of action being performed.
        description:
            Human-readable summary of what the action will do.
        details:
            Arbitrary key/value pairs providing additional context.
        channel_id:
            The channel through which the request originated (used to route
            the approval prompt back to the correct interface).

        Returns
        -------
        bool
            ``True`` if the action is approved, ``False`` otherwise.
        """
        details = details or {}
        category = _ACTION_CATEGORY_MAP.get(action_type, ActionCategory.WRITE)

        # Auto-approve safe categories.
        if category in _AUTO_APPROVE_CATEGORIES:
            logger.debug(
                "Auto-approved %s action: %s", action_type.value, description
            )
            return True

        request_id = str(uuid.uuid4())
        request = ApprovalRequest(
            id=request_id,
            action_type=action_type,
            description=description,
            details=details,
            channel_id=channel_id,
        )
        self._pending[request_id] = request

        logger.info(
            "Approval required for %s action [%s]: %s",
            action_type.value,
            request_id,
            description,
        )

        # If the originating channel has a callback, use it directly.
        callback = self._channel_callbacks.get(channel_id)
        if callback is not None:
            try:
                approved = await asyncio.wait_for(
                    callback(description, details),
                    timeout=self._timeout,
                )
                request.approved = approved
                self._pending.pop(request_id, None)
                logger.info(
                    "Approval request %s %s via channel callback",
                    request_id,
                    "approved" if approved else "denied",
                )
                return approved
            except asyncio.TimeoutError:
                request.approved = False
                self._pending.pop(request_id, None)
                logger.warning(
                    "Approval request %s timed out after %ds",
                    request_id,
                    self._timeout,
                )
                return False

        # Fallback: wait on the asyncio.Event (for programmatic approve/deny).
        try:
            await asyncio.wait_for(request.event.wait(), timeout=self._timeout)
        except asyncio.TimeoutError:
            request.approved = False
            self._pending.pop(request_id, None)
            logger.warning(
                "Approval request %s timed out after %ds",
                request_id,
                self._timeout,
            )
            return False

        approved = request.approved if request.approved is not None else False
        self._pending.pop(request_id, None)
        return approved

    # ------------------------------------------------------------------
    # External approve / deny
    # ------------------------------------------------------------------

    def approve(self, request_id: str) -> bool:
        """
        Approve a pending request by its *request_id*.

        Returns ``True`` if the request was found and approved, ``False`` if
        the request id is unknown (already resolved or expired).
        """
        request = self._pending.get(request_id)
        if request is None:
            logger.warning("Approve called for unknown request: %s", request_id)
            return False

        request.approved = True
        request.event.set()
        logger.info("Request %s approved programmatically", request_id)
        return True

    def deny(self, request_id: str) -> bool:
        """
        Deny a pending request by its *request_id*.

        Returns ``True`` if the request was found and denied, ``False`` if
        the request id is unknown.
        """
        request = self._pending.get(request_id)
        if request is None:
            logger.warning("Deny called for unknown request: %s", request_id)
            return False

        request.approved = False
        request.event.set()
        logger.info("Request %s denied programmatically", request_id)
        return True

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def pending_requests(self) -> dict[str, ApprovalRequest]:
        """Return a read-only view of currently pending approval requests."""
        return dict(self._pending)

    def __repr__(self) -> str:
        return (
            f"<ApprovalGate pending={len(self._pending)} "
            f"timeout={self._timeout}s>"
        )
