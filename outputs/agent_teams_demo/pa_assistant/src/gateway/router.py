"""
Central message gateway and routing engine.

The :class:`Gateway` is the single entry-point for every inbound message
regardless of channel (CLI, Telegram, WhatsApp, etc.).  It maintains a
processing queue, dispatches messages to the skill registry or agent manager,
and routes responses back to the originating channel.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable

from src.config import get_settings
from src.memory import ContextBuilder, LongTermMemory, MemoryStore, ShortTermMemory
from src.providers import LLMMessage, LLMProvider, LLMResponse

from .approval import ActionType, ApprovalGate

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Message types
# ---------------------------------------------------------------------------

@dataclass
class InboundMessage:
    """A message arriving from any channel."""

    content: str
    channel_id: str
    session_id: str = "main"
    metadata: dict[str, Any] | None = None
    author: str | None = None


@dataclass
class OutboundMessage:
    """A message to be sent back through a channel."""

    content: str
    channel_id: str
    session_id: str = "main"
    metadata: dict[str, Any] | None = None
    message_type: str = "text"


# ---------------------------------------------------------------------------
# Channel protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class Channel(Protocol):
    """Interface that every messaging channel must implement."""

    channel_id: str

    async def send(self, message: OutboundMessage) -> None:
        """Deliver an outbound message to the end-user."""
        ...

    async def request_approval(
        self, description: str, details: dict[str, Any]
    ) -> bool:
        """Present an approval prompt and return the user's decision."""
        ...


# ---------------------------------------------------------------------------
# Skill registry protocol (forward reference -- avoids circular imports)
# ---------------------------------------------------------------------------

@runtime_checkable
class SkillRegistry(Protocol):
    """Minimal interface the Gateway expects from the skill subsystem."""

    async def classify(
        self, message: str, session_id: str
    ) -> tuple[Optional[str], float]:
        """Return ``(skill_name, confidence)`` for the message."""
        ...

    async def execute(
        self, skill_name: str, message: str, session_id: str, context: dict[str, Any]
    ) -> str:
        """Execute a skill and return the response text."""
        ...

    def list_skills(self) -> list[dict[str, str]]:
        """Return metadata about all registered skills."""
        ...


# ---------------------------------------------------------------------------
# Agent manager protocol (forward reference)
# ---------------------------------------------------------------------------

@runtime_checkable
class AgentManager(Protocol):
    """Minimal interface the Gateway expects from the agent subsystem."""

    async def handle(
        self, message: str, session_id: str, context: dict[str, Any]
    ) -> str:
        """Process a message through the agent pipeline and return a response."""
        ...


# ---------------------------------------------------------------------------
# Gateway
# ---------------------------------------------------------------------------

class Gateway:
    """
    Central message hub for the PA Assistant.

    Responsibilities:

    * Accept inbound messages from any registered channel.
    * Persist messages in both short-term and long-term memory.
    * Route messages to the appropriate handler (slash command, matched skill,
      or general agent pipeline).
    * Deliver outbound responses back through the originating channel.

    Parameters
    ----------
    provider:
        The LLM backend to use for completions.
    memory:
        Persistent SQLite memory store.
    short_term:
        In-memory conversation buffer.
    long_term:
        Fact-oriented long-term memory.
    context_builder:
        Assembles system prompts from memory layers.
    skill_registry:
        Optional skill matching and execution subsystem.
    agent_manager:
        Optional agent pipeline for general-purpose queries.
    approval_gate:
        Human-in-the-loop approval gate.
    """

    def __init__(
        self,
        provider: LLMProvider,
        memory: MemoryStore,
        short_term: ShortTermMemory,
        long_term: LongTermMemory,
        context_builder: ContextBuilder,
        skill_registry: SkillRegistry | None = None,
        agent_manager: AgentManager | None = None,
        approval_gate: ApprovalGate | None = None,
    ) -> None:
        self.provider = provider
        self.memory = memory
        self.short_term = short_term
        self.long_term = long_term
        self.context_builder = context_builder
        self.skill_registry = skill_registry
        self.agent_manager = agent_manager
        self.approval_gate = approval_gate or ApprovalGate(
            timeout=get_settings().APPROVAL_TIMEOUT
        )

        self.channels: dict[str, Channel] = {}
        self._queue: asyncio.Queue[InboundMessage] = asyncio.Queue()
        self._running = False
        self._process_task: asyncio.Task[None] | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Begin the asynchronous message processing loop."""
        if self._running:
            logger.warning("Gateway is already running")
            return

        self._running = True
        self._process_task = asyncio.create_task(self._processing_loop())
        logger.info("Gateway started")

    async def stop(self) -> None:
        """Gracefully shut down the processing loop."""
        if not self._running:
            return

        self._running = False

        # Drain remaining items so the loop exits cleanly.
        if self._process_task is not None:
            self._process_task.cancel()
            try:
                await self._process_task
            except asyncio.CancelledError:
                pass
            self._process_task = None

        logger.info("Gateway stopped")

    # ------------------------------------------------------------------
    # Channel management
    # ------------------------------------------------------------------

    def register_channel(self, channel_id: str, channel: Channel) -> None:
        """
        Register a messaging channel.

        Also wires the channel's approval callback into the
        :class:`ApprovalGate` so that approval prompts are routed correctly.
        """
        self.channels[channel_id] = channel

        # Register the channel's approval handler with the gate.
        self.approval_gate.register_channel(
            channel_id, channel.request_approval
        )

        logger.info("Channel registered: %s", channel_id)

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    async def ingest(self, message: InboundMessage) -> None:
        """Place an inbound message onto the processing queue."""
        await self._queue.put(message)
        logger.debug(
            "Ingested message from channel=%s session=%s",
            message.channel_id,
            message.session_id,
        )

    # ------------------------------------------------------------------
    # Processing loop
    # ------------------------------------------------------------------

    async def _processing_loop(self) -> None:
        """Continuously dequeue and process messages until stopped."""
        logger.debug("Processing loop started")
        while self._running:
            try:
                message = await asyncio.wait_for(
                    self._queue.get(), timeout=1.0
                )
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

            try:
                response = await self._process(message)
                if response is not None:
                    await self._send_response(response)
            except Exception:
                logger.exception(
                    "Error processing message from channel=%s",
                    message.channel_id,
                )
                error_response = OutboundMessage(
                    content="I ran into an error processing your request. Please try again.",
                    channel_id=message.channel_id,
                    session_id=message.session_id,
                    message_type="error",
                )
                await self._send_response(error_response)

        logger.debug("Processing loop exited")

    async def _process(self, message: InboundMessage) -> OutboundMessage | None:
        """
        Main message processing pipeline.

        1. Save the inbound message to memory.
        2. Check for slash commands.
        3. Classify intent via the skill registry.
        4. If a skill matches with high confidence, execute it.
        5. Otherwise, route to the agent manager for general handling.
        6. Return the outbound response.
        """
        # Step 1: Save to memory.
        await self.memory.save_message(
            session_id=message.session_id,
            role="user",
            content=message.content,
            metadata={"channel_id": message.channel_id, "author": message.author},
        )
        self.short_term.add(message.session_id, "user", message.content)

        content = message.content.strip()

        # Step 2: Check for slash commands.
        if content.startswith("/"):
            parts = content.split(maxsplit=1)
            command = parts[0].lower()
            args = parts[1] if len(parts) > 1 else ""
            cmd_response = await self._handle_command(message, command, args)
            if cmd_response is not None:
                return cmd_response

        # Step 3: Classify via skill registry.
        if self.skill_registry is not None:
            skill_name, confidence = await self.skill_registry.classify(
                content, message.session_id
            )

            # Step 4: Execute skill if confidence is high enough.
            if skill_name is not None and confidence > 0.7:
                logger.info(
                    "Skill matched: %s (confidence=%.2f)", skill_name, confidence
                )
                context = await self._build_context(message)
                result = await self.skill_registry.execute(
                    skill_name, content, message.session_id, context
                )
                return await self._create_response(message, result, source=skill_name)

        # Step 5: Route to agent manager for general handling.
        return await self._handle_with_agent(message)

    # ------------------------------------------------------------------
    # Command handling
    # ------------------------------------------------------------------

    _COMMANDS = frozenset({"/learn", "/memory", "/help", "/skills", "/agents"})

    async def _handle_command(
        self, message: InboundMessage, command: str, args: str
    ) -> OutboundMessage | None:
        """
        Handle built-in slash commands.

        Returns an :class:`OutboundMessage` if the command is recognised,
        or ``None`` to let processing continue.
        """
        if command not in self._COMMANDS:
            return None

        if command == "/help":
            help_text = (
                "**Available Commands**\n\n"
                "| Command | Description |\n"
                "|---------|-------------|\n"
                "| `/help` | Show this help message |\n"
                "| `/learn <category> <key> = <value>` | Teach me a new fact |\n"
                "| `/memory <query>` | Search my memory |\n"
                "| `/skills` | List available skills |\n"
                "| `/agents` | Show active agents |\n"
            )
            return OutboundMessage(
                content=help_text,
                channel_id=message.channel_id,
                session_id=message.session_id,
            )

        if command == "/learn":
            return await self._cmd_learn(message, args)

        if command == "/memory":
            return await self._cmd_memory(message, args)

        if command == "/skills":
            return await self._cmd_skills(message)

        if command == "/agents":
            return await self._cmd_agents(message)

        return None

    async def _cmd_learn(
        self, message: InboundMessage, args: str
    ) -> OutboundMessage:
        """Handle ``/learn <category> <key> = <value>``."""
        # Expected format: "category key = value"
        if "=" not in args:
            return OutboundMessage(
                content="Usage: `/learn <category> <key> = <value>`\n\nExample: `/learn business company_name = Prompt Advisers`",
                channel_id=message.channel_id,
                session_id=message.session_id,
            )

        left, value = args.split("=", 1)
        parts = left.strip().split(maxsplit=1)
        if len(parts) < 2:
            return OutboundMessage(
                content="Usage: `/learn <category> <key> = <value>`",
                channel_id=message.channel_id,
                session_id=message.session_id,
            )

        category, key = parts[0].strip(), parts[1].strip()
        value = value.strip()

        await self.long_term.learn(key=key, value=value, category=category)
        return OutboundMessage(
            content=f"Learned: [{category}] **{key}** = {value}",
            channel_id=message.channel_id,
            session_id=message.session_id,
        )

    async def _cmd_memory(
        self, message: InboundMessage, args: str
    ) -> OutboundMessage:
        """Handle ``/memory <query>``."""
        query = args.strip()
        if not query:
            return OutboundMessage(
                content="Usage: `/memory <search query>`",
                channel_id=message.channel_id,
                session_id=message.session_id,
            )

        results = await self.long_term.search(query, limit=10)
        if not results:
            return OutboundMessage(
                content=f"No memories found for: *{query}*",
                channel_id=message.channel_id,
                session_id=message.session_id,
            )

        lines = [f"**Memory search results for:** *{query}*\n"]
        for fact in results:
            cat = fact.get("category", "")
            key = fact.get("key", "")
            val = fact.get("value", "")
            lines.append(f"- [{cat}] **{key}**: {val}")

        return OutboundMessage(
            content="\n".join(lines),
            channel_id=message.channel_id,
            session_id=message.session_id,
        )

    async def _cmd_skills(self, message: InboundMessage) -> OutboundMessage:
        """Handle ``/skills``."""
        if self.skill_registry is None:
            return OutboundMessage(
                content="No skill registry is configured.",
                channel_id=message.channel_id,
                session_id=message.session_id,
            )

        skills = self.skill_registry.list_skills()
        if not skills:
            return OutboundMessage(
                content="No skills are currently registered.",
                channel_id=message.channel_id,
                session_id=message.session_id,
            )

        lines = ["**Registered Skills**\n"]
        lines.append("| Skill | Description |")
        lines.append("|-------|-------------|")
        for skill in skills:
            name = skill.get("name", "unknown")
            desc = skill.get("description", "")
            lines.append(f"| {name} | {desc} |")

        return OutboundMessage(
            content="\n".join(lines),
            channel_id=message.channel_id,
            session_id=message.session_id,
        )

    async def _cmd_agents(self, message: InboundMessage) -> OutboundMessage:
        """Handle ``/agents``."""
        content = (
            "Agent system is available."
            if self.agent_manager is not None
            else "No agent manager is configured."
        )
        return OutboundMessage(
            content=content,
            channel_id=message.channel_id,
            session_id=message.session_id,
        )

    # ------------------------------------------------------------------
    # Agent fallback
    # ------------------------------------------------------------------

    async def _handle_with_agent(
        self, message: InboundMessage
    ) -> OutboundMessage:
        """
        Route a message through the agent manager, or fall back to a
        direct LLM call if no agent manager is configured.
        """
        context = await self._build_context(message)

        if self.agent_manager is not None:
            result = await self.agent_manager.handle(
                message.content, message.session_id, context
            )
            return await self._create_response(message, result, source="agent")

        # Direct LLM fallback.
        system_prompt = await self.context_builder.build(
            session_id=message.session_id,
            user_message=message.content,
        )
        recent = self.short_term.get_recent(message.session_id, count=20)
        response: LLMResponse = await self.provider.complete(
            messages=recent,
            system=system_prompt,
        )
        return await self._create_response(message, response.content, source="llm")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _build_context(self, message: InboundMessage) -> dict[str, Any]:
        """Build a context dict that skills and agents can use."""
        return {
            "session_id": message.session_id,
            "channel_id": message.channel_id,
            "author": message.author,
            "provider": self.provider,
            "memory": self.memory,
            "short_term": self.short_term,
            "long_term": self.long_term,
            "context_builder": self.context_builder,
            "approval_gate": self.approval_gate,
        }

    async def _create_response(
        self,
        message: InboundMessage,
        content: str,
        source: str | None = None,
    ) -> OutboundMessage:
        """Wrap a response string as an OutboundMessage and persist it."""
        await self.memory.save_message(
            session_id=message.session_id,
            role="assistant",
            content=content,
            metadata={"source": source, "channel_id": message.channel_id},
        )
        self.short_term.add(message.session_id, "assistant", content)

        return OutboundMessage(
            content=content,
            channel_id=message.channel_id,
            session_id=message.session_id,
            metadata={"source": source},
        )

    async def _send_response(self, response: OutboundMessage) -> None:
        """Deliver an outbound message to its target channel."""
        channel = self.channels.get(response.channel_id)
        if channel is None:
            logger.error(
                "No channel registered for id=%s; dropping response",
                response.channel_id,
            )
            return

        try:
            await channel.send(response)
        except Exception:
            logger.exception(
                "Failed to send response via channel %s", response.channel_id
            )

    def __repr__(self) -> str:
        return (
            f"<Gateway channels={list(self.channels.keys())} "
            f"running={self._running} "
            f"queue_size={self._queue.qsize()}>"
        )
