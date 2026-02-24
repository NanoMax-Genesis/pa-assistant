"""
Swarm coordinator agent for the PA Assistant.

:class:`SwarmCoordinator` orchestrates multiple specialised sub-agents to
handle complex, multi-faceted tasks.  It decomposes requests into sub-tasks,
delegates them to the appropriate agent, tracks progress, and synthesises
the collected results into a coherent final response.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from src.gateway.approval import ActionType, ApprovalGate
from src.memory.store import MemoryStore
from src.providers.base import LLMProvider, ToolCall, ToolDefinition

from .base import BaseAgent

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sub-task tracking
# ---------------------------------------------------------------------------

class SubTaskStatus(Enum):
    """Status of a delegated sub-task."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class SubTask:
    """A task delegated to a sub-agent."""

    id: str
    agent_name: str
    task: str
    status: SubTaskStatus = SubTaskStatus.PENDING
    result: Optional[str] = None
    error: Optional[str] = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    completed_at: Optional[str] = None


class SwarmCoordinator(BaseAgent):
    """
    Meta-agent that coordinates multiple specialised sub-agents.

    The coordinator can delegate tasks to any registered sub-agent, monitor
    their progress, and combine their outputs into a unified response.

    Parameters
    ----------
    provider:
        The LLM backend.
    agents:
        A mapping of agent name to agent instance.  The coordinator can
        delegate tasks to any of these agents.
    memory:
        Optional persistent memory store.
    approval_gate:
        Human-in-the-loop approval gate.
    max_steps:
        Maximum tool-calling loop iterations for the coordinator itself.
    """

    def __init__(
        self,
        provider: LLMProvider,
        agents: Optional[dict[str, BaseAgent]] = None,
        memory: Optional[MemoryStore] = None,
        approval_gate: Optional[ApprovalGate] = None,
        max_steps: int = 20,
    ) -> None:
        super().__init__(
            provider=provider,
            memory=memory,
            approval_gate=approval_gate,
            max_steps=max_steps,
        )
        self._agents: dict[str, BaseAgent] = agents or {}
        self._subtasks: dict[str, SubTask] = {}

    # ------------------------------------------------------------------
    # Agent registration
    # ------------------------------------------------------------------

    def register_agent(self, agent: BaseAgent) -> None:
        """Register a sub-agent by its name."""
        self._agents[agent.name] = agent
        logger.info("Swarm registered agent: %s", agent.name)

    def unregister_agent(self, name: str) -> None:
        """Remove a sub-agent from the registry."""
        self._agents.pop(name, None)
        logger.info("Swarm unregistered agent: %s", name)

    @property
    def available_agents(self) -> list[str]:
        """Return the names of all registered sub-agents."""
        return list(self._agents.keys())

    # ------------------------------------------------------------------
    # BaseAgent interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "swarm"

    def get_system_prompt(self) -> str:
        agent_descriptions = "\n".join(
            f"- **{name}**: {agent.__class__.__doc__.strip().split(chr(10))[0] if agent.__class__.__doc__ else 'Specialised agent'}"
            for name, agent in self._agents.items()
        )

        return (
            "You are a swarm coordinator that manages multiple specialised "
            "agents to accomplish complex tasks. You break down requests into "
            "sub-tasks and delegate them to the most appropriate agent.\n\n"
            f"Available agents:\n{agent_descriptions}\n\n"
            "Guidelines:\n"
            "- Analyse the user's request and identify which agent(s) are "
            "needed.\n"
            "- Delegate specific, actionable tasks to agents -- not vague "
            "instructions.\n"
            "- Monitor task progress and handle failures gracefully.\n"
            "- Synthesise results from multiple agents into a coherent "
            "response.\n"
            "- For simple tasks that only need one agent, delegate directly "
            "rather than over-engineering.\n"
            "- If no suitable agent is available, explain what capabilities "
            "are missing.\n"
        )

    def get_tools(self) -> list[ToolDefinition]:
        agent_names = list(self._agents.keys())

        return [
            ToolDefinition(
                name="delegate_to_agent",
                description=(
                    "Delegate a task to a specialised agent. The agent will "
                    "process the task and return a result. Returns a task_id "
                    "that can be used to check status or retrieve results."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "agent_name": {
                            "type": "string",
                            "enum": agent_names if agent_names else ["none_available"],
                            "description": "The name of the agent to delegate to.",
                        },
                        "task": {
                            "type": "string",
                            "description": (
                                "A clear, specific description of the task "
                                "for the agent to perform."
                            ),
                        },
                    },
                    "required": ["agent_name", "task"],
                },
            ),
            ToolDefinition(
                name="check_agent_status",
                description=(
                    "Check the status of a previously delegated task. Returns "
                    "the current status (pending, running, completed, failed) "
                    "and the result if available."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "task_id": {
                            "type": "string",
                            "description": "The task_id returned by delegate_to_agent.",
                        },
                    },
                    "required": ["task_id"],
                },
            ),
            ToolDefinition(
                name="synthesize_results",
                description=(
                    "Combine the results from multiple completed tasks into "
                    "a unified summary. Provide the task_ids of all tasks "
                    "whose results should be synthesised."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "task_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of task_ids to synthesise.",
                        },
                    },
                    "required": ["task_ids"],
                },
            ),
            ToolDefinition(
                name="list_agents",
                description=(
                    "List all available agents and their capabilities."
                ),
                parameters={
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            ),
        ]

    async def _execute_tool(self, tool_call: ToolCall) -> str:
        name = tool_call.name
        args = tool_call.arguments

        if name == "delegate_to_agent":
            agent_name = args.get("agent_name", "")
            task = args.get("task", "")
            return await self._delegate_to_agent(agent_name, task)

        if name == "check_agent_status":
            task_id = args.get("task_id", "")
            return self._check_agent_status(task_id)

        if name == "synthesize_results":
            task_ids = args.get("task_ids", [])
            return self._synthesize_results(task_ids)

        if name == "list_agents":
            return self._list_agents()

        return f"Error: Unknown tool '{name}'"

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    async def _delegate_to_agent(self, agent_name: str, task: str) -> str:
        """
        Delegate a task to the named agent, execute it, and store the result.
        """
        # Validate agent exists.
        agent = self._agents.get(agent_name)
        if agent is None:
            available = ", ".join(sorted(self._agents.keys())) or "none"
            return (
                f"Error: Agent '{agent_name}' is not registered. "
                f"Available agents: {available}"
            )

        # Create a subtask record.
        task_id = str(uuid.uuid4())[:8]
        subtask = SubTask(
            id=task_id,
            agent_name=agent_name,
            task=task,
        )
        self._subtasks[task_id] = subtask

        logger.info(
            "[swarm] Delegating to '%s' (task_id=%s): %s",
            agent_name,
            task_id,
            task[:100],
        )

        subtask.status = SubTaskStatus.RUNNING

        try:
            # Actually run the target agent.
            result = await agent.run(
                message=task,
                session_id=f"swarm_{task_id}",
            )
            subtask.status = SubTaskStatus.COMPLETED
            subtask.result = result
            subtask.completed_at = datetime.now(timezone.utc).isoformat()

            logger.info(
                "[swarm] Task %s completed by '%s' (%d chars)",
                task_id,
                agent_name,
                len(result),
            )

            # Return a summary -- the full result is stored for synthesis.
            preview = result[:500]
            if len(result) > 500:
                preview += "... (truncated)"

            return (
                f"Task {task_id} completed by {agent_name}.\n"
                f"Result preview:\n{preview}"
            )

        except Exception as exc:
            subtask.status = SubTaskStatus.FAILED
            subtask.error = str(exc)
            subtask.completed_at = datetime.now(timezone.utc).isoformat()

            logger.exception(
                "[swarm] Task %s failed in agent '%s'", task_id, agent_name
            )
            return (
                f"Task {task_id} failed in agent '{agent_name}': {exc}"
            )

    def _check_agent_status(self, task_id: str) -> str:
        """Return the current status and result of a subtask."""
        subtask = self._subtasks.get(task_id)
        if subtask is None:
            return f"Error: No task found with id '{task_id}'"

        lines = [
            f"Task ID: {subtask.id}",
            f"Agent: {subtask.agent_name}",
            f"Status: {subtask.status.value}",
            f"Created: {subtask.created_at}",
        ]

        if subtask.completed_at:
            lines.append(f"Completed: {subtask.completed_at}")

        if subtask.status == SubTaskStatus.COMPLETED and subtask.result:
            preview = subtask.result[:1000]
            if len(subtask.result) > 1000:
                preview += "... (truncated)"
            lines.append(f"Result:\n{preview}")

        if subtask.status == SubTaskStatus.FAILED and subtask.error:
            lines.append(f"Error: {subtask.error}")

        return "\n".join(lines)

    def _synthesize_results(self, task_ids: list[str]) -> str:
        """Combine results from multiple completed subtasks."""
        if not task_ids:
            return "Error: No task_ids provided for synthesis."

        sections: list[str] = []
        missing: list[str] = []
        incomplete: list[str] = []

        for task_id in task_ids:
            subtask = self._subtasks.get(task_id)
            if subtask is None:
                missing.append(task_id)
                continue

            if subtask.status != SubTaskStatus.COMPLETED:
                incomplete.append(
                    f"{task_id} (status: {subtask.status.value})"
                )
                continue

            sections.append(
                f"--- Result from {subtask.agent_name} "
                f"(task {subtask.id}) ---\n"
                f"Task: {subtask.task}\n\n"
                f"{subtask.result or '(no result)'}"
            )

        output_parts: list[str] = []

        if missing:
            output_parts.append(
                f"Warning: Task IDs not found: {', '.join(missing)}"
            )

        if incomplete:
            output_parts.append(
                f"Warning: Incomplete tasks: {', '.join(incomplete)}"
            )

        if sections:
            output_parts.append(
                f"Synthesised results from {len(sections)} task(s):\n\n"
                + "\n\n".join(sections)
            )
        else:
            output_parts.append("No completed task results to synthesise.")

        return "\n\n".join(output_parts)

    def _list_agents(self) -> str:
        """Return a formatted list of available agents."""
        if not self._agents:
            return "No agents are currently registered with the swarm."

        lines = [f"Available agents ({len(self._agents)}):"]
        for name, agent in sorted(self._agents.items()):
            doc = (
                agent.__class__.__doc__.strip().split("\n")[0]
                if agent.__class__.__doc__
                else "No description"
            )
            lines.append(f"  - {name}: {doc}")

        # Also show active subtasks.
        active = [
            st for st in self._subtasks.values()
            if st.status in (SubTaskStatus.PENDING, SubTaskStatus.RUNNING)
        ]
        if active:
            lines.append(f"\nActive tasks ({len(active)}):")
            for st in active:
                lines.append(
                    f"  - {st.id}: {st.agent_name} -- {st.status.value} "
                    f"-- {st.task[:80]}"
                )

        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"<SwarmCoordinator agents={list(self._agents.keys())} "
            f"subtasks={len(self._subtasks)}>"
        )
