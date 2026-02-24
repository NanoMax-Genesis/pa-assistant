"""
CLI / system-administration agent for the PA Assistant.

:class:`CLIAgent` specialises in executing shell commands for system
administration, process management, and general-purpose command-line tasks.
All commands require SHELL_COMMAND approval and are subject to the safety
constraints enforced by :class:`ShellTool`.
"""

from __future__ import annotations

import logging
from typing import Optional

from src.gateway.approval import ActionType, ApprovalGate
from src.memory.store import MemoryStore
from src.providers.base import LLMProvider, ToolCall, ToolDefinition
from src.tools.shell import ShellTool

from .base import BaseAgent

logger = logging.getLogger(__name__)


class CLIAgent(BaseAgent):
    """
    Agent specialised in system administration and CLI tasks.

    All tool invocations are routed through :class:`ShellTool` and require
    SHELL_COMMAND approval.

    Parameters
    ----------
    provider:
        The LLM backend.
    memory:
        Optional persistent memory store.
    approval_gate:
        Human-in-the-loop approval gate.
    max_steps:
        Maximum tool-calling loop iterations.
    shell:
        Optional pre-configured :class:`ShellTool`.
    """

    def __init__(
        self,
        provider: LLMProvider,
        memory: Optional[MemoryStore] = None,
        approval_gate: Optional[ApprovalGate] = None,
        max_steps: int = 15,
        shell: Optional[ShellTool] = None,
    ) -> None:
        super().__init__(
            provider=provider,
            memory=memory,
            approval_gate=approval_gate,
            max_steps=max_steps,
        )
        self._shell = shell or ShellTool()

    # ------------------------------------------------------------------
    # BaseAgent interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "cli"

    def get_system_prompt(self) -> str:
        return (
            "You are a system administration and CLI assistant. Your job is "
            "to help the user with command-line tasks including:\n"
            "- Running system commands and scripts.\n"
            "- Checking system status (disk, memory, processes, network).\n"
            "- Managing files and directories via shell commands.\n"
            "- Installing and configuring software packages.\n"
            "- Debugging system issues.\n\n"
            "Guidelines:\n"
            "- Always explain what a command will do before executing it.\n"
            "- Prefer safe, read-only commands first (e.g. `ls`, `ps`, `df`) "
            "before suggesting destructive operations.\n"
            "- If a command could be destructive, warn the user.\n"
            "- Parse command output and present results in a clear, "
            "summarised format.\n"
            "- Never run commands that could compromise system security.\n"
            "- Chain simple commands when appropriate rather than writing "
            "complex one-liners.\n"
        )

    def get_tools(self) -> list[ToolDefinition]:
        return [
            ToolDefinition(
                name="execute_command",
                description=(
                    "Execute a shell command. The command is validated against "
                    "safety constraints before execution. Stdout and stderr "
                    "are captured and returned."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "The shell command to execute.",
                        },
                        "timeout": {
                            "type": "integer",
                            "description": (
                                "Maximum execution time in seconds (default: 30)."
                            ),
                        },
                    },
                    "required": ["command"],
                },
            ),
            ToolDefinition(
                name="read_output",
                description=(
                    "Execute a read-only command to inspect system state. "
                    "Intended for commands like `cat`, `head`, `tail`, `less`, "
                    "`grep`, etc. Still requires approval."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "The read-only command to execute.",
                        },
                        "timeout": {
                            "type": "integer",
                            "description": (
                                "Maximum execution time in seconds (default: 30)."
                            ),
                        },
                    },
                    "required": ["command"],
                },
            ),
            ToolDefinition(
                name="list_processes",
                description=(
                    "List running processes. Runs an appropriate `ps` or "
                    "`tasklist` command depending on the operating system."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "filter": {
                            "type": "string",
                            "description": (
                                "Optional filter string to narrow results "
                                "(e.g. process name)."
                            ),
                        },
                    },
                    "required": [],
                },
            ),
        ]

    async def _execute_tool(self, tool_call: ToolCall) -> str:
        name = tool_call.name
        args = tool_call.arguments

        if name == "execute_command":
            command = args.get("command", "")
            timeout = args.get("timeout", 30)

            approved = await self._request_approval(
                ActionType.SHELL_COMMAND,
                f"Execute command: {command}",
                details={"command": command, "timeout": timeout},
            )
            if not approved:
                return "Error: Command execution was denied by approval gate."
            return await self._shell.execute(command, timeout=timeout)

        if name == "read_output":
            command = args.get("command", "")
            timeout = args.get("timeout", 30)

            approved = await self._request_approval(
                ActionType.SHELL_COMMAND,
                f"Read output from: {command}",
                details={"command": command, "timeout": timeout},
            )
            if not approved:
                return "Error: Command execution was denied by approval gate."
            return await self._shell.execute(command, timeout=timeout)

        if name == "list_processes":
            filter_str = args.get("filter", "")

            # Build a platform-appropriate command.
            import sys
            if sys.platform == "win32":
                command = "tasklist"
                if filter_str:
                    command = f'tasklist /FI "IMAGENAME eq {filter_str}"'
            else:
                command = "ps aux"
                if filter_str:
                    command = f"ps aux | grep -i '{filter_str}' | grep -v grep"

            approved = await self._request_approval(
                ActionType.SHELL_COMMAND,
                f"List processes: {command}",
                details={"command": command, "filter": filter_str},
            )
            if not approved:
                return "Error: Process listing was denied by approval gate."
            return await self._shell.execute(command, timeout=15)

        return f"Error: Unknown tool '{name}'"
