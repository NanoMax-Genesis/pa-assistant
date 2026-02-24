"""
Coding agent for the PA Assistant.

:class:`CodingAgent` specialises in reading, writing, and analysing code.
It combines :class:`FileSystemTool` for file operations and
:class:`ShellTool` for running build commands, tests, and other CLI tools.

Approval policy:
- ``read_file``, ``search_files``, ``list_directory`` -- auto-approved (READ).
- ``write_file`` -- requires FILE_WRITE approval.
- ``execute_shell`` -- requires SHELL_COMMAND approval.
"""

from __future__ import annotations

import json
import logging
from typing import Optional

from src.gateway.approval import ActionType, ApprovalGate
from src.memory.store import MemoryStore
from src.providers.base import LLMProvider, ToolCall, ToolDefinition
from src.tools.file_system import FileSystemTool
from src.tools.shell import ShellTool

from .base import BaseAgent

logger = logging.getLogger(__name__)


class CodingAgent(BaseAgent):
    """
    Agent specialised in software development tasks.

    Capabilities include reading and writing source files, running shell
    commands (builds, tests, linters), and searching codebases.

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
    file_system:
        Optional pre-configured :class:`FileSystemTool`.  One is created
        with defaults if not supplied.
    shell:
        Optional pre-configured :class:`ShellTool`.  One is created with
        defaults if not supplied.
    """

    def __init__(
        self,
        provider: LLMProvider,
        memory: Optional[MemoryStore] = None,
        approval_gate: Optional[ApprovalGate] = None,
        max_steps: int = 15,
        file_system: Optional[FileSystemTool] = None,
        shell: Optional[ShellTool] = None,
    ) -> None:
        super().__init__(
            provider=provider,
            memory=memory,
            approval_gate=approval_gate,
            max_steps=max_steps,
        )
        self._fs = file_system or FileSystemTool()
        self._shell = shell or ShellTool()

    # ------------------------------------------------------------------
    # BaseAgent interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "coding"

    def get_system_prompt(self) -> str:
        return (
            "You are a senior software engineer assistant. Your job is to help "
            "the user with coding tasks including:\n"
            "- Reading, analysing, and understanding existing code.\n"
            "- Writing new code or modifying existing files.\n"
            "- Running shell commands for builds, tests, linting, and "
            "general development workflows.\n"
            "- Searching codebases for patterns, definitions, and usage.\n\n"
            "Guidelines:\n"
            "- Always read existing files before modifying them so you "
            "understand the current state.\n"
            "- Write clean, well-documented code that follows the project's "
            "existing conventions.\n"
            "- Run tests after making changes to verify correctness.\n"
            "- Explain your reasoning and any trade-offs when proposing "
            "changes.\n"
            "- If a task is ambiguous, ask for clarification rather than "
            "guessing.\n"
            "- Prefer small, incremental changes over large rewrites.\n"
        )

    def get_tools(self) -> list[ToolDefinition]:
        tools: list[ToolDefinition] = []
        tools.extend(FileSystemTool.get_tool_definitions())
        tools.extend(ShellTool.get_tool_definitions())

        # Add a code-search convenience tool that wraps search_files with
        # a coding-oriented description.
        tools.append(
            ToolDefinition(
                name="search_code",
                description=(
                    "Search for code files matching a pattern in a directory. "
                    "Useful for finding definitions, imports, or references. "
                    "Supports recursive glob patterns like '**/*.py'."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "directory": {
                            "type": "string",
                            "description": "Root directory to search from.",
                        },
                        "pattern": {
                            "type": "string",
                            "description": (
                                "Glob pattern to match (e.g. '**/*.py')."
                            ),
                        },
                    },
                    "required": ["directory", "pattern"],
                },
            )
        )
        return tools

    async def _execute_tool(self, tool_call: ToolCall) -> str:
        name = tool_call.name
        args = tool_call.arguments

        # -- Read operations (auto-approved via ActionType.READ) -----------

        if name == "read_file":
            approved = await self._request_approval(
                ActionType.READ,
                f"Read file: {args.get('path', '?')}",
                details=args,
            )
            if not approved:
                return "Error: Read operation was denied."
            return await self._fs.read_file(args["path"])

        if name in ("search_files", "search_code"):
            approved = await self._request_approval(
                ActionType.READ,
                f"Search files: {args.get('pattern', '?')} in {args.get('directory', '.')}",
                details=args,
            )
            if not approved:
                return "Error: Search operation was denied."
            return await self._fs.search_files(
                args.get("directory", "."),
                args.get("pattern", "*"),
            )

        if name == "list_directory":
            approved = await self._request_approval(
                ActionType.READ,
                f"List directory: {args.get('path', '.')}",
                details=args,
            )
            if not approved:
                return "Error: List operation was denied."
            return await self._fs.list_directory(args.get("path", "."))

        # -- Write operations (require FILE_WRITE approval) ----------------

        if name == "write_file":
            path = args.get("path", "?")
            content = args.get("content", "")
            approved = await self._request_approval(
                ActionType.FILE_WRITE,
                f"Write file: {path} ({len(content)} chars)",
                details={"path": path, "content_preview": content[:500]},
            )
            if not approved:
                return "Error: File write was denied by approval gate."
            return await self._fs.write_file(path, content)

        # -- Shell execution (requires SHELL_COMMAND approval) -------------

        if name == "execute_shell":
            command = args.get("command", "")
            timeout = args.get("timeout", 30)
            approved = await self._request_approval(
                ActionType.SHELL_COMMAND,
                f"Execute shell command: {command}",
                details={"command": command, "timeout": timeout},
            )
            if not approved:
                return "Error: Shell command was denied by approval gate."
            return await self._shell.execute(command, timeout=timeout)

        return f"Error: Unknown tool '{name}'"
