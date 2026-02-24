"""
Async subprocess execution with safety constraints.

:class:`ShellTool` runs shell commands via :func:`asyncio.create_subprocess_shell`,
captures stdout/stderr, and enforces timeouts.  Before execution, each command
is checked against a configurable list of dangerous patterns to prevent
accidental damage.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Optional, Sequence

from src.providers.base import ToolDefinition

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default dangerous patterns
# ---------------------------------------------------------------------------

_DEFAULT_DANGEROUS_PATTERNS: list[str] = [
    r"\brm\s+(-\w*\s+)*-rf\s+/\s*$",  # rm -rf /
    r"\brm\s+(-\w*\s+)*-rf\s+/\*",     # rm -rf /*
    r"\brm\s+(-\w*\s+)*-rf\s+~",       # rm -rf ~
    r"\bsudo\b",                         # any sudo usage
    r"\bsu\s+-?\s*$",                    # su with no user (root)
    r"\bsu\s+root\b",                   # su root
    r"\bmkfs\b",                         # filesystem creation
    r"\bformat\b",                       # format command
    r"\bdd\s+",                          # dd (raw disk operations)
    r">\s*/dev/sd[a-z]",                # writing to disk devices
    r">\s*/dev/nvme",                   # writing to NVMe devices
    r"\bchmod\s+(-\w+\s+)*777\s+/",    # chmod 777 on root
    r"\bchown\s+.*\s+/\s*$",           # chown on root
    r"\bshutdown\b",                     # shutdown
    r"\breboot\b",                       # reboot
    r"\binit\s+[06]\b",                 # init 0/6 (shutdown/reboot)
    r":\(\)\s*\{\s*:\|\:\s*&\s*\}\s*;", # fork bomb
    r"\bwget\b.*\|\s*sh",              # piped remote execution
    r"\bcurl\b.*\|\s*sh",              # piped remote execution
    r"\bcurl\b.*\|\s*bash",            # piped remote execution
    r"\breg\s+delete\b",                # Windows registry delete
    r"\bdiskpart\b",                     # Windows disk partitioning
]


class ShellTool:
    """
    Async subprocess execution with safety constraints.

    Parameters
    ----------
    dangerous_patterns:
        Additional regex patterns to block.  These are appended to the
        built-in default list.
    default_timeout:
        Default timeout in seconds for command execution.
    working_directory:
        Working directory for subprocess execution.  Defaults to the
        current directory.
    """

    def __init__(
        self,
        dangerous_patterns: Optional[Sequence[str]] = None,
        default_timeout: int = 30,
        working_directory: Optional[str] = None,
    ) -> None:
        self._default_timeout = default_timeout
        self._working_directory = working_directory

        # Merge built-in and user-supplied patterns.
        all_patterns = list(_DEFAULT_DANGEROUS_PATTERNS)
        if dangerous_patterns:
            all_patterns.extend(dangerous_patterns)

        self._dangerous_patterns: list[re.Pattern[str]] = [
            re.compile(p, re.IGNORECASE) for p in all_patterns
        ]

    # ------------------------------------------------------------------
    # Safety check
    # ------------------------------------------------------------------

    def is_safe(self, command: str) -> tuple[bool, str]:
        """
        Check whether *command* matches any dangerous pattern.

        Parameters
        ----------
        command:
            The shell command string to validate.

        Returns
        -------
        tuple[bool, str]
            ``(True, "")`` if the command appears safe, or
            ``(False, reason)`` describing which pattern matched.
        """
        stripped = command.strip()

        if not stripped:
            return False, "Empty command"

        for pattern in self._dangerous_patterns:
            if pattern.search(stripped):
                return False, (
                    f"Command blocked by safety filter: pattern '{pattern.pattern}' "
                    f"matched in '{stripped}'"
                )

        return True, ""

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    async def execute(self, command: str, timeout: Optional[int] = None) -> str:
        """
        Execute a shell command asynchronously with timeout enforcement.

        The command is first validated against dangerous patterns.  If it
        passes, it is run via :func:`asyncio.create_subprocess_shell` with
        captured stdout and stderr.

        Parameters
        ----------
        command:
            The shell command to execute.
        timeout:
            Maximum execution time in seconds.  Defaults to the instance
            default (30s).

        Returns
        -------
        str
            A formatted string containing the exit code, stdout, and stderr.
        """
        safe, reason = self.is_safe(command)
        if not safe:
            logger.warning("Blocked unsafe command: %s -- %s", command, reason)
            return f"Error: {reason}"

        effective_timeout = timeout if timeout is not None else self._default_timeout

        logger.info(
            "Executing command (timeout=%ds): %s", effective_timeout, command
        )

        try:
            process = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self._working_directory,
            )

            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    process.communicate(), timeout=effective_timeout
                )
            except asyncio.TimeoutError:
                # Kill the process on timeout.
                try:
                    process.kill()
                    await process.wait()
                except ProcessLookupError:
                    pass
                logger.warning(
                    "Command timed out after %ds: %s", effective_timeout, command
                )
                return (
                    f"Error: Command timed out after {effective_timeout} seconds.\n"
                    f"Command: {command}"
                )

            stdout = stdout_bytes.decode("utf-8", errors="replace").strip()
            stderr = stderr_bytes.decode("utf-8", errors="replace").strip()
            exit_code = process.returncode

            # Build a structured result.
            parts: list[str] = [f"Exit code: {exit_code}"]

            if stdout:
                # Truncate very long output to avoid flooding the context.
                max_output = 10_000
                display_stdout = stdout
                if len(stdout) > max_output:
                    display_stdout = (
                        stdout[:max_output]
                        + f"\n... (truncated, {len(stdout)} total chars)"
                    )
                parts.append(f"Stdout:\n{display_stdout}")

            if stderr:
                max_output = 5_000
                display_stderr = stderr
                if len(stderr) > max_output:
                    display_stderr = (
                        stderr[:max_output]
                        + f"\n... (truncated, {len(stderr)} total chars)"
                    )
                parts.append(f"Stderr:\n{display_stderr}")

            if not stdout and not stderr:
                parts.append("(no output)")

            result = "\n\n".join(parts)
            logger.debug(
                "Command completed (exit=%d, stdout=%d bytes, stderr=%d bytes)",
                exit_code,
                len(stdout),
                len(stderr),
            )
            return result

        except FileNotFoundError:
            return f"Error: Shell not found. Cannot execute: {command}"
        except Exception as exc:
            logger.exception("Unexpected error executing command: %s", command)
            return f"Error executing command: {exc}"

    # ------------------------------------------------------------------
    # Tool definitions for LLM
    # ------------------------------------------------------------------

    @staticmethod
    def get_tool_definitions() -> list[ToolDefinition]:
        """Return tool definitions suitable for LLM tool-use schemas."""
        return [
            ToolDefinition(
                name="execute_shell",
                description=(
                    "Execute a shell command and return its output. "
                    "Dangerous commands (rm -rf /, sudo, format, etc.) are "
                    "blocked. Commands have a configurable timeout. "
                    "Requires approval before execution."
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
                                "Maximum execution time in seconds. "
                                "Defaults to 30."
                            ),
                        },
                    },
                    "required": ["command"],
                },
            ),
        ]
