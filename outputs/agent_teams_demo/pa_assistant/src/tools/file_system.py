"""
Async file-system operations for agent tool use.

:class:`FileSystemTool` exposes reading, writing, listing, and searching
files.  Write operations enforce an *allowed directories* safety boundary so
that agents cannot modify files outside of the project workspace.
"""

from __future__ import annotations

import glob
import logging
import os
from pathlib import Path
from typing import Optional, Sequence

import aiofiles

from src.providers.base import ToolDefinition

logger = logging.getLogger(__name__)

# Default directories that agents are permitted to write to, relative to the
# project root.  Callers can override this via the constructor.
_DEFAULT_ALLOWED_DIRS: list[str] = [
    "data",
    "outputs",
    "workspace",
    "tmp",
]


class FileSystemTool:
    """
    Provides async file operations that agents can call via tool use.

    Parameters
    ----------
    allowed_dirs:
        List of directory paths (absolute or relative) that the agent is
        permitted to write into.  Reads and directory listings are allowed
        everywhere; only *write_file* is restricted.
    project_root:
        The root directory of the project.  Relative *allowed_dirs* entries
        are resolved against this path.
    """

    def __init__(
        self,
        allowed_dirs: Optional[Sequence[str]] = None,
        project_root: Optional[str] = None,
    ) -> None:
        self._project_root = Path(project_root or os.getcwd()).resolve()
        raw_dirs = list(allowed_dirs) if allowed_dirs else _DEFAULT_ALLOWED_DIRS
        self._allowed_dirs: list[Path] = [
            (self._project_root / d).resolve() if not Path(d).is_absolute() else Path(d).resolve()
            for d in raw_dirs
        ]

    # ------------------------------------------------------------------
    # Safety helpers
    # ------------------------------------------------------------------

    def _is_write_allowed(self, path: str) -> tuple[bool, str]:
        """
        Check whether *path* falls inside one of the allowed directories.

        Returns ``(True, "")`` if allowed, or ``(False, reason)`` otherwise.
        """
        resolved = Path(path).resolve()

        for allowed in self._allowed_dirs:
            try:
                resolved.relative_to(allowed)
                return True, ""
            except ValueError:
                continue

        return False, (
            f"Write denied: '{resolved}' is outside the allowed directories "
            f"({', '.join(str(d) for d in self._allowed_dirs)})"
        )

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    async def read_file(self, path: str) -> str:
        """
        Read and return the contents of a file.

        Parameters
        ----------
        path:
            Path to the file (absolute or relative to the project root).

        Returns
        -------
        str
            The file contents, or an error message if the file cannot be read.
        """
        resolved = Path(path)
        if not resolved.is_absolute():
            resolved = self._project_root / resolved

        try:
            async with aiofiles.open(resolved, mode="r", encoding="utf-8") as f:
                content = await f.read()
            logger.debug("Read %d chars from %s", len(content), resolved)
            return content
        except FileNotFoundError:
            return f"Error: File not found: {resolved}"
        except PermissionError:
            return f"Error: Permission denied: {resolved}"
        except Exception as exc:
            logger.exception("Unexpected error reading %s", resolved)
            return f"Error reading file: {exc}"

    async def write_file(self, path: str, content: str) -> str:
        """
        Write *content* to a file, creating parent directories as needed.

        The target path must be inside one of the allowed directories.

        Parameters
        ----------
        path:
            Destination file path.
        content:
            Text content to write.

        Returns
        -------
        str
            Success confirmation or an error message.
        """
        resolved = Path(path)
        if not resolved.is_absolute():
            resolved = self._project_root / resolved

        allowed, reason = self._is_write_allowed(str(resolved))
        if not allowed:
            logger.warning("Write blocked: %s", reason)
            return reason

        try:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            async with aiofiles.open(resolved, mode="w", encoding="utf-8") as f:
                await f.write(content)
            logger.info("Wrote %d chars to %s", len(content), resolved)
            return f"Successfully wrote {len(content)} characters to {resolved}"
        except PermissionError:
            return f"Error: Permission denied writing to {resolved}"
        except Exception as exc:
            logger.exception("Unexpected error writing %s", resolved)
            return f"Error writing file: {exc}"

    async def list_directory(self, path: str = ".") -> str:
        """
        List the contents of a directory.

        Parameters
        ----------
        path:
            Directory to list.  Defaults to the project root.

        Returns
        -------
        str
            A formatted listing of files and subdirectories.
        """
        resolved = Path(path)
        if not resolved.is_absolute():
            resolved = self._project_root / resolved

        try:
            entries: list[str] = []
            for item in sorted(resolved.iterdir()):
                prefix = "[DIR]  " if item.is_dir() else "[FILE] "
                size = ""
                if item.is_file():
                    try:
                        size = f"  ({item.stat().st_size:,} bytes)"
                    except OSError:
                        size = ""
                entries.append(f"{prefix}{item.name}{size}")

            if not entries:
                return f"Directory is empty: {resolved}"

            header = f"Contents of {resolved} ({len(entries)} items):\n"
            return header + "\n".join(entries)
        except FileNotFoundError:
            return f"Error: Directory not found: {resolved}"
        except NotADirectoryError:
            return f"Error: Not a directory: {resolved}"
        except PermissionError:
            return f"Error: Permission denied: {resolved}"
        except Exception as exc:
            logger.exception("Unexpected error listing %s", resolved)
            return f"Error listing directory: {exc}"

    async def search_files(self, directory: str, pattern: str) -> str:
        """
        Search for files matching a glob *pattern* within *directory*.

        Parameters
        ----------
        directory:
            Root directory to search from.
        pattern:
            A glob pattern (e.g. ``"**/*.py"``).

        Returns
        -------
        str
            A newline-separated list of matching file paths, or a message
            if no matches are found.
        """
        resolved = Path(directory)
        if not resolved.is_absolute():
            resolved = self._project_root / resolved

        try:
            full_pattern = str(resolved / pattern)
            matches = sorted(glob.glob(full_pattern, recursive=True))

            if not matches:
                return f"No files matching '{pattern}' found in {resolved}"

            # Cap results to prevent overwhelming the context window.
            max_results = 100
            result_lines = [
                f"Found {len(matches)} file(s) matching '{pattern}' in {resolved}:"
            ]
            for match_path in matches[:max_results]:
                result_lines.append(f"  {match_path}")

            if len(matches) > max_results:
                result_lines.append(
                    f"  ... and {len(matches) - max_results} more (truncated)"
                )

            return "\n".join(result_lines)
        except Exception as exc:
            logger.exception("Unexpected error searching %s with %s", resolved, pattern)
            return f"Error searching files: {exc}"

    # ------------------------------------------------------------------
    # Tool definitions for LLM
    # ------------------------------------------------------------------

    @staticmethod
    def get_tool_definitions() -> list[ToolDefinition]:
        """Return tool definitions suitable for LLM tool-use schemas."""
        return [
            ToolDefinition(
                name="read_file",
                description=(
                    "Read the contents of a file. Returns the full text content "
                    "of the specified file."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path to the file to read.",
                        },
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="write_file",
                description=(
                    "Write content to a file. Creates the file (and parent "
                    "directories) if they don't exist. Requires approval."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Destination file path.",
                        },
                        "content": {
                            "type": "string",
                            "description": "The text content to write.",
                        },
                    },
                    "required": ["path", "content"],
                },
            ),
            ToolDefinition(
                name="list_directory",
                description=(
                    "List the files and subdirectories inside a directory."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": (
                                "Directory path to list. Defaults to the "
                                "project root if omitted."
                            ),
                        },
                    },
                    "required": [],
                },
            ),
            ToolDefinition(
                name="search_files",
                description=(
                    "Search for files matching a glob pattern within a directory. "
                    "Supports recursive patterns like '**/*.py'."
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
                                "Glob pattern to match (e.g. '**/*.py', '*.txt')."
                            ),
                        },
                    },
                    "required": ["directory", "pattern"],
                },
            ),
        ]
