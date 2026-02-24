"""
Rich-powered terminal display for the PA Assistant CLI.

All visual output -- banners, panels, tables, spinners, markdown rendering --
is handled here so that the rest of the CLI layer can stay focused on
interaction logic.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Generator

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

logger = logging.getLogger(__name__)

# Singleton console instance shared across the display module.
_console = Console()


class CLIDisplay:
    """
    Rich-based terminal renderer for the PA Assistant.

    All output methods are synchronous because Rich writes directly to the
    terminal and does not need an event loop.
    """

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or _console

    # ------------------------------------------------------------------
    # Welcome banner
    # ------------------------------------------------------------------

    def show_welcome(self) -> None:
        """Display the startup banner with basic usage information."""
        banner = Text.assemble(
            ("PA Assistant", "bold cyan"),
            " - ",
            ("Prompt Advisers AI", "italic bright_white"),
        )
        info_lines = (
            "[dim]Type a message to chat, or use a command:[/dim]\n"
            "  [bold]/help[/bold]    - Show available commands\n"
            "  [bold]/skills[/bold]  - List registered skills\n"
            "  [bold]/memory[/bold]  - Search long-term memory\n"
            "  [bold]/learn[/bold]   - Teach a new fact\n"
            "  [bold]/agents[/bold]  - Show agent info\n"
            "\n"
            "[dim]Press Ctrl+C or Ctrl+D to exit.[/dim]"
        )
        panel = Panel(
            info_lines,
            title=banner,
            border_style="cyan",
            padding=(1, 2),
        )
        self.console.print()
        self.console.print(panel)
        self.console.print()

    # ------------------------------------------------------------------
    # Response display
    # ------------------------------------------------------------------

    def show_response(self, content: str, source: str | None = None) -> None:
        """
        Render an assistant response inside a styled panel.

        Parameters
        ----------
        content:
            The response text (may contain Markdown).
        source:
            Optional label indicating the origin (e.g. ``"llm"``, skill name).
        """
        title = "PA Assistant"
        if source:
            title += f" [{source}]"

        rendered = Markdown(content)
        panel = Panel(
            rendered,
            title=title,
            title_align="left",
            border_style="green",
            padding=(1, 2),
        )
        self.console.print(panel)
        self.console.print()

    # ------------------------------------------------------------------
    # Error display
    # ------------------------------------------------------------------

    def show_error(self, message: str) -> None:
        """Display an error message in a red panel."""
        panel = Panel(
            Text(message, style="bold red"),
            title="Error",
            title_align="left",
            border_style="red",
            padding=(1, 2),
        )
        self.console.print(panel)
        self.console.print()

    # ------------------------------------------------------------------
    # Approval prompt
    # ------------------------------------------------------------------

    async def show_approval_request(
        self, description: str, details: dict[str, Any]
    ) -> bool:
        """
        Present an approval request and wait for the user's decision.

        Parameters
        ----------
        description:
            Human-readable summary of the action requiring approval.
        details:
            Supplementary key-value information about the action.

        Returns
        -------
        bool
            ``True`` if the user approves, ``False`` otherwise.
        """
        self.console.print()
        detail_lines: list[str] = []
        for key, value in details.items():
            detail_lines.append(f"  [bold]{key}:[/bold] {value}")
        detail_text = "\n".join(detail_lines) if detail_lines else "  (no additional details)"

        panel_content = (
            f"[bold yellow]{description}[/bold yellow]\n\n"
            f"{detail_text}"
        )
        panel = Panel(
            panel_content,
            title="Approval Required",
            title_align="left",
            border_style="yellow",
            padding=(1, 2),
        )
        self.console.print(panel)

        while True:
            try:
                answer = self.console.input("[bold yellow]Approve? (y/n): [/bold yellow]").strip().lower()
            except (EOFError, KeyboardInterrupt):
                self.console.print("[dim]Denied (interrupted).[/dim]")
                return False

            if answer in ("y", "yes"):
                self.console.print("[green]Approved.[/green]")
                self.console.print()
                return True
            if answer in ("n", "no"):
                self.console.print("[red]Denied.[/red]")
                self.console.print()
                return False
            self.console.print("[dim]Please enter 'y' or 'n'.[/dim]")

    # ------------------------------------------------------------------
    # Thinking spinner
    # ------------------------------------------------------------------

    @contextmanager
    def show_thinking(self, message: str = "Thinking...") -> Generator[Live, None, None]:
        """
        Context manager that displays a spinner while processing.

        Usage::

            with display.show_thinking("Researching..."):
                result = await some_long_operation()
        """
        spinner = Spinner("dots", text=Text(f" {message}", style="cyan"))
        with Live(spinner, console=self.console, refresh_per_second=10) as live:
            yield live

    # ------------------------------------------------------------------
    # Skill result
    # ------------------------------------------------------------------

    def show_skill_result(self, skill_name: str, result: str) -> None:
        """Display the output of a skill execution in a styled panel."""
        rendered = Markdown(result)
        panel = Panel(
            rendered,
            title=f"Skill: {skill_name}",
            title_align="left",
            border_style="magenta",
            padding=(1, 2),
        )
        self.console.print(panel)
        self.console.print()

    # ------------------------------------------------------------------
    # Agent activity
    # ------------------------------------------------------------------

    def show_agent_activity(
        self, agent_name: str, step: str, details: str = ""
    ) -> None:
        """Show a brief line indicating agent progress."""
        label = Text.assemble(
            ("[Agent] ", "bold blue"),
            (agent_name, "bold"),
            (" > ", "dim"),
            (step, "italic"),
        )
        self.console.print(label)
        if details:
            self.console.print(f"  [dim]{details}[/dim]")

    # ------------------------------------------------------------------
    # Help table
    # ------------------------------------------------------------------

    def show_help(self) -> None:
        """Render a table of available commands."""
        table = Table(
            title="Available Commands",
            border_style="cyan",
            show_header=True,
            header_style="bold cyan",
        )
        table.add_column("Command", style="bold")
        table.add_column("Description")

        commands = [
            ("/help", "Show this help message"),
            ("/learn <category> <key> = <value>", "Teach the assistant a new fact"),
            ("/memory <query>", "Search long-term memory"),
            ("/skills", "List all registered skills"),
            ("/agents", "Show agent system status"),
        ]
        for cmd, desc in commands:
            table.add_row(cmd, desc)

        self.console.print()
        self.console.print(table)
        self.console.print()

    # ------------------------------------------------------------------
    # Skills table
    # ------------------------------------------------------------------

    def show_skills(self, skills_list: list[dict[str, str]]) -> None:
        """
        Render a table of registered skills.

        Parameters
        ----------
        skills_list:
            A list of dicts, each with at least ``"name"`` and
            ``"description"`` keys.
        """
        table = Table(
            title="Registered Skills",
            border_style="magenta",
            show_header=True,
            header_style="bold magenta",
        )
        table.add_column("Skill", style="bold")
        table.add_column("Description")

        for skill in skills_list:
            table.add_row(
                skill.get("name", "unknown"),
                skill.get("description", ""),
            )

        self.console.print()
        self.console.print(table)
        self.console.print()

    # ------------------------------------------------------------------
    # Memory results
    # ------------------------------------------------------------------

    def show_memory_results(self, results: list[dict[str, Any]]) -> None:
        """
        Render memory search results as a table.

        Parameters
        ----------
        results:
            Fact dicts returned by :meth:`LongTermMemory.search`.
        """
        if not results:
            self.console.print("[dim]No memories found.[/dim]")
            self.console.print()
            return

        table = Table(
            title="Memory Search Results",
            border_style="blue",
            show_header=True,
            header_style="bold blue",
        )
        table.add_column("Category", style="cyan")
        table.add_column("Key", style="bold")
        table.add_column("Value")
        table.add_column("Source", style="dim")

        for fact in results:
            table.add_row(
                fact.get("category", ""),
                fact.get("key", ""),
                fact.get("value", ""),
                fact.get("source", ""),
            )

        self.console.print()
        self.console.print(table)
        self.console.print()

    # ------------------------------------------------------------------
    # Markdown rendering
    # ------------------------------------------------------------------

    def format_markdown(self, text: str) -> None:
        """Render a Markdown string directly to the terminal."""
        self.console.print(Markdown(text))
