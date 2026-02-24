"""
Browser automation agent for the PA Assistant.

:class:`BrowserAgent` wraps Playwright's async API to provide web browsing
capabilities -- navigating pages, extracting content, filling forms,
clicking elements, and taking screenshots.

Approval policy:
- ``navigate``, ``get_page_content``, ``get_links``, ``search_web`` -- auto-approved (READ).
- ``click``, ``fill`` -- require WRITE approval.
- ``screenshot`` -- auto-approved (READ).
"""

from __future__ import annotations

import logging
from typing import Optional
from urllib.parse import quote_plus

from src.gateway.approval import ActionType, ApprovalGate
from src.memory.store import MemoryStore
from src.providers.base import LLMProvider, ToolCall, ToolDefinition

from .base import BaseAgent

logger = logging.getLogger(__name__)


class BrowserAgent(BaseAgent):
    """
    Agent that automates web browsing via Playwright.

    The browser is lazily initialised on first use and can be explicitly
    cleaned up via :meth:`close`.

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
    headless:
        Whether to run the browser in headless mode.
    """

    def __init__(
        self,
        provider: LLMProvider,
        memory: Optional[MemoryStore] = None,
        approval_gate: Optional[ApprovalGate] = None,
        max_steps: int = 20,
        headless: bool = True,
    ) -> None:
        super().__init__(
            provider=provider,
            memory=memory,
            approval_gate=approval_gate,
            max_steps=max_steps,
        )
        self._headless = headless
        self._playwright: Optional[object] = None
        self._browser: Optional[object] = None
        self._page: Optional[object] = None

    # ------------------------------------------------------------------
    # Lazy browser initialisation
    # ------------------------------------------------------------------

    async def _launch_browser(self) -> None:
        """
        Lazily start Playwright and launch a Chromium browser instance.

        Subsequent calls are no-ops if the browser is already running.
        """
        if self._page is not None:
            return

        try:
            from playwright.async_api import async_playwright

            self._playwright = await async_playwright().start()
            self._browser = await self._playwright.chromium.launch(  # type: ignore[union-attr]
                headless=self._headless
            )
            self._page = await self._browser.new_page()  # type: ignore[union-attr]
            logger.info(
                "Browser launched (headless=%s)", self._headless
            )
        except ImportError:
            raise RuntimeError(
                "Playwright is not installed. Run: pip install playwright && "
                "playwright install chromium"
            )

    async def close(self) -> None:
        """Shut down the browser and Playwright."""
        if self._page is not None:
            try:
                await self._page.close()  # type: ignore[union-attr]
            except Exception:
                pass
            self._page = None

        if self._browser is not None:
            try:
                await self._browser.close()  # type: ignore[union-attr]
            except Exception:
                pass
            self._browser = None

        if self._playwright is not None:
            try:
                await self._playwright.stop()  # type: ignore[union-attr]
            except Exception:
                pass
            self._playwright = None

        logger.info("Browser resources cleaned up")

    # ------------------------------------------------------------------
    # BaseAgent interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "browser"

    def get_system_prompt(self) -> str:
        return (
            "You are a web browsing assistant. You can navigate to web pages, "
            "read their content, interact with elements (click buttons, fill "
            "forms), take screenshots, and extract links.\n\n"
            "Guidelines:\n"
            "- Navigate to pages before trying to interact with them.\n"
            "- Use CSS selectors to target specific elements.\n"
            "- When searching the web, use the search_web tool which opens "
            "a search engine.\n"
            "- Summarise page content concisely rather than returning raw HTML.\n"
            "- If a page requires login, inform the user rather than attempting "
            "to enter credentials.\n"
            "- Always confirm before submitting forms or clicking buttons that "
            "may trigger irreversible actions.\n"
        )

    def get_tools(self) -> list[ToolDefinition]:
        return [
            ToolDefinition(
                name="navigate",
                description="Navigate the browser to a URL.",
                parameters={
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "The URL to navigate to.",
                        },
                    },
                    "required": ["url"],
                },
            ),
            ToolDefinition(
                name="get_page_content",
                description=(
                    "Get the text content of the current page. Returns the "
                    "visible text, stripped of HTML tags."
                ),
                parameters={
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            ),
            ToolDefinition(
                name="click",
                description=(
                    "Click an element on the current page identified by a "
                    "CSS selector."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "selector": {
                            "type": "string",
                            "description": "CSS selector for the element to click.",
                        },
                    },
                    "required": ["selector"],
                },
            ),
            ToolDefinition(
                name="fill",
                description=(
                    "Fill a form field on the current page. Identifies the "
                    "input by CSS selector and types the given value."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "selector": {
                            "type": "string",
                            "description": "CSS selector for the input element.",
                        },
                        "value": {
                            "type": "string",
                            "description": "The text value to type into the field.",
                        },
                    },
                    "required": ["selector", "value"],
                },
            ),
            ToolDefinition(
                name="screenshot",
                description="Take a screenshot of the current page and save it to a file.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": (
                                "File path where the screenshot will be saved "
                                "(e.g. 'data/screenshot.png')."
                            ),
                        },
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="get_links",
                description=(
                    "Extract all hyperlinks from the current page. Returns a "
                    "list of (text, href) pairs."
                ),
                parameters={
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            ),
            ToolDefinition(
                name="search_web",
                description=(
                    "Search the web using a search engine. Navigates to the "
                    "search results page for the given query."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query.",
                        },
                    },
                    "required": ["query"],
                },
            ),
        ]

    async def _execute_tool(self, tool_call: ToolCall) -> str:
        name = tool_call.name
        args = tool_call.arguments

        # -- Navigation / read (auto-approved) -----------------------------

        if name == "navigate":
            url = args.get("url", "")
            approved = await self._request_approval(
                ActionType.READ,
                f"Navigate to: {url}",
                details={"url": url},
            )
            if not approved:
                return "Error: Navigation was denied."
            return await self._navigate(url)

        if name == "get_page_content":
            approved = await self._request_approval(
                ActionType.READ,
                "Get current page content",
            )
            if not approved:
                return "Error: Page content read was denied."
            return await self._get_page_content()

        if name == "get_links":
            approved = await self._request_approval(
                ActionType.READ,
                "Extract links from current page",
            )
            if not approved:
                return "Error: Link extraction was denied."
            return await self._get_links()

        if name == "search_web":
            query = args.get("query", "")
            approved = await self._request_approval(
                ActionType.READ,
                f"Web search: {query}",
                details={"query": query},
            )
            if not approved:
                return "Error: Web search was denied."
            return await self._search_web(query)

        if name == "screenshot":
            path = args.get("path", "data/screenshot.png")
            approved = await self._request_approval(
                ActionType.READ,
                f"Take screenshot and save to: {path}",
                details={"path": path},
            )
            if not approved:
                return "Error: Screenshot was denied."
            return await self._screenshot(path)

        # -- Interactive actions (require WRITE approval) ------------------

        if name == "click":
            selector = args.get("selector", "")
            approved = await self._request_approval(
                ActionType.WRITE,
                f"Click element: {selector}",
                details={"selector": selector},
            )
            if not approved:
                return "Error: Click action was denied by approval gate."
            return await self._click(selector)

        if name == "fill":
            selector = args.get("selector", "")
            value = args.get("value", "")
            approved = await self._request_approval(
                ActionType.WRITE,
                f"Fill field '{selector}' with value (length={len(value)})",
                details={"selector": selector, "value_preview": value[:200]},
            )
            if not approved:
                return "Error: Fill action was denied by approval gate."
            return await self._fill(selector, value)

        return f"Error: Unknown tool '{name}'"

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    async def _navigate(self, url: str) -> str:
        """Navigate the browser to the given URL."""
        try:
            await self._launch_browser()
            response = await self._page.goto(url, wait_until="domcontentloaded", timeout=30_000)  # type: ignore[union-attr]
            status = response.status if response else "unknown"
            title = await self._page.title()  # type: ignore[union-attr]
            return f"Navigated to {url}\nStatus: {status}\nTitle: {title}"
        except Exception as exc:
            logger.exception("Navigation error: %s", url)
            return f"Error navigating to {url}: {exc}"

    async def _get_page_content(self) -> str:
        """Extract the visible text content of the current page."""
        try:
            await self._launch_browser()
            content = await self._page.inner_text("body")  # type: ignore[union-attr]
            # Truncate very long pages.
            max_chars = 15_000
            if len(content) > max_chars:
                content = content[:max_chars] + f"\n... (truncated, {len(content)} total chars)"
            url = self._page.url  # type: ignore[union-attr]
            return f"Page: {url}\n\n{content}"
        except Exception as exc:
            logger.exception("Error getting page content")
            return f"Error getting page content: {exc}"

    async def _click(self, selector: str) -> str:
        """Click an element identified by CSS selector."""
        try:
            await self._launch_browser()
            await self._page.click(selector, timeout=10_000)  # type: ignore[union-attr]
            # Wait a moment for any navigation or dynamic updates.
            await self._page.wait_for_load_state("domcontentloaded", timeout=5_000)  # type: ignore[union-attr]
            return f"Clicked element: {selector}"
        except Exception as exc:
            logger.exception("Error clicking %s", selector)
            return f"Error clicking '{selector}': {exc}"

    async def _fill(self, selector: str, value: str) -> str:
        """Fill a form field identified by CSS selector."""
        try:
            await self._launch_browser()
            await self._page.fill(selector, value, timeout=10_000)  # type: ignore[union-attr]
            return f"Filled '{selector}' with {len(value)} character(s)"
        except Exception as exc:
            logger.exception("Error filling %s", selector)
            return f"Error filling '{selector}': {exc}"

    async def _screenshot(self, path: str) -> str:
        """Take a screenshot and save it to the given path."""
        try:
            await self._launch_browser()
            from pathlib import Path as PPath
            PPath(path).parent.mkdir(parents=True, exist_ok=True)
            await self._page.screenshot(path=path, full_page=True)  # type: ignore[union-attr]
            return f"Screenshot saved to {path}"
        except Exception as exc:
            logger.exception("Error taking screenshot")
            return f"Error taking screenshot: {exc}"

    async def _get_links(self) -> str:
        """Extract all hyperlinks from the current page."""
        try:
            await self._launch_browser()
            links = await self._page.eval_on_selector_all(  # type: ignore[union-attr]
                "a[href]",
                """elements => elements.map(el => ({
                    text: el.innerText.trim().substring(0, 100),
                    href: el.href
                }))""",
            )
            if not links:
                return "No links found on the current page."

            max_links = 50
            lines = [f"Found {len(links)} link(s) on the page:"]
            for link in links[:max_links]:
                text = link.get("text", "(no text)")
                href = link.get("href", "")
                lines.append(f"  [{text}] -> {href}")

            if len(links) > max_links:
                lines.append(f"  ... and {len(links) - max_links} more (truncated)")

            return "\n".join(lines)
        except Exception as exc:
            logger.exception("Error extracting links")
            return f"Error extracting links: {exc}"

    async def _search_web(self, query: str) -> str:
        """Navigate to a search engine with the given query."""
        try:
            encoded_query = quote_plus(query)
            search_url = f"https://www.google.com/search?q={encoded_query}"
            result = await self._navigate(search_url)
            return f"Web search for '{query}':\n{result}"
        except Exception as exc:
            logger.exception("Error performing web search")
            return f"Error performing web search: {exc}"
