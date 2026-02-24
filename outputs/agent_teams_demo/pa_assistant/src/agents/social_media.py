"""
Social media agent for the PA Assistant.

:class:`SocialMediaAgent` provides a unified interface across all major
platforms -- Twitter/X, LinkedIn, Instagram, and Facebook.  It can read
feeds, draft platform-specific posts, publish content (via browser
automation), and fetch analytics.

Approval policy:
- ``read_feed``, ``get_analytics`` -- auto-approved (READ).
- ``draft_post`` -- auto-approved (composing only, no side-effects).
- ``publish_post`` -- requires SOCIAL_POST approval.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from src.gateway.approval import ActionType, ApprovalGate
from src.memory.store import MemoryStore
from src.providers.base import LLMProvider, ToolCall, ToolDefinition

from .base import BaseAgent

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Platform configuration
# ---------------------------------------------------------------------------

_SUPPORTED_PLATFORMS = frozenset({"twitter", "linkedin", "instagram", "facebook"})

_PLATFORM_URLS: dict[str, str] = {
    "twitter": "https://x.com",
    "linkedin": "https://www.linkedin.com",
    "instagram": "https://www.instagram.com",
    "facebook": "https://www.facebook.com",
}

_PLATFORM_CHAR_LIMITS: dict[str, int] = {
    "twitter": 280,
    "linkedin": 3_000,
    "instagram": 2_200,
    "facebook": 63_206,
}

_PLATFORM_FORMATTING_TIPS: dict[str, str] = {
    "twitter": (
        "Keep it concise (max 280 chars). Use hashtags sparingly (2-3 max). "
        "Mention relevant accounts with @. Thread longer content."
    ),
    "linkedin": (
        "Professional tone. Use line breaks for readability. Start with a "
        "hook. Include 3-5 relevant hashtags at the end. Emoji usage is "
        "acceptable but moderate."
    ),
    "instagram": (
        "Visual-first platform. Caption should complement the image/video. "
        "Use up to 30 hashtags (mix of popular and niche). Include a "
        "call-to-action. Use line breaks and emojis for readability."
    ),
    "facebook": (
        "Conversational tone. Longer posts are okay. Ask questions to drive "
        "engagement. Include a link or call-to-action. Minimal hashtags (1-2)."
    ),
}


class SocialMediaAgent(BaseAgent):
    """
    Agent that manages social media across Twitter/X, LinkedIn, Instagram,
    and Facebook.

    Uses a :class:`BrowserAgent` internally for publishing and web
    automation tasks.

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
    browser_agent:
        Optional :class:`BrowserAgent` for web automation.  If not provided,
        publishing actions will return instructions instead of automating.
    """

    def __init__(
        self,
        provider: LLMProvider,
        memory: Optional[MemoryStore] = None,
        approval_gate: Optional[ApprovalGate] = None,
        max_steps: int = 15,
        browser_agent: Optional[Any] = None,
    ) -> None:
        super().__init__(
            provider=provider,
            memory=memory,
            approval_gate=approval_gate,
            max_steps=max_steps,
        )
        self._browser_agent = browser_agent
        self._drafts: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # BaseAgent interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "social_media"

    def get_system_prompt(self) -> str:
        return (
            "You are a social media management assistant. You help create, "
            "schedule, and publish content across multiple platforms.\n\n"
            "Supported platforms: Twitter/X, LinkedIn, Instagram, Facebook.\n\n"
            "Guidelines:\n"
            "- Tailor content to each platform's audience and format.\n"
            "- Respect character limits (Twitter: 280, LinkedIn: 3000, "
            "Instagram: 2200, Facebook: 63206).\n"
            "- Use appropriate hashtags and mentions for each platform.\n"
            "- Draft content first and confirm before publishing.\n"
            "- When reading feeds, summarise the most relevant/recent posts.\n"
            "- For analytics, present data in a clear, actionable format.\n"
            "- Never store or ask for passwords -- use browser sessions.\n"
        )

    def get_tools(self) -> list[ToolDefinition]:
        platform_enum = list(_SUPPORTED_PLATFORMS)

        return [
            ToolDefinition(
                name="read_feed",
                description=(
                    "Read the latest posts from a social media feed. Returns "
                    "a summary of recent content on the specified platform."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "platform": {
                            "type": "string",
                            "enum": platform_enum,
                            "description": "The social media platform.",
                        },
                        "count": {
                            "type": "integer",
                            "description": (
                                "Number of recent posts to retrieve (default: 10)."
                            ),
                        },
                    },
                    "required": ["platform"],
                },
            ),
            ToolDefinition(
                name="draft_post",
                description=(
                    "Draft a post formatted for a specific platform. Applies "
                    "platform-specific formatting rules and character limits. "
                    "Does not publish -- returns the formatted draft."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "platform": {
                            "type": "string",
                            "enum": platform_enum,
                            "description": "Target platform for the post.",
                        },
                        "content": {
                            "type": "string",
                            "description": "The post content to format.",
                        },
                        "hashtags": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional list of hashtags to include.",
                        },
                    },
                    "required": ["platform", "content"],
                },
            ),
            ToolDefinition(
                name="publish_post",
                description=(
                    "Publish a post to a social media platform. Requires "
                    "approval. Uses browser automation to post content."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "platform": {
                            "type": "string",
                            "enum": platform_enum,
                            "description": "Target platform for publishing.",
                        },
                        "content": {
                            "type": "string",
                            "description": "The content to publish.",
                        },
                    },
                    "required": ["platform", "content"],
                },
            ),
            ToolDefinition(
                name="get_analytics",
                description=(
                    "Retrieve analytics / engagement metrics for a social "
                    "media platform. Returns follower counts, post reach, "
                    "engagement rates, etc."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "platform": {
                            "type": "string",
                            "enum": platform_enum,
                            "description": "The platform to get analytics for.",
                        },
                        "period": {
                            "type": "string",
                            "description": (
                                "Time period for analytics (e.g. '7d', '30d', "
                                "'90d'). Defaults to '7d'."
                            ),
                        },
                    },
                    "required": ["platform"],
                },
            ),
        ]

    async def _execute_tool(self, tool_call: ToolCall) -> str:
        name = tool_call.name
        args = tool_call.arguments

        # Validate platform early.
        platform = args.get("platform", "")
        if platform and platform not in _SUPPORTED_PLATFORMS:
            return (
                f"Error: Unsupported platform '{platform}'. "
                f"Supported: {', '.join(sorted(_SUPPORTED_PLATFORMS))}"
            )

        # -- Read operations (auto-approved) -------------------------------

        if name == "read_feed":
            count = args.get("count", 10)
            approved = await self._request_approval(
                ActionType.READ,
                f"Read {platform} feed ({count} posts)",
                details={"platform": platform, "count": count},
            )
            if not approved:
                return "Error: Feed read was denied."
            return await self._read_feed(platform, count)

        if name == "get_analytics":
            period = args.get("period", "7d")
            approved = await self._request_approval(
                ActionType.READ,
                f"Get {platform} analytics for period {period}",
                details={"platform": platform, "period": period},
            )
            if not approved:
                return "Error: Analytics read was denied."
            return await self._get_analytics(platform, period)

        # -- Draft (auto-approved, no side effects) ------------------------

        if name == "draft_post":
            content = args.get("content", "")
            hashtags = args.get("hashtags", [])
            return self._draft_post(platform, content, hashtags)

        # -- Publish (requires SOCIAL_POST approval) -----------------------

        if name == "publish_post":
            content = args.get("content", "")
            approved = await self._request_approval(
                ActionType.SOCIAL_POST,
                f"Publish to {platform}: {content[:100]}...",
                details={"platform": platform, "content": content},
            )
            if not approved:
                return "Error: Post publication was denied by approval gate."
            return await self._publish_post(platform, content)

        return f"Error: Unknown tool '{name}'"

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    async def _read_feed(self, platform: str, count: int) -> str:
        """
        Read the latest posts from a platform feed.

        If a browser agent is available, navigates to the platform to scrape
        content.  Otherwise, returns guidance on how to check the feed manually.
        """
        if self._browser_agent is not None:
            try:
                url = _PLATFORM_URLS.get(platform, "")
                result = await self._browser_agent.run(
                    f"Navigate to {url} and extract the {count} most recent "
                    f"posts from the feed. Summarise each post with its author, "
                    f"content preview, and engagement metrics if visible.",
                    session_id=f"social_{platform}_feed",
                )
                return f"Feed from {platform}:\n{result}"
            except Exception as exc:
                logger.exception("Error reading %s feed via browser", platform)
                return f"Error reading {platform} feed: {exc}"

        return (
            f"Browser automation is not configured. To read your {platform} "
            f"feed, visit: {_PLATFORM_URLS.get(platform, 'N/A')}\n\n"
            f"Tip: Configure a BrowserAgent to enable automated feed reading."
        )

    def _draft_post(
        self,
        platform: str,
        content: str,
        hashtags: list[str],
    ) -> str:
        """Format a post according to platform-specific rules."""
        char_limit = _PLATFORM_CHAR_LIMITS.get(platform, 5000)
        tips = _PLATFORM_FORMATTING_TIPS.get(platform, "")

        # Build the formatted post.
        formatted = content.strip()

        # Append hashtags if provided.
        if hashtags:
            hashtag_str = " ".join(
                f"#{tag.lstrip('#')}" for tag in hashtags
            )
            if platform == "instagram":
                # Instagram: hashtags go on a separate line.
                formatted = f"{formatted}\n\n{hashtag_str}"
            elif platform == "linkedin":
                formatted = f"{formatted}\n\n{hashtag_str}"
            else:
                formatted = f"{formatted} {hashtag_str}"

        # Check character limit.
        over_limit = len(formatted) > char_limit
        warning = ""
        if over_limit:
            warning = (
                f"\n\nWARNING: Post is {len(formatted)} characters, which "
                f"exceeds the {platform} limit of {char_limit}. "
                f"Please shorten by {len(formatted) - char_limit} character(s)."
            )

        # Store the draft for potential publishing.
        draft_id = f"{platform}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        self._drafts[draft_id] = {
            "platform": platform,
            "content": formatted,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        return (
            f"Draft for {platform.upper()} (draft_id: {draft_id}):\n"
            f"{'=' * 40}\n"
            f"{formatted}\n"
            f"{'=' * 40}\n"
            f"Characters: {len(formatted)}/{char_limit}"
            f"{warning}\n\n"
            f"Platform tips: {tips}\n\n"
            f"Use publish_post to publish this content."
        )

    async def _publish_post(self, platform: str, content: str) -> str:
        """
        Publish a post to the given platform via browser automation.

        If no browser agent is configured, returns manual publishing
        instructions.
        """
        if self._browser_agent is not None:
            try:
                result = await self._browser_agent.run(
                    f"Go to {_PLATFORM_URLS.get(platform, '')} and create a "
                    f"new post with the following content:\n\n{content}\n\n"
                    f"Click the appropriate compose/post button, paste the "
                    f"content, and submit the post.",
                    session_id=f"social_{platform}_publish",
                )
                logger.info("Published to %s via browser automation", platform)
                return f"Published to {platform}:\n{result}"
            except Exception as exc:
                logger.exception("Error publishing to %s", platform)
                return f"Error publishing to {platform}: {exc}"

        # Manual fallback.
        url = _PLATFORM_URLS.get(platform, "N/A")
        return (
            f"Browser automation is not configured. To publish manually:\n\n"
            f"1. Go to {url}\n"
            f"2. Click the compose/new post button.\n"
            f"3. Paste the following content:\n\n"
            f"---\n{content}\n---\n\n"
            f"4. Review and click Publish/Post.\n\n"
            f"Tip: Configure a BrowserAgent for automated publishing."
        )

    async def _get_analytics(self, platform: str, period: str) -> str:
        """
        Fetch analytics for a platform.

        If a browser agent is available, navigates to the platform's analytics
        page.  Otherwise, returns guidance.
        """
        if self._browser_agent is not None:
            try:
                analytics_paths: dict[str, str] = {
                    "twitter": "https://analytics.twitter.com",
                    "linkedin": "https://www.linkedin.com/analytics/",
                    "instagram": "https://www.instagram.com/accounts/activity/",
                    "facebook": "https://www.facebook.com/insights/",
                }
                url = analytics_paths.get(platform, _PLATFORM_URLS.get(platform, ""))
                result = await self._browser_agent.run(
                    f"Navigate to {url} and extract the analytics/engagement "
                    f"metrics for the last {period}. Include follower count, "
                    f"post reach, engagement rate, and top-performing posts.",
                    session_id=f"social_{platform}_analytics",
                )
                return f"Analytics for {platform} ({period}):\n{result}"
            except Exception as exc:
                logger.exception("Error reading %s analytics", platform)
                return f"Error reading {platform} analytics: {exc}"

        analytics_urls: dict[str, str] = {
            "twitter": "https://analytics.twitter.com",
            "linkedin": "https://www.linkedin.com/analytics/",
            "instagram": "Instagram app > Professional Dashboard",
            "facebook": "https://www.facebook.com/insights/",
        }
        return (
            f"Browser automation is not configured. To view {platform} "
            f"analytics for the last {period}:\n\n"
            f"Visit: {analytics_urls.get(platform, 'N/A')}\n\n"
            f"Tip: Configure a BrowserAgent for automated analytics retrieval."
        )
