"""
Content Repurpose skill -- adapts content for different social media platforms.

Takes source content and rewrites it for a specified platform (Twitter/X,
LinkedIn, Instagram, Facebook, or blog), respecting platform-specific
character limits, formatting conventions, and hashtag practices.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from src.providers.base import LLMMessage

from .registry import BaseSkill, SkillResult, skill

if TYPE_CHECKING:
    from src.gateway.approval import ApprovalGate
    from src.memory.long_term import LongTermMemory
    from src.providers.base import LLMProvider

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Platform specifications
# ---------------------------------------------------------------------------

_PLATFORM_SPECS: dict[str, dict] = {
    "twitter": {
        "display_name": "Twitter / X",
        "char_limit": 280,
        "guidelines": (
            "- Maximum 280 characters.\n"
            "- Use punchy, attention-grabbing language.\n"
            "- Include 1-3 relevant hashtags.\n"
            "- Emojis are acceptable but don't overuse.\n"
            "- End with a call-to-action or question when appropriate.\n"
            "- Use a thread (numbered tweets) if content is too long for one tweet."
        ),
    },
    "x": {
        "display_name": "Twitter / X",
        "char_limit": 280,
        "guidelines": (
            "- Maximum 280 characters.\n"
            "- Use punchy, attention-grabbing language.\n"
            "- Include 1-3 relevant hashtags.\n"
            "- Emojis are acceptable but don't overuse.\n"
            "- End with a call-to-action or question when appropriate.\n"
            "- Use a thread (numbered tweets) if content is too long for one tweet."
        ),
    },
    "linkedin": {
        "display_name": "LinkedIn",
        "char_limit": 3000,
        "guidelines": (
            "- Maximum 3,000 characters.\n"
            "- Professional, thought-leadership tone.\n"
            "- Start with a strong hook in the first 2 lines (before 'see more').\n"
            "- Use line breaks for readability -- short paragraphs.\n"
            "- Include 3-5 relevant hashtags at the end.\n"
            "- Add a clear call-to-action.\n"
            "- Use bullet points or numbered lists for key takeaways."
        ),
    },
    "instagram": {
        "display_name": "Instagram",
        "char_limit": 2200,
        "guidelines": (
            "- Maximum 2,200 characters for the caption.\n"
            "- Start with a compelling hook.\n"
            "- Use a conversational, relatable tone.\n"
            "- Include 10-20 relevant hashtags (can be placed in a comment).\n"
            "- Use emojis to break up text and add personality.\n"
            "- End with a question or call-to-action to boost engagement.\n"
            "- Suggest an image or carousel concept if appropriate."
        ),
    },
    "facebook": {
        "display_name": "Facebook",
        "char_limit": 63206,
        "guidelines": (
            "- Keep it concise (ideal: 40-80 characters for highest engagement).\n"
            "- Conversational tone -- write as if speaking to a friend.\n"
            "- Use 1-2 relevant hashtags (not more).\n"
            "- Include a call-to-action.\n"
            "- Questions and polls drive engagement.\n"
            "- Links and images are encouraged."
        ),
    },
    "blog": {
        "display_name": "Blog Post",
        "char_limit": None,
        "guidelines": (
            "- Write a full blog post with a clear title (H1).\n"
            "- Use H2 and H3 subheadings for structure.\n"
            "- Include an introduction, body, and conclusion.\n"
            "- Aim for 600-1500 words.\n"
            "- Use bullet points and examples for clarity.\n"
            "- End with a conclusion and call-to-action.\n"
            "- Optimise for SEO with relevant keywords."
        ),
    },
}


# ---------------------------------------------------------------------------
# System prompt template
# ---------------------------------------------------------------------------

_REPURPOSE_SYSTEM_PROMPT = """\
You are a social media and content strategist for a professional AI consulting
firm called Prompt Advisers.  Your job is to repurpose content for a specific
platform while maintaining the brand voice and core message.

## Target Platform: {platform_name}

### Platform Guidelines
{platform_guidelines}

{char_limit_note}

{brand_voice}

## Instructions

1. Adapt the provided content for the target platform.
2. Follow the platform guidelines strictly.
3. Maintain the core message and key points of the original content.
4. Match the brand voice described above.
5. Output ONLY the repurposed content -- no meta-commentary.
"""


@skill(
    name="content_repurpose",
    description="Repurpose content for different platforms (Twitter/X, LinkedIn, Instagram, Facebook, blog)",
    triggers=[
        "repurpose",
        "rewrite for",
        "adapt for",
        "convert to post",
        "social media post",
    ],
)
class ContentRepurposeSkill(BaseSkill):
    """Repurposes content for different social media platforms and blogs."""

    async def execute(
        self,
        message: str,
        session_id: str,
        provider: "LLMProvider",
        memory: "LongTermMemory",
        approval_gate: "ApprovalGate",
    ) -> SkillResult:
        # ----- Detect target platform ------------------------------------
        platform = self._detect_platform(message)
        spec = _PLATFORM_SPECS.get(platform, _PLATFORM_SPECS["linkedin"])
        platform_name = spec["display_name"]

        # ----- Gather brand voice from memory -----------------------------
        brand_facts = await memory.search("brand voice tone style", limit=5)
        brand_voice = self._format_brand_voice(brand_facts)

        # Character limit note
        char_limit = spec.get("char_limit")
        if char_limit:
            char_limit_note = (
                f"**Character limit**: {char_limit:,} characters. "
                "Do NOT exceed this limit."
            )
        else:
            char_limit_note = "No strict character limit."

        # ----- Build the LLM prompt ---------------------------------------
        system = _REPURPOSE_SYSTEM_PROMPT.format(
            platform_name=platform_name,
            platform_guidelines=spec["guidelines"],
            char_limit_note=char_limit_note,
            brand_voice=brand_voice,
        )

        user_prompt = (
            f"Repurpose the following content for {platform_name}:\n\n"
            f"{message}\n\n"
            "Output only the final post content, ready to publish."
        )

        messages = [LLMMessage(role="user", content=user_prompt)]

        # ----- Generate the content ---------------------------------------
        response = await provider.complete(
            messages=messages,
            system=system,
            temperature=0.7,
        )

        logger.info(
            "Content repurposed for %s in session %s (%d chars)",
            platform_name,
            session_id,
            len(response.content),
        )

        return SkillResult(
            content=response.content,
            metadata={
                "skill": "content_repurpose",
                "platform": platform,
                "platform_name": platform_name,
                "char_limit": char_limit,
                "output_length": len(response.content),
                "session_id": session_id,
            },
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_platform(message: str) -> str:
        """
        Detect the target platform from the user's message.

        Scans for platform keywords and returns the first match.  Defaults
        to ``"linkedin"`` if no platform is detected.
        """
        msg_lower = message.lower()

        platform_keywords: list[tuple[str, list[str]]] = [
            ("twitter", ["twitter", "tweet", "x post"]),
            ("x", ["for x ", " on x ", " x post"]),
            ("linkedin", ["linkedin", "li post"]),
            ("instagram", ["instagram", "insta", "ig "]),
            ("facebook", ["facebook", "fb "]),
            ("blog", ["blog", "article", "blog post"]),
        ]

        for platform, keywords in platform_keywords:
            for keyword in keywords:
                if keyword in msg_lower:
                    return platform

        # Default to LinkedIn if no platform is detected.
        return "linkedin"

    @staticmethod
    def _format_brand_voice(facts: list[dict]) -> str:
        """Format brand voice facts into a prompt section."""
        if not facts:
            return (
                "## Brand Voice\n\n"
                "Professional, approachable, and knowledgeable. "
                "Focus on practical AI insights and actionable advice."
            )

        lines = ["## Brand Voice\n"]
        for fact in facts:
            key = fact.get("key", "")
            value = fact.get("value", "")
            lines.append(f"- **{key}**: {value}")
        return "\n".join(lines)
