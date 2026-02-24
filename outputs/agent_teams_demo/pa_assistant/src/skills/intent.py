"""
Intent detection for the PA Assistant skill system.

:class:`IntentDetector` sends the user's message -- together with a catalogue
of available skills -- to the LLM and asks it to classify which skill (if
any) should handle the request.  The LLM returns structured JSON containing
the skill name, a confidence score, extracted parameters, and brief
reasoning.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from src.providers.base import LLMMessage, LLMProvider

from .registry import SkillRegistry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

_INTENT_CLASSIFICATION_PROMPT = """\
You are an intent classifier for a personal AI assistant.  Your job is to
analyse the user's message and determine which skill (if any) should handle
it.

## Available Skills

{skill_descriptions}

## Instructions

1. Read the user's message carefully.
2. Determine if it matches one of the available skills.
3. If it matches, return the skill name and a confidence score (0.0 to 1.0).
4. If no skill is a good match, set "skill_name" to null.
5. Extract any relevant parameters from the message (e.g. recipient name,
   platform, topic, client name).

Respond with **only** a JSON object in this exact format -- no markdown
fences, no explanation:

{{
    "skill_name": "<skill_name or null>",
    "confidence": <0.0 to 1.0>,
    "parameters": {{<key-value pairs extracted from the message>}},
    "reasoning": "<one sentence explaining your classification>"
}}
"""

# Confidence threshold below which we treat the classification as "no match".
_CONFIDENCE_THRESHOLD = 0.7


# ---------------------------------------------------------------------------
# IntentDetector
# ---------------------------------------------------------------------------

class IntentDetector:
    """
    Classifies user messages into skill intents using the LLM.

    Usage::

        detector = IntentDetector()
        result = await detector.classify(
            message="Draft an email to Sarah about the new project",
            skill_registry=registry,
            provider=llm_provider,
        )
        # result == {
        #     "skill_name": "draft_email",
        #     "confidence": 0.95,
        #     "parameters": {"recipient": "Sarah", "topic": "new project"},
        #     "reasoning": "User explicitly asks to draft an email.",
        # }
    """

    async def classify(
        self,
        message: str,
        skill_registry: SkillRegistry,
        provider: LLMProvider,
    ) -> dict[str, Any]:
        """
        Classify a user message and return the matching skill intent.

        Parameters
        ----------
        message:
            The raw user message to classify.
        skill_registry:
            The registry of available skills (used to build the prompt).
        provider:
            An LLM provider for running the classification.

        Returns
        -------
        dict
            A dictionary with keys ``skill_name`` (``str | None``),
            ``confidence`` (``float``), ``parameters`` (``dict``), and
            ``reasoning`` (``str``).  ``skill_name`` is set to ``None``
            when the confidence is below the threshold or no skill matches.
        """
        skill_descriptions = skill_registry.get_skill_descriptions()

        system_prompt = _INTENT_CLASSIFICATION_PROMPT.format(
            skill_descriptions=skill_descriptions,
        )

        messages = [LLMMessage(role="user", content=message)]

        try:
            response = await provider.complete(
                messages=messages,
                system=system_prompt,
                temperature=0.1,
            )

            parsed = self._parse_response(response.content)

            # Enforce confidence threshold.
            if (
                parsed["confidence"] < _CONFIDENCE_THRESHOLD
                or parsed["skill_name"] is None
            ):
                parsed["skill_name"] = None
                logger.debug(
                    "Intent classification below threshold (%.2f): %s",
                    parsed["confidence"],
                    parsed["reasoning"],
                )
            else:
                logger.info(
                    "Intent classified as '%s' (confidence=%.2f): %s",
                    parsed["skill_name"],
                    parsed["confidence"],
                    parsed["reasoning"],
                )

            return parsed

        except Exception:
            logger.exception("Intent classification failed")
            return {
                "skill_name": None,
                "confidence": 0.0,
                "parameters": {},
                "reasoning": "Intent classification encountered an error.",
            }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_response(raw: str) -> dict[str, Any]:
        """
        Parse the LLM's JSON response, handling common formatting quirks.

        If the response is wrapped in markdown code fences or contains
        leading/trailing whitespace, those are stripped before parsing.
        """
        text = raw.strip()

        # Strip optional markdown code fences.
        if text.startswith("```"):
            # Remove opening fence (with optional language tag).
            first_newline = text.index("\n") if "\n" in text else 3
            text = text[first_newline + 1 :]
        if text.endswith("```"):
            text = text[: -3]

        text = text.strip()

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            logger.warning("Failed to parse intent JSON: %s", text[:200])
            return {
                "skill_name": None,
                "confidence": 0.0,
                "parameters": {},
                "reasoning": "Could not parse LLM response as JSON.",
            }

        # Normalise and validate fields.
        return {
            "skill_name": data.get("skill_name"),
            "confidence": float(data.get("confidence", 0.0)),
            "parameters": data.get("parameters") or {},
            "reasoning": str(data.get("reasoning", "")),
        }
