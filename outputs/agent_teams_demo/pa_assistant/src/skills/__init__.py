"""
Skills subsystem for the PA Assistant.

Provides a decorator-based skill registration system, LLM-powered intent
detection, and a library of ready-to-use skills for email drafting, content
repurposing, meeting preparation, and more.

Usage::

    from src.skills import SkillRegistry, IntentDetector, skill

    registry = SkillRegistry()
    registry.auto_discover()

    detector = IntentDetector()
    intent = await detector.classify(user_message, registry, provider)
"""

from __future__ import annotations

from .intent import IntentDetector
from .registry import SkillRegistry, skill

__all__ = [
    "SkillRegistry",
    "IntentDetector",
    "skill",
]
