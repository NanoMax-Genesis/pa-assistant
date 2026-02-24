"""
Agent subsystem for the PA Assistant.

Provides specialised agents that can be orchestrated individually or as a
swarm to handle complex, multi-step tasks.

Usage::

    from src.agents import (
        BaseAgent,
        CodingAgent,
        BrowserAgent,
        CLIAgent,
        SocialMediaAgent,
        SwarmCoordinator,
    )
"""

from __future__ import annotations

from .base import BaseAgent, StepInfo
from .browser import BrowserAgent
from .cli_agent import CLIAgent
from .coding import CodingAgent
from .social_media import SocialMediaAgent
from .swarm import SwarmCoordinator

__all__ = [
    "BaseAgent",
    "StepInfo",
    "BrowserAgent",
    "CLIAgent",
    "CodingAgent",
    "SocialMediaAgent",
    "SwarmCoordinator",
]
