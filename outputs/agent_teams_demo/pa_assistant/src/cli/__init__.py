"""
CLI subsystem for the PA Assistant.

Provides the interactive terminal interface and Rich-based display rendering.

Usage::

    from src.cli import CLIInterface, CLIDisplay
"""

from __future__ import annotations

from .display import CLIDisplay
from .interface import CLIInterface

__all__ = [
    "CLIInterface",
    "CLIDisplay",
]
