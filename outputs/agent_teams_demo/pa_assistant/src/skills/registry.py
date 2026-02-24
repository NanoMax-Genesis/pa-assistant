"""
Skill registration system for the PA Assistant.

Provides the infrastructure for defining, registering, and discovering
skills that the assistant can invoke.  Skills are self-describing units of
functionality -- each declares its name, a human-readable description, and
example trigger phrases that help the LLM classify user intent.

The public surface consists of:

- :class:`SkillResult` -- the canonical return type for skill execution.
- :class:`BaseSkill` -- abstract base class all skills must extend.
- :func:`skill` -- class decorator that auto-instantiates and registers a
  skill.
- :class:`SkillRegistry` -- discovery and lookup interface used by the
  router / gateway layer.
"""

from __future__ import annotations

import abc
import importlib
import logging
import pkgutil
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from src.gateway.approval import ApprovalGate
    from src.memory.long_term import LongTermMemory
    from src.providers.base import LLMProvider

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SkillResult:
    """
    The canonical return value of a skill execution.

    Attributes
    ----------
    content:
        The primary textual output (e.g. a drafted email, a meeting agenda).
    metadata:
        Optional key/value bag with structured data the caller may use
        (e.g. ``{"platform": "linkedin", "char_count": 280}``).
    requires_approval:
        When ``True``, the gateway must obtain human approval before the
        result is acted upon (sent, saved, posted, etc.).
    approval_description:
        A short human-readable summary shown in the approval prompt.
        Required when *requires_approval* is ``True``.
    """

    content: str
    metadata: dict[str, Any] | None = None
    requires_approval: bool = False
    approval_description: str | None = None


# ---------------------------------------------------------------------------
# Abstract base skill
# ---------------------------------------------------------------------------

class BaseSkill(abc.ABC):
    """
    Abstract base class that every skill must implement.

    Concrete subclasses declare their *name*, *description*, and *triggers*
    as abstract properties and implement :meth:`execute` to carry out the
    actual work.
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Unique machine-readable identifier for this skill."""
        ...

    @property
    @abc.abstractmethod
    def description(self) -> str:
        """One-line human-readable explanation of what this skill does."""
        ...

    @property
    @abc.abstractmethod
    def triggers(self) -> list[str]:
        """
        Example phrases that indicate the user wants this skill.

        Used by the LLM intent classifier to match user messages to skills.
        """
        ...

    @abc.abstractmethod
    async def execute(
        self,
        message: str,
        session_id: str,
        provider: "LLMProvider",
        memory: "LongTermMemory",
        approval_gate: "ApprovalGate",
    ) -> SkillResult:
        """
        Execute the skill and return a :class:`SkillResult`.

        Parameters
        ----------
        message:
            The raw user message that triggered this skill.
        session_id:
            The active conversation session identifier.
        provider:
            An LLM provider for generating content.
        memory:
            Long-term memory for retrieving business context and facts.
        approval_gate:
            The approval gate for requesting human confirmation when needed.
        """
        ...


# ---------------------------------------------------------------------------
# Global registry
# ---------------------------------------------------------------------------

_SKILL_REGISTRY: dict[str, BaseSkill] = {}


def skill(
    name: str,
    description: str,
    triggers: list[str],
):
    """
    Class decorator that instantiates a :class:`BaseSkill` subclass and
    registers it in the global skill registry.

    Usage::

        @skill(
            name="draft_email",
            description="Draft professional emails",
            triggers=["draft an email", "write an email"],
        )
        class DraftEmailSkill(BaseSkill):
            ...

    The decorator dynamically injects the *name*, *description*, and
    *triggers* properties so that the decorated class only needs to
    implement :meth:`execute`.

    Parameters
    ----------
    name:
        Unique machine-readable identifier.
    description:
        One-line human-readable description.
    triggers:
        Example trigger phrases for intent classification.
    """

    def decorator(cls: type[BaseSkill]) -> type[BaseSkill]:
        # Inject property overrides so the concrete class doesn't have to
        # re-declare them as boiler-plate.
        cls.name = property(lambda self: name)  # type: ignore[assignment]
        cls.description = property(lambda self: description)  # type: ignore[assignment]
        cls.triggers = property(lambda self: triggers)  # type: ignore[assignment]

        # Remove the injected properties from __abstractmethods__ so that
        # Python's ABC check does not reject instantiation.
        abstracts = getattr(cls, "__abstractmethods__", frozenset())
        cls.__abstractmethods__ = abstracts - {"name", "description", "triggers"}  # type: ignore[attr-defined]

        instance = cls()
        _SKILL_REGISTRY[name] = instance
        logger.debug("Registered skill: %s", name)
        return cls

    return decorator


# ---------------------------------------------------------------------------
# SkillRegistry -- public lookup / discovery interface
# ---------------------------------------------------------------------------

class SkillRegistry:
    """
    Public interface for discovering and retrieving registered skills.

    Call :meth:`auto_discover` once at startup to import all skill modules
    in the ``src.skills`` package -- this triggers their ``@skill`` decorators
    and populates the global registry.
    """

    def auto_discover(self) -> None:
        """
        Import every module in the ``src.skills`` package so that ``@skill``
        decorators execute and populate :data:`_SKILL_REGISTRY`.

        Modules whose import fails are logged and skipped.
        """
        import src.skills as skills_pkg

        package_path = skills_pkg.__path__
        prefix = skills_pkg.__name__ + "."

        for importer, module_name, is_pkg in pkgutil.iter_modules(
            package_path, prefix
        ):
            # Skip internal modules that are not skills.
            short_name = module_name.rsplit(".", 1)[-1]
            if short_name.startswith("_") or short_name in (
                "registry",
                "intent",
            ):
                continue

            try:
                importlib.import_module(module_name)
                logger.debug("Discovered skill module: %s", module_name)
            except Exception:
                logger.exception("Failed to import skill module: %s", module_name)

        logger.info(
            "Skill auto-discovery complete. %d skill(s) registered: %s",
            len(_SKILL_REGISTRY),
            ", ".join(sorted(_SKILL_REGISTRY)),
        )

    # -- Lookup -------------------------------------------------------------

    def get_skill(self, name: str) -> BaseSkill | None:
        """
        Return the skill registered under *name*, or ``None`` if not found.
        """
        return _SKILL_REGISTRY.get(name)

    def list_skills(self) -> list[dict[str, Any]]:
        """
        Return a list of dicts summarising every registered skill.

        Each dict contains ``name``, ``description``, and ``triggers``.
        """
        return [
            {
                "name": s.name,
                "description": s.description,
                "triggers": s.triggers,
            }
            for s in _SKILL_REGISTRY.values()
        ]

    def get_skill_descriptions(self) -> str:
        """
        Return a formatted string describing all registered skills, suitable
        for inclusion in an LLM prompt for intent classification.
        """
        if not _SKILL_REGISTRY:
            return "No skills are currently registered."

        lines: list[str] = []
        for s in _SKILL_REGISTRY.values():
            trigger_examples = ", ".join(f'"{t}"' for t in s.triggers)
            lines.append(
                f"- **{s.name}**: {s.description}\n"
                f"  Example triggers: {trigger_examples}"
            )

        return "\n".join(lines)
