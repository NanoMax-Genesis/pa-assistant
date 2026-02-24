"""
Application configuration loaded from environment variables.

Uses python-dotenv for .env file support and a dataclass for type-safe settings.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


def _parse_bool(value: str) -> bool:
    """Parse a string value into a boolean."""
    return value.strip().lower() in ("true", "1", "yes", "on")


def _parse_comma_list(value: str) -> list[str]:
    """Parse a comma-separated string into a list of stripped, non-empty strings."""
    if not value or not value.strip():
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded from environment variables."""

    # --- LLM Provider ---
    ANTHROPIC_API_KEY: Optional[str] = None
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.2"
    DEFAULT_PROVIDER: str = "ollama"  # "claude" or "ollama"

    # --- Storage ---
    SQLITE_PATH: str = "data/pa.db"
    DATA_DIR: str = "data/"

    # --- Messaging Channels ---
    WHATSAPP_ENABLED: bool = False
    TELEGRAM_ENABLED: bool = False
    TELEGRAM_BOT_TOKEN: Optional[str] = None
    TELEGRAM_ALLOWED_USERS: list[str] = field(default_factory=list)

    # --- Runtime ---
    LOG_LEVEL: str = "INFO"
    MAX_AGENT_STEPS: int = 10
    APPROVAL_TIMEOUT: int = 300  # seconds
    BROWSER_HEADLESS: bool = True

    # --- Derived paths (resolved at construction time) ---

    @property
    def sqlite_path_resolved(self) -> Path:
        """Return SQLITE_PATH resolved relative to the project root."""
        return Path(self.SQLITE_PATH)

    @property
    def data_dir_resolved(self) -> Path:
        """Return DATA_DIR resolved relative to the project root."""
        return Path(self.DATA_DIR)

    def ensure_dirs(self) -> None:
        """Create required directories if they don't exist."""
        self.data_dir_resolved.mkdir(parents=True, exist_ok=True)
        self.sqlite_path_resolved.parent.mkdir(parents=True, exist_ok=True)


def _load_settings_from_env() -> Settings:
    """Build a Settings instance from current environment variables."""
    telegram_allowed_raw = os.getenv("TELEGRAM_ALLOWED_USERS", "")

    return Settings(
        ANTHROPIC_API_KEY=os.getenv("ANTHROPIC_API_KEY") or None,
        OLLAMA_BASE_URL=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        OLLAMA_MODEL=os.getenv("OLLAMA_MODEL", "llama3.2"),
        DEFAULT_PROVIDER=os.getenv("DEFAULT_PROVIDER", "ollama"),
        SQLITE_PATH=os.getenv("SQLITE_PATH", "data/pa.db"),
        DATA_DIR=os.getenv("DATA_DIR", "data/"),
        WHATSAPP_ENABLED=_parse_bool(os.getenv("WHATSAPP_ENABLED", "false")),
        TELEGRAM_ENABLED=_parse_bool(os.getenv("TELEGRAM_ENABLED", "false")),
        TELEGRAM_BOT_TOKEN=os.getenv("TELEGRAM_BOT_TOKEN") or None,
        TELEGRAM_ALLOWED_USERS=_parse_comma_list(telegram_allowed_raw),
        LOG_LEVEL=os.getenv("LOG_LEVEL", "INFO"),
        MAX_AGENT_STEPS=int(os.getenv("MAX_AGENT_STEPS", "10")),
        APPROVAL_TIMEOUT=int(os.getenv("APPROVAL_TIMEOUT", "300")),
        BROWSER_HEADLESS=_parse_bool(os.getenv("BROWSER_HEADLESS", "true")),
    )


# Module-level singleton --------------------------------------------------

_settings: Optional[Settings] = None


def get_settings(env_file: Optional[str] = None, *, force_reload: bool = False) -> Settings:
    """
    Return the application settings singleton.

    On first call (or when *force_reload* is True) the .env file is loaded and
    a new Settings instance is built from the environment.  Subsequent calls
    return the cached instance.

    Parameters
    ----------
    env_file:
        Path to a .env file.  Defaults to ``".env"`` in the current directory.
    force_reload:
        If True, re-read the environment and rebuild the settings object.
    """
    global _settings

    if _settings is not None and not force_reload:
        return _settings

    # Load .env file (does NOT override existing env vars by default)
    dotenv_path = env_file or ".env"
    load_dotenv(dotenv_path, override=False)

    _settings = _load_settings_from_env()
    return _settings
