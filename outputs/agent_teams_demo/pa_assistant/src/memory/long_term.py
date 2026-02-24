"""
Long-term memory facade over :class:`MemoryStore`.

Provides a higher-level, domain-oriented API for storing and retrieving
facts -- business context, client information, learned preferences, etc.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .store import MemoryStore

logger = logging.getLogger(__name__)


class LongTermMemory:
    """
    High-level interface for persistent fact storage.

    Wraps :class:`MemoryStore` and exposes purpose-specific helpers for
    searching, learning, and loading structured business context.
    """

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """
        Full-text search across all facts.

        Parameters
        ----------
        query:
            Natural-language search string (tokenised and matched via FTS5).
        limit:
            Maximum number of results to return.

        Returns
        -------
        list[dict]
            Matching fact records ordered by relevance.
        """
        return await self._store.search_facts(query, limit=limit)

    # ------------------------------------------------------------------
    # Learn
    # ------------------------------------------------------------------

    async def learn(
        self,
        key: str,
        value: str,
        category: str = "general",
        source: str = "user",
    ) -> None:
        """
        Store (or update) a single fact.

        Parameters
        ----------
        key:
            Short identifier for the fact (e.g. ``"preferred_meeting_tool"``).
        value:
            The fact content.
        category:
            Logical grouping (``"general"``, ``"business"``, ``"clients"``, ...).
        source:
            Where the fact originated (``"user"``, ``"system"``, ``"import"``).
        """
        await self._store.save_fact(
            category=category, key=key, value=value, source=source
        )
        logger.info("Learned fact [%s] %s", category, key)

    # ------------------------------------------------------------------
    # Domain helpers
    # ------------------------------------------------------------------

    async def get_business_context(self) -> list[dict[str, Any]]:
        """Return all facts in the ``business`` category."""
        return await self._store.get_facts_by_category("business")

    async def get_client_info(self, client_name: str) -> list[dict[str, Any]]:
        """
        Search for information about a specific client.

        Searches the ``clients`` category using full-text search so that
        partial or fuzzy matches are supported.
        """
        results = await self._store.search_facts(client_name, limit=20)
        # Filter to the "clients" category for precision.
        return [r for r in results if r.get("category") == "clients"]

    # ------------------------------------------------------------------
    # Bulk import
    # ------------------------------------------------------------------

    async def load_business_context(self, json_path: str | Path) -> int:
        """
        Import business context from a JSON file into the fact store.

        The file is expected to have the structure produced by the project's
        ``data/business_context.json`` template.  Each top-level key becomes
        a fact in the ``business`` category.

        Parameters
        ----------
        json_path:
            Path to the JSON file to import.

        Returns
        -------
        int
            Number of facts imported.
        """
        path = Path(json_path)
        if not path.exists():
            logger.warning("Business context file not found: %s", path)
            return 0

        with open(path, "r", encoding="utf-8") as fh:
            data: dict[str, Any] = json.load(fh)

        count = 0
        for key, value in data.items():
            # Serialise complex values (dicts / lists) back to JSON strings
            # so they can be stored as a single fact value.
            if isinstance(value, (dict, list)):
                stored_value = json.dumps(value, ensure_ascii=False)
            else:
                stored_value = str(value)

            await self._store.save_fact(
                category="business",
                key=key,
                value=stored_value,
                source="import",
            )
            count += 1
            logger.debug("Imported business fact: %s", key)

        logger.info(
            "Loaded %d business-context facts from %s", count, path.name
        )
        return count
