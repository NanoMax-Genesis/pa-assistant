"""
Persistent memory store backed by SQLite with WAL mode.

Manages three data tables -- *sessions*, *messages*, and *facts* -- plus an
FTS5 virtual table (*facts_fts*) for full-text search over facts.  All
database access is asynchronous via :pypi:`aiosqlite`.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

import aiosqlite

logger = logging.getLogger(__name__)


class MemoryStore:
    """Async SQLite store for sessions, messages, and long-term facts."""

    def __init__(self, db_path: str = "data/pa.db") -> None:
        self._db_path = db_path
        self._db: Optional[aiosqlite.Connection] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def init_db(self) -> None:
        """Open the database and create tables / triggers if they don't exist."""
        self._db = await aiosqlite.connect(self._db_path)
        self._db.row_factory = aiosqlite.Row

        # Enable WAL mode for better concurrent read performance.
        await self._db.execute("PRAGMA journal_mode=WAL")

        await self._db.executescript(
            """
            -- Sessions table
            CREATE TABLE IF NOT EXISTS sessions (
                id          TEXT PRIMARY KEY,
                created_at  TEXT NOT NULL,
                metadata    TEXT DEFAULT '{}'
            );

            -- Messages table
            CREATE TABLE IF NOT EXISTS messages (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id  TEXT NOT NULL REFERENCES sessions(id),
                role        TEXT NOT NULL,
                content     TEXT NOT NULL,
                timestamp   TEXT NOT NULL,
                metadata    TEXT DEFAULT '{}'
            );

            CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages(session_id, timestamp);

            -- Facts table
            CREATE TABLE IF NOT EXISTS facts (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                category    TEXT NOT NULL,
                key         TEXT NOT NULL,
                value       TEXT NOT NULL,
                source      TEXT NOT NULL DEFAULT 'user',
                created_at  TEXT NOT NULL,
                updated_at  TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_facts_category ON facts(category);
            CREATE UNIQUE INDEX IF NOT EXISTS idx_facts_cat_key
                ON facts(category, key);

            -- FTS5 virtual table for full-text search over facts.
            CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
                key,
                value,
                category,
                content=facts,
                content_rowid=id
            );

            -- Triggers to keep FTS index in sync with the facts table.

            CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts
            BEGIN
                INSERT INTO facts_fts(rowid, key, value, category)
                VALUES (new.id, new.key, new.value, new.category);
            END;

            CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts
            BEGIN
                INSERT INTO facts_fts(facts_fts, rowid, key, value, category)
                VALUES ('delete', old.id, old.key, old.value, old.category);
            END;

            CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE ON facts
            BEGIN
                INSERT INTO facts_fts(facts_fts, rowid, key, value, category)
                VALUES ('delete', old.id, old.key, old.value, old.category);
                INSERT INTO facts_fts(rowid, key, value, category)
                VALUES (new.id, new.key, new.value, new.category);
            END;
            """
        )

        await self._db.commit()
        logger.info("MemoryStore initialised (db=%s)", self._db_path)

    async def close(self) -> None:
        """Close the underlying database connection."""
        if self._db is not None:
            await self._db.close()
            self._db = None
            logger.info("MemoryStore closed")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_db(self) -> aiosqlite.Connection:
        """Return the open connection or raise if *init_db* hasn't been called."""
        if self._db is None:
            raise RuntimeError(
                "MemoryStore is not initialised. Call `await store.init_db()` first."
            )
        return self._db

    @staticmethod
    def _now() -> str:
        """Return the current UTC timestamp in ISO-8601 format."""
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _row_to_dict(row: aiosqlite.Row) -> dict[str, Any]:
        """Convert an ``aiosqlite.Row`` into a plain dictionary."""
        return dict(row)

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    async def get_or_create_session(self, session_id: str = "main") -> dict[str, Any]:
        """
        Return the session with the given *session_id*, creating it if it
        does not already exist.
        """
        db = self._ensure_db()
        cursor = await db.execute(
            "SELECT id, created_at, metadata FROM sessions WHERE id = ?",
            (session_id,),
        )
        row = await cursor.fetchone()

        if row is not None:
            return self._row_to_dict(row)

        now = self._now()
        await db.execute(
            "INSERT INTO sessions (id, created_at, metadata) VALUES (?, ?, ?)",
            (session_id, now, "{}"),
        )
        await db.commit()
        logger.debug("Created new session: %s", session_id)
        return {"id": session_id, "created_at": now, "metadata": "{}"}

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------

    async def save_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> int:
        """
        Persist a chat message and return its row id.

        The parent session is created automatically if it doesn't exist.
        """
        db = self._ensure_db()

        # Guarantee the session exists.
        await self.get_or_create_session(session_id)

        meta_json = json.dumps(metadata) if metadata else "{}"
        now = self._now()

        cursor = await db.execute(
            """
            INSERT INTO messages (session_id, role, content, timestamp, metadata)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, role, content, now, meta_json),
        )
        await db.commit()
        row_id: int = cursor.lastrowid  # type: ignore[assignment]
        logger.debug("Saved message #%d in session %s", row_id, session_id)
        return row_id

    async def get_messages(
        self, session_id: str, limit: int = 50
    ) -> list[dict[str, Any]]:
        """Return the most recent *limit* messages for a session, oldest first."""
        db = self._ensure_db()
        cursor = await db.execute(
            """
            SELECT id, session_id, role, content, timestamp, metadata
            FROM messages
            WHERE session_id = ?
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (session_id, limit),
        )
        rows = await cursor.fetchall()
        # Reverse so the list is chronological (oldest first).
        return [self._row_to_dict(r) for r in reversed(rows)]

    # ------------------------------------------------------------------
    # Facts
    # ------------------------------------------------------------------

    async def save_fact(
        self,
        category: str,
        key: str,
        value: str,
        source: str = "user",
    ) -> int:
        """
        Insert or update a fact (upsert on ``(category, key)``).

        Returns the row id of the affected row.
        """
        db = self._ensure_db()
        now = self._now()

        # Use SQLite's UPSERT (INSERT ... ON CONFLICT ... DO UPDATE).
        cursor = await db.execute(
            """
            INSERT INTO facts (category, key, value, source, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(category, key) DO UPDATE SET
                value      = excluded.value,
                source     = excluded.source,
                updated_at = excluded.updated_at
            """,
            (category, key, value, source, now, now),
        )
        await db.commit()
        row_id: int = cursor.lastrowid  # type: ignore[assignment]
        logger.debug("Saved fact [%s] %s (row %d)", category, key, row_id)
        return row_id

    async def search_facts(
        self, query: str, limit: int = 10
    ) -> list[dict[str, Any]]:
        """
        Full-text search over facts using the FTS5 index.

        Returns up to *limit* matching facts ranked by relevance.
        """
        db = self._ensure_db()

        # Sanitise the query for FTS5 -- wrap each token in double-quotes so
        # special characters are treated as literals.
        safe_tokens = [f'"{token}"' for token in query.split() if token.strip()]
        if not safe_tokens:
            return []
        fts_query = " OR ".join(safe_tokens)

        cursor = await db.execute(
            """
            SELECT f.id, f.category, f.key, f.value, f.source,
                   f.created_at, f.updated_at
            FROM facts_fts fts
            JOIN facts f ON f.id = fts.rowid
            WHERE facts_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (fts_query, limit),
        )
        rows = await cursor.fetchall()
        return [self._row_to_dict(r) for r in rows]

    async def get_facts_by_category(
        self, category: str
    ) -> list[dict[str, Any]]:
        """Return all facts in the given *category*."""
        db = self._ensure_db()
        cursor = await db.execute(
            """
            SELECT id, category, key, value, source, created_at, updated_at
            FROM facts
            WHERE category = ?
            ORDER BY key
            """,
            (category,),
        )
        rows = await cursor.fetchall()
        return [self._row_to_dict(r) for r in rows]
