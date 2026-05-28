"""
database.py
~~~~~~~~~~~
SQLite3 persistence layer using asyncio-safe locking.

Design principles:
  - All DDL uses CREATE TABLE IF NOT EXISTS / ALTER TABLE ADD COLUMN IF MISSING.
  - Never drops or recreates tables on restart.
  - All writes go through an asyncio.Lock to serialise concurrent coroutines.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data records
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class UserRecord:
    user_id: str
    registered_display_name: str
    name_audio_path: str
    speaker_embedding: bytes | None
    registration_status: int    # 0 = unregistered / deactivated, 1 = active
    tts_enabled: int            # 0 = muted by user, 1 = enabled


@dataclass(slots=True)
class GuildSettings:
    guild_id: str
    bound_channel_id: str | None   # None → read all channels


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------


class Database:
    """Async-safe SQLite3 wrapper for the TTS bot."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a WAL-mode connection with row_factory, auto-commit or rollback."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _add_column_if_missing(
        self,
        conn: sqlite3.Connection,
        table_name: str,
        column_name: str,
        column_definition: str,
    ) -> None:
        """Idempotent ALTER TABLE ADD COLUMN."""
        columns = {row["name"] for row in conn.execute(f"PRAGMA table_info({table_name});")}
        if column_name not in columns:
            conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_definition};")
            logger.info("Added missing column '%s' to table '%s'.", column_name, table_name)

    # ------------------------------------------------------------------
    # Schema management
    # ------------------------------------------------------------------

    async def init_schema(self) -> None:
        """Create tables and ensure all columns exist. Safe to call on every startup."""
        async with self._lock:
            with self._connect() as conn:
                # ── users ──────────────────────────────────────────────────────
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        user_id                 TEXT    PRIMARY KEY,
                        registered_display_name TEXT    NOT NULL DEFAULT '',
                        name_audio_path         TEXT    NOT NULL DEFAULT '',
                        speaker_embedding       BLOB    NULL,
                        registration_status     INTEGER NOT NULL DEFAULT 0
                    );
                    """
                )
                # Backward-compat: add columns that may not exist in older databases
                self._add_column_if_missing(conn, "users", "tts_enabled",
                                            "INTEGER NOT NULL DEFAULT 1")
                self._add_column_if_missing(conn, "users", "registered_display_name",
                                            "TEXT NOT NULL DEFAULT ''")
                self._add_column_if_missing(conn, "users", "name_audio_path",
                                            "TEXT NOT NULL DEFAULT ''")
                self._add_column_if_missing(conn, "users", "speaker_embedding",
                                            "BLOB NULL")
                self._add_column_if_missing(conn, "users", "registration_status",
                                            "INTEGER NOT NULL DEFAULT 0")

                # ── guild_settings ─────────────────────────────────────────────
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS guild_settings (
                        guild_id        TEXT PRIMARY KEY,
                        bound_channel_id TEXT NULL
                    );
                    """
                )

        logger.info("Database schema initialised at '%s'.", self.path)

    # ------------------------------------------------------------------
    # User queries
    # ------------------------------------------------------------------

    async def get_user(self, user_id: str) -> UserRecord | None:
        async with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT user_id, registered_display_name, name_audio_path,
                           speaker_embedding, registration_status, tts_enabled
                    FROM users
                    WHERE user_id = ?;
                    """,
                    (user_id,),
                ).fetchone()
        return UserRecord(**dict(row)) if row else None

    async def get_active_users(self) -> list[UserRecord]:
        """Return all users with registration_status=1 and a non-empty embedding."""
        async with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT user_id, registered_display_name, name_audio_path,
                           speaker_embedding, registration_status, tts_enabled
                    FROM users
                    WHERE registration_status = 1
                      AND speaker_embedding IS NOT NULL
                      AND length(speaker_embedding) > 0;
                    """
                ).fetchall()
        return [UserRecord(**dict(row)) for row in rows]

    async def upsert_registered_user(
        self,
        user_id: str,
        display_name: str,
        name_audio_path: str,
        speaker_embedding: bytes,
    ) -> None:
        """Insert or update a fully-registered user record."""
        async with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO users (
                        user_id,
                        registered_display_name,
                        name_audio_path,
                        speaker_embedding,
                        registration_status,
                        tts_enabled
                    )
                    VALUES (?, ?, ?, ?, 1, 1)
                    ON CONFLICT(user_id) DO UPDATE SET
                        registered_display_name = excluded.registered_display_name,
                        name_audio_path         = excluded.name_audio_path,
                        speaker_embedding       = excluded.speaker_embedding,
                        registration_status     = 1;
                    """,
                    (user_id, display_name, name_audio_path, sqlite3.Binary(speaker_embedding)),
                )

    async def deactivate_user(self, user_id: str) -> None:
        """Set registration_status=0 (name changed or manual reset). Preserves all data."""
        async with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE users SET registration_status = 0 WHERE user_id = ?;",
                    (user_id,),
                )

    async def toggle_tts_enabled(self, user_id: str) -> int | None:
        """Flip tts_enabled for the user. Returns the new value, or None if not found."""
        async with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT tts_enabled FROM users WHERE user_id = ?;",
                    (user_id,),
                ).fetchone()
                if row is None:
                    return None
                new_value = 0 if int(row["tts_enabled"]) else 1
                conn.execute(
                    "UPDATE users SET tts_enabled = ? WHERE user_id = ?;",
                    (new_value, user_id),
                )
                return new_value

    # ------------------------------------------------------------------
    # Guild settings
    # ------------------------------------------------------------------

    async def get_guild_settings(self, guild_id: str) -> GuildSettings:
        """Return settings for a guild, inserting defaults if not present."""
        async with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT guild_id, bound_channel_id FROM guild_settings WHERE guild_id = ?;",
                    (guild_id,),
                ).fetchone()
                if row is None:
                    conn.execute(
                        "INSERT INTO guild_settings (guild_id, bound_channel_id) VALUES (?, NULL);",
                        (guild_id,),
                    )
                    return GuildSettings(guild_id=guild_id, bound_channel_id=None)
        return GuildSettings(**dict(row))

    async def set_bound_channel(self, guild_id: str, channel_id: str | None) -> None:
        """Set (or clear) the bound text channel for a guild."""
        async with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO guild_settings (guild_id, bound_channel_id)
                    VALUES (?, ?)
                    ON CONFLICT(guild_id) DO UPDATE SET
                        bound_channel_id = excluded.bound_channel_id;
                    """,
                    (guild_id, channel_id),
                )
