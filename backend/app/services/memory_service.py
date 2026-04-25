from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone

from app.utils.config import settings


class MemoryService:
    def __init__(self) -> None:
        self.db_path = settings.sqlite_path
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    model TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.commit()

    def store_message(self, session_id: str, role: str, content: str, model: str | None) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO messages (id, session_id, role, content, model, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    session_id,
                    role,
                    content,
                    model,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            connection.commit()

    def get_history(self, session_id: str, limit: int = 10) -> list[dict[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT role, content
                FROM messages
                WHERE session_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()

        return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]
