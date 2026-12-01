"""
SQLite Connection and Schema Management for Local Authentication History.
Privacy-first: Stores structured authentication metadata only (no raw video or face crops).
"""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS authentication_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    predicted_result TEXT NOT NULL,
    confidence REAL NOT NULL,
    live_prob REAL NOT NULL DEFAULT 0.0,
    spoof_prob REAL NOT NULL DEFAULT 0.0,
    model_name TEXT NOT NULL,
    checkpoint_name TEXT NOT NULL DEFAULT '',
    authentication_status TEXT NOT NULL,
    processing_time_ms REAL NOT NULL DEFAULT 0.0,
    details_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_auth_history_timestamp
    ON authentication_history(timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_auth_history_result
    ON authentication_history(predicted_result);
"""


class DatabaseManager:
    """Manages local SQLite database initialization and thread-safe connections."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def set_db_path(self, db_path: str | Path) -> None:
        """Switches active SQLite database file path and ensures schema exists."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Context manager returning a SQLite connection with Row factory and commit/rollback."""
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        """Creates required tables and indexes if they do not exist."""
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
