"""Inspect SQLite index IDs without opening a writable connection."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from core.vector_index import INDEX_FILE


class IndexReadError(Exception):
    """The existing index metadata cannot be safely inspected."""


def read_index_metadata_ids(path: Path) -> set[str]:
    """Read the prompt collection's IDs without running the vector backend."""
    db = path / INDEX_FILE
    sidecars = (Path(f"{db}-wal"), Path(f"{db}-journal"))
    try:
        if not db.is_file() or db.is_symlink():
            raise IndexReadError("Index metadata is missing")
        if any(item.exists() and item.stat().st_size for item in sidecars):
            raise IndexReadError("Index metadata has pending journal data")
        uri = db.resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True, timeout=1)) as connection:
            connection.execute("PRAGMA trusted_schema = OFF")
            row = connection.execute(
                "SELECT seeded FROM collections WHERE name = ?", ("prompt_manager",)
            ).fetchone()
            if row is None:
                raise IndexReadError("Expected collection is missing")
            rows = connection.execute(
                "SELECT id FROM vectors WHERE collection = ?", ("prompt_manager",)
            ).fetchall()
        if any(item.exists() and item.stat().st_size for item in sidecars):
            raise IndexReadError("Index metadata changed during inspection")
        ids = [row[0] for row in rows]
        if any(not isinstance(value, str) or not value for value in ids):
            raise IndexReadError("Index metadata contains invalid identifiers")
        if len(ids) != len(set(ids)):
            raise IndexReadError("Index metadata contains duplicate identifiers")
        return set(ids)
    except (sqlite3.Error, OSError, ValueError, TypeError) as exc:
        raise IndexReadError("Existing index metadata cannot be read") from exc
