"""Local SQLite index for prompt embeddings."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from heapq import nsmallest
from math import hypot
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence

    from models.prompt_model import Prompt

INDEX_FILE = "prompt_vectors.sqlite3"


class VectorIndexError(Exception):
    """Raised when an index operation cannot complete."""


class ClientAPI(Protocol):
    """Collection factory accepted by the prompt manager."""

    def get_or_create_collection(self, name: str, **kwargs: Any) -> Any:
        """Return the requested collection."""
        ...


class SQLiteIndexClient:
    """Open a local SQLite database containing the prompt vector collections."""

    def __init__(self, path: str | Path) -> None:
        """Initialize the index schema if needed."""
        directory = Path(path)
        self.path = directory / INDEX_FILE
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise VectorIndexError("Cannot create vector index directory.") from exc
        with _connection(self.path) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS collections (name TEXT PRIMARY KEY, seeded INTEGER)"
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS vectors (
                    collection TEXT NOT NULL,
                    id TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    document TEXT,
                    metadata TEXT NOT NULL,
                    PRIMARY KEY (collection, id)
                )
                """
            )

    def get_or_create_collection(self, name: str, **_: Any) -> SQLiteCollection:
        """Return a named collection, creating it if it is absent."""
        with _connection(self.path) as db:
            db.execute(
                "INSERT INTO collections VALUES (?, 0) ON CONFLICT(name) DO NOTHING",
                (name,),
            )
        return SQLiteCollection(self.path, name)

    def delete_collection(self, name: str) -> None:
        """Clear a collection without reimporting the old vectors on restart."""
        SQLiteCollection(self.path, name).delete()

    def needs_seed(self, name: str) -> bool:
        """Return whether this collection has finished its one-time catalog import."""
        with _connection(self.path) as db:
            row = db.execute("SELECT seeded FROM collections WHERE name = ?", (name,)).fetchone()
            return row is not None and not bool(row[0])

    def seed_collection(self, name: str, prompts: Iterable[Prompt]) -> None:
        """Populate a new index from embeddings already in the prompt catalog."""
        with _connection(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT seeded FROM collections WHERE name = ?", (name,)).fetchone()
            if row is None or row[0]:
                return
            db.executemany(
                "INSERT INTO vectors VALUES (?, ?, ?, ?, ?) ON CONFLICT(collection, id) DO NOTHING",
                (
                    (
                        name,
                        str(prompt.id),
                        json.dumps(list(prompt.ext4)),
                        prompt.document,
                        json.dumps(prompt.to_metadata()),
                    )
                    for prompt in prompts
                    if prompt.ext4
                ),
            )
            db.execute("UPDATE collections SET seeded = 1 WHERE name = ?", (name,))


@contextmanager
def _connection(path: Path) -> Iterator[sqlite3.Connection]:
    try:
        with closing(sqlite3.connect(path)) as db, db:
            yield db
    except sqlite3.Error as exc:
        raise VectorIndexError("SQLite vector index operation failed.") from exc


class SQLiteCollection:
    """Expose the prompt manager's collection operations over SQLite."""

    def __init__(self, path: Path, name: str) -> None:
        """Use the named collection in an initialized database."""
        self._path = path
        self._name = name

    def count(self) -> int:
        """Count vectors in this collection."""
        with _connection(self._path) as db:
            return int(
                db.execute(
                    "SELECT count(*) FROM vectors WHERE collection = ?", (self._name,)
                ).fetchone()[0]
            )

    def upsert(
        self,
        *,
        ids: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        documents: Sequence[str | None] | None = None,
        metadatas: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        """Write all vectors in one transaction."""
        documents = [None] * len(ids) if documents is None else documents
        metadatas = [{} for _ in ids] if metadatas is None else metadatas
        with _connection(self._path) as db:
            db.executemany(
                """
                INSERT INTO vectors VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(collection, id) DO UPDATE SET
                    embedding = excluded.embedding,
                    document = excluded.document,
                    metadata = excluded.metadata
                """,
                (
                    (self._name, identifier, json.dumps(list(vector)), doc, json.dumps(meta))
                    for identifier, vector, doc, meta in zip(
                        ids, embeddings, documents, metadatas, strict=True
                    )
                ),
            )

    add = upsert

    def delete(self, *, ids: Sequence[str] | None = None, where: object = None) -> None:
        """Delete the specified IDs or clear the current collection."""
        if where:
            raise VectorIndexError("Filtered index deletion is unsupported.")
        with _connection(self._path) as db:
            if ids is None:
                db.execute("DELETE FROM vectors WHERE collection = ?", (self._name,))
            else:
                db.executemany(
                    "DELETE FROM vectors WHERE collection = ? AND id = ?",
                    [(self._name, identifier) for identifier in ids],
                )

    def get(self, *, ids: Sequence[str] | None = None, limit: int | None = None) -> dict[str, Any]:
        """Read index documents and metadata."""
        rows = self._rows()
        if ids is not None:
            requested = set(ids)
            rows = [row for row in rows if row[0] in requested]
        rows = rows[:limit]
        return {
            "ids": [row[0] for row in rows],
            "documents": [row[2] for row in rows],
            "metadatas": [json.loads(row[3]) for row in rows],
        }

    def peek(self, *, limit: int = 10) -> dict[str, Any]:
        """Read a small sample of this collection."""
        return self.get(limit=limit)

    def query(
        self,
        *,
        query_embeddings: Sequence[Sequence[float]],
        n_results: int,
        where: Mapping[str, Any] | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        """Find vectors by cosine distance and optional metadata equality."""
        entries: list[tuple[str, list[float], str | None, dict[str, Any]]] = []
        for identifier, vector_text, document, meta in self._rows():
            metadata = cast("dict[str, Any]", json.loads(meta))
            if _matches(metadata, where):
                vector = cast("list[float]", json.loads(vector_text))
                entries.append((identifier, vector, document, metadata))
        result: dict[str, list[list[Any]]] = {
            key: [] for key in ("ids", "documents", "metadatas", "distances")
        }
        for query in query_embeddings:
            norm = hypot(*query)
            matches = nsmallest(
                n_results,
                (
                    (_distance(query, norm, vector), identifier, document, metadata)
                    for identifier, vector, document, metadata in entries
                    if len(query) == len(vector)
                ),
                key=lambda row: (row[0], row[1]),
            )
            if entries and not matches and all(len(query) != len(row[1]) for row in entries):
                raise VectorIndexError("Embedding dimension does not match the index.")
            result["ids"].append([item[1] for item in matches])
            result["documents"].append([item[2] for item in matches])
            result["metadatas"].append([item[3] for item in matches])
            result["distances"].append([item[0] for item in matches])
        return result

    def _rows(self) -> list[tuple[str, str, str | None, str]]:
        with _connection(self._path) as db:
            return cast(
                "list[tuple[str, str, str | None, str]]",
                db.execute(
                    "SELECT id, embedding, document, metadata FROM vectors WHERE collection = ?",
                    (self._name,),
                ).fetchall(),
            )


def _distance(query: Sequence[float], norm: float, vector: Sequence[float]) -> float:
    product = norm * hypot(*vector)
    if not product:
        return 1.0
    similarity = sum(a * b for a, b in zip(query, vector, strict=True)) / product
    return 1.0 - min(1.0, max(-1.0, similarity))


def _matches(metadata: Mapping[str, Any], where: Mapping[str, Any] | None) -> bool:
    if not where:
        return True
    for key, expected in where.items():
        if key in {"$and", "$or"}:
            matches = (_matches(metadata, clause) for clause in expected)
            if not (all(matches) if key == "$and" else any(matches)):
                return False
        elif isinstance(expected, dict) and "$eq" in expected:
            if metadata.get(key) != expected["$eq"]:
                return False
        elif metadata.get(key) != expected:
            return False
    return True


def delete_existing_vector(db_path: Path, name: str, identifier: str) -> bool:
    """Delete a vector from an existing database without bootstrapping an index."""
    uri = db_path.resolve().as_uri() + "?mode=rw"
    with closing(sqlite3.connect(uri, uri=True)) as db, db:
        return (
            db.execute(
                "DELETE FROM vectors WHERE collection = ? AND id = ?",
                (name, identifier),
            ).rowcount
            > 0
        )
