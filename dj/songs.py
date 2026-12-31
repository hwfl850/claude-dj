"""Everything found out about songs so far, in one small database.

Getting to know a song is slow, so it happens once: beats, key, sections, where the singing is. The sound itself
is not in here; it can always be made again from the music file.
"""

from __future__ import annotations

import io
import json
import sqlite3
import time
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from typing import Any, NamedTuple

import numpy as np

from .config import CACHE_DIR, DATA_DIR

FILE = DATA_DIR / "songs.db"
VERSION = 6  # songs of another version are learned again

TABLE = """CREATE TABLE songs (
    id TEXT PRIMARY KEY, version INTEGER NOT NULL, bpm REAL NOT NULL, key INTEGER NOT NULL,
    duration REAL NOT NULL, learned REAL NOT NULL, info TEXT NOT NULL, arrays BLOB NOT NULL
)"""
ADD = "INSERT OR REPLACE INTO songs VALUES (?, ?, ?, ?, ?, ?, ?, ?)"


class Facts(NamedTuple):
    """What the search for a next song needs to know about each one."""

    bpm: float
    key: int  # 0-11 tonic, +12 when minor


@contextmanager
def _open() -> Iterator[sqlite3.Connection]:
    FILE.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(FILE, timeout=20, isolation_level=None)) as db:
        if not db.execute("PRAGMA user_version").fetchone()[0]:
            db.execute("BEGIN IMMEDIATE")  # another process may be doing the same
            if not db.execute("PRAGMA user_version").fetchone()[0]:
                db.execute(TABLE)
                db.executemany(ADD, _from_files())
                db.execute("PRAGMA user_version = 1")
            db.execute("COMMIT")
        yield db


def _row(track_id: str, info: Mapping[str, Any], arrays: bytes, learned: float) -> tuple[Any, ...]:
    facts = (info["bpm"], info["key"], info["duration"])
    return (track_id, VERSION, *facts, learned, json.dumps(info), arrays)


def _from_files() -> Iterator[tuple[Any, ...]]:
    """Songs that were learned before there was a database."""
    for f in CACHE_DIR.glob("*/info.json"):
        try:
            info = json.loads(f.read_text())
            if info.pop("version") == VERSION:
                yield _row(f.parent.name, info, (f.parent / "data.npz").read_bytes(), f.stat().st_mtime)
        except (OSError, ValueError, KeyError):
            continue


def known() -> dict[str, Facts]:
    """Every song that has been learned."""
    with _open() as db:
        rows = db.execute("SELECT id, bpm, key FROM songs WHERE version = ?", (VERSION,))
        return {i: Facts(bpm, key) for i, bpm, key in rows}


def duration(track_id: str) -> float | None:
    """Seconds of a learned song, or None if it has not been learned."""
    with _open() as db:
        q = "SELECT duration FROM songs WHERE id = ? AND version = ?"
        row = db.execute(q, (track_id, VERSION)).fetchone()
    return row and row[0]


def get(track_id: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    with _open() as db:
        q = "SELECT info, arrays FROM songs WHERE id = ? AND version = ?"
        row = db.execute(q, (track_id, VERSION)).fetchone()
    if row is None:
        raise KeyError(track_id)
    with np.load(io.BytesIO(row[1])) as z:
        return json.loads(row[0]), dict(z)


def put(track_id: str, info: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> None:
    packed = io.BytesIO()
    np.savez_compressed(packed, **arrays)
    with _open() as db:
        db.execute(ADD, _row(track_id, info, packed.getvalue(), time.time()))
