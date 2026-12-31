"""Shared immutable data types."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def track_id(path: str | Path) -> str:
    return hashlib.sha1(str(Path(path).absolute()).encode(), usedforsecurity=False).hexdigest()[:12]


@dataclass(frozen=True)
class Track:
    id: str
    path: str
    title: str
    artist: str
    album: str = ""
    genre: str = ""
    year: int | None = None
    duration: float = 0.0
    bpm: float | None = None
    key: str | None = None
    lyrics: tuple[tuple[float, str], ...] = ()
    phrases: tuple[tuple[float, str], ...] = ()
    source: str = "library"

    def card(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "artist": self.artist,
            "album": self.album,
            "genre": self.genre,
            "year": self.year,
            "duration": self.duration,
            "bpm": round(self.bpm, 1) if self.bpm else None,
            "key": self.key,
            "art": f"/art/{self.id}",
        }
