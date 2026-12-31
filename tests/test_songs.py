from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from dj import songs

pytestmark = pytest.mark.unit
INFO = {"bpm": 120.0, "key": 14, "duration": 200.0, "sections": [[0, 8, "intro"]]}


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(songs, "FILE", tmp_path / "songs.db")
    monkeypatch.setattr(songs, "CACHE_DIR", tmp_path / "cache")
    return tmp_path


def old_song(home: Path, name: str, version: int = songs.VERSION) -> None:
    folder = home / "cache" / name
    folder.mkdir(parents=True)
    (folder / "info.json").write_text(json.dumps(INFO | {"version": version}))
    np.savez_compressed(folder / "data.npz", grid=np.arange(5.0))


def test_a_song_comes_back_as_it_was_stored() -> None:
    songs.put("x", INFO, {"grid": np.arange(9.0), "chroma": np.ones((9, 12), np.float32)})
    info, arrays = songs.get("x")
    assert info == INFO and set(arrays) == {"grid", "chroma"}
    assert np.array_equal(arrays["grid"], np.arange(9.0)) and arrays["chroma"].dtype == np.float32
    assert songs.known() == {"x": songs.Facts(120.0, 14)} and songs.duration("x") == 200.0


def test_a_song_nobody_learned_is_unknown() -> None:
    assert songs.known() == {} and songs.duration("x") is None
    with pytest.raises(KeyError):
        songs.get("x")


def test_songs_learned_before_the_database_are_taken_over(home: Path) -> None:
    old_song(home, "a")
    old_song(home, "outdated", songs.VERSION - 1)
    (home / "cache" / "broken").mkdir()
    (home / "cache" / "broken" / "info.json").write_text("{")
    assert set(songs.known()) == {"a"}
    info, arrays = songs.get("a")
    assert info == INFO and np.array_equal(arrays["grid"], np.arange(5.0))


def test_many_can_open_a_new_database_at_once(home: Path) -> None:
    for i in range(20):
        old_song(home, f"s{i}")
    with ThreadPoolExecutor(8) as pool:
        assert [len(k) for k in pool.map(lambda _: songs.known(), range(16))] == [20] * 16


def test_a_song_of_another_version_is_learned_again(home: Path) -> None:
    songs.put("x", INFO, {})
    with sqlite3.connect(home / "songs.db") as db:
        db.execute("UPDATE songs SET version = version - 1")
    assert songs.known() == {} and songs.duration("x") is None
