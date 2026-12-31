from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from dj import analysis, learn, songs
from dj.models import Track

pytestmark = pytest.mark.unit
TRACKS = [Track(i, f"/none/{i}", f"Song {i}", "Someone", duration=200.0) for i in "abc"]


@pytest.fixture
def learned(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    done = ["a"]

    def analyze(track: Track, keep: bool = True) -> None:
        assert not keep  # the separated sound would push out what the DJ is using
        if track.id == "b":
            raise ValueError("broken file")
        done.append(track.id)

    monkeypatch.setattr(songs, "known", lambda: dict.fromkeys(done))
    monkeypatch.setattr(analysis, "is_ready", done.__contains__)
    monkeypatch.setattr(analysis, "analyze", analyze)
    return done


def test_only_new_songs_are_learned_and_a_broken_one_is_skipped(learned: list[str]) -> None:
    assert learn.run(TRACKS, lambda: None) == (1, 1)
    assert learned == ["a", "c"]


def test_it_waits_until_the_computer_is_free(learned: list[str]) -> None:
    reasons = ["on battery", "on battery", None, None]
    rests: list[float] = []
    learn.run(TRACKS, lambda: reasons.pop(0), rests.append)
    assert len(rests) == 2 and learned == ["a", "c"]


@pytest.mark.parametrize(
    "playing, warming, following, busy",
    [
        (True, None, None, True),
        (True, None, {"status": "rendering"}, True),
        (True, None, {"status": "ready"}, False),
        (False, None, None, False),
        (False, "Getting ready", None, True),
    ],
)
def test_the_dj_comes_first(playing: bool, warming: str | None, following: Any, busy: bool) -> None:
    assert learn.dj_needs_the_computer({"playing": playing, "warming": warming, "next": following}) is busy


def test_only_one_learner_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(learn, "LOCK", tmp_path / "learn.pid")
    assert learn.active() is None
    lock = learn._lock()
    assert lock is not None and learn._lock() is None
    lock.write("4321")
    lock.flush()
    assert learn.active() == 4321
    lock.close()
    assert learn.active() is None
