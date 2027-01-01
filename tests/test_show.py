from types import SimpleNamespace

import pytest

from dj import show
from dj.models import Track


def at(src: float, *lines: tuple[float, str]) -> tuple[str, str | None, bool] | None:
    an = SimpleNamespace(track=Track("a", "/none", "A", "X", lyrics=lines))
    got = show._lyric([{"id": "a", "src": src, "_an": an, "_voice": 1.0}])
    return got and (got["text"], got["next"], got["early"])


@pytest.mark.parametrize("gap", [3.0, 9.5, 11.0, 13.9, 14.5, 40.0])
def test_lyrics_never_blink_between_two_lines(gap: float) -> None:
    lines = ((1.0, "one"), (1.0 + gap, "two"), (4.0 + gap, "three"))
    seen = [at(1.0 + gap * k / 200, *lines) for k in range(201)]
    assert None not in seen
    assert seen[0] == ("one", "two", False) and seen[-1] == ("two", "three", False)


def test_next_line_moves_up_and_waits_in_a_long_gap() -> None:
    lines = ((1.0, "one"), (41.0, "two"))
    assert at(9.0, *lines) == ("one", "two", False)
    assert at(11.0, *lines) == ("two", None, True)
    assert at(41.0, *lines) == ("two", None, False)


def test_lyrics_leave_after_the_last_line_and_wait_for_the_first() -> None:
    assert at(0.0, (1.0, "one")) is None
    assert at(9.0, (1.0, "one")) == ("one", None, False)
    assert at(11.0, (1.0, "one")) is None
