from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pytest

from dj import bleep, cli
from dj.bleep import Word
from dj.config import SR
from dj.models import Track
from dj.settings import Settings

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "word", ["fuck", "Fuckin'", "motherfucker,", "BITCH", "ass", "badass", "sh*t", "f**k", "hoes", "goddamn"]
)
def test_swear_words_are_found(word: str) -> None:
    assert bleep.is_bad(word)


@pytest.mark.parametrize(
    "word",
    ["hell", "damn", "ho", "hey", "class", "pass", "glass", "bass", "grass", "cocktail", "peacock", "assume",
     "Dixie", "shut", "ship", "snigger", "Scunthorpe", "shiitake", "hoe-down", "*", "**", "I'm", ""],
)  # fmt: skip
def test_innocent_words_are_left_alone(word: str) -> None:
    assert not bleep.is_bad(word)


def test_page_line_is_starred() -> None:
    assert bleep.mask("What the fuck, that's my shit") == "What the f***, that's my s***"


def test_pieces_become_words() -> None:
    got = bleep.join([" he", "llo", " you"], [0.0, 0.2, 0.5], [0.2, 0.2, 0.3], 10)
    assert [(w.text, round(w.start, 2), round(w.end, 2)) for w in got] == [
        ("hello", 10.0, 10.4),
        ("you", 10.5, 10.8),
    ]


def test_heard_word_is_covered_once() -> None:
    heard = [Word(10, 10.2, "oh"), Word(10.4, 10.6, "shit"), Word(11.2, 11.4, "yeah")]
    (span,) = bleep.spans_of(heard, ((10.0, "oh shit yeah"),), 60)
    assert span[0] < 10.4 and 10.7 < span[1] < 11.2


def test_missed_word_is_placed_from_the_lyrics() -> None:
    heard = [Word(10, 10.3, "all"), Word(10.4, 10.6, "of"), Word(10.7, 10.9, "this"), Word(12, 12.3, "again")]
    (span,) = bleep.spans_of(heard, ((10.0, "all of this shit again"), (14.0, "next")), 60)
    assert span[0] < 11.0 and span[1] > 11.9


def test_only_the_word_is_replaced() -> None:
    x = np.random.default_rng(1).normal(0, 0.1, (3 * SR, 2)).astype(np.float32)
    y = bleep.cover(x, 20.0, [(21.0, 21.5)])
    assert np.array_equal(y[:SR], x[:SR]) and np.array_equal(y[int(1.5 * SR) :], x[int(1.5 * SR) :])
    mid = y[int(1.1 * SR) : int(1.4 * SR), 0]
    peak = np.fft.rfftfreq(len(mid), 1 / SR)[np.abs(np.fft.rfft(mid)).argmax()]
    assert abs(peak - bleep.TONE) < 5
    assert np.abs(mid).max() < 0.17


def test_a_beep_cut_in_two_is_seamless() -> None:
    x = np.zeros((2 * SR, 2), np.float32)
    whole = bleep.cover(x, 0, [(0.5, 1.5)])
    halves = np.concatenate([bleep.cover(x[:SR], 0, [(0.5, 1.5)]), bleep.cover(x[SR:], 1, [(0.5, 1.5)])])
    assert np.allclose(whole, halves, atol=1e-6)


def test_lyrics_are_enough_when_listening_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object) -> list[Word]:
        raise FileNotFoundError("not installed")

    monkeypatch.setattr(bleep, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(bleep, "listen", fail)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with_words = Track("a", "/none", "A", "X", lyrics=((5.0, "oh shit"), (8.0, "la")))
    assert len(bleep.prepare(with_words, 60)) == 1 and bleep.known("a")
    with pytest.raises(RuntimeError, match="couldn't check"):
        bleep.prepare(Track("b", "/none", "B", "X"), 60)
    monkeypatch.setattr(bleep, "listen", lambda *_: [Word(1, 1.2, "la")])  # installed later: listens again
    assert bleep.prepare(Track("b", "/none", "B", "X"), 60) == []


@pytest.mark.parametrize("word, want", [("on", True), ("true", True), ("off", False), ("false", False)])
def test_the_command_line_takes_on_and_off(word: str, want: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, bool]] = []
    monkeypatch.setattr(cli, "call", lambda _, data: sent.append(data) or data)
    cli.change(argparse.Namespace(pairs=[f"bleep={word}"]))
    assert sent == [{"bleep": want}]


def test_a_switch_says_what_it_accepts() -> None:
    with pytest.raises(ValueError, match="on or off"):
        Settings().changed({"bleep": "maybe"})
