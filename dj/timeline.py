"""What is playing when: a gapless chain of plain songs and rendered transitions.

The output thread calls `read`; everything else swaps in a new immutable chain.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .config import SR
from .transitions import Deck, Score

RAMP = int(0.03 * SR)


@dataclass(frozen=True, eq=False)
class Segment:
    """Audio from set sample `start` to `end`. A song (deck) or a transition (score)."""

    start: int
    end: int
    audio: np.ndarray = field(repr=False)  # int16 (n, 2)
    offset: int  # sample of `audio` heard at `start`
    beat0: float  # beats since the set began, at `start`
    deck: Deck | None = None
    score: Score | None = None
    extra: dict[str, Any] = field(default_factory=dict, repr=False)
    clean: bool = False  # swear words are covered in `audio`
    home: int | None = None  # beat of the song where a changed key returns to the original

    @property
    def leaving(self) -> Deck:
        """The song as it sounds at its end, where the next mix leaves it."""
        assert self.deck is not None
        return self.deck if self.home is None else Deck(self.deck.an)

    @property
    def natural_end(self) -> int:
        return self.start + len(self.audio) - self.offset

    def src(self, pos: float) -> float:
        """Seconds into the song at set sample `pos` (songs only)."""
        return (pos - self.start + self.offset) / SR

    def beat(self, pos: float) -> float:
        """Beats since the set began at set sample `pos`."""
        if self.score is not None:
            t = np.clip((pos - self.start) / SR, 0, self.score.times[-1])
            return self.beat0 + float(np.interp(t, self.score.times, np.arange(self.score.beats + 1)))
        assert self.deck is not None
        an = self.deck.an
        return self.beat0 + an.beat_at(self.src(pos)) - an.beat_at(self.offset / SR)


def song(
    deck: Deck,
    audio: np.ndarray,
    start: int,
    at_beat: float,
    beat0: float,
    clean: bool = False,
    home: int | None = None,
) -> Segment:
    """A song that enters on one of its beats and plays to its end."""
    offset = max(round(deck.an.time(at_beat) * SR), 0)
    end = start + max(min(len(audio), round((deck.an.last_sound + 0.5) * SR)) - offset, 1)
    return Segment(start, end, audio, offset, beat0, deck=deck, clean=clean, home=home)


class Timeline:
    def __init__(self) -> None:
        self._chain: tuple[Segment, ...] = ()
        self._lock = threading.Lock()  # guards swaps against the reader
        self.pos = 0  # next sample to be handed to the outputs
        self.playing = False
        self.dry = False  # wanted to play but had nothing
        self._level = 0.0

    @property
    def chain(self) -> tuple[Segment, ...]:
        return self._chain

    def at(self, pos: int) -> Segment | None:
        for s in reversed(self._chain):
            if s.start <= pos:
                return s if pos < s.end else None
        return None

    @property
    def tail(self) -> Segment | None:
        """The song a next transition must leave from. During a mix, the one coming in."""
        chain, pos = self._chain, self.pos
        i = next((i for i in range(len(chain) - 1, -1, -1) if chain[i].start <= pos), None)
        if i is None:
            return None
        if chain[i].score is not None:
            i += 1
        return chain[i] if i < len(chain) else None

    def cue(self, deck: Deck, audio: np.ndarray, at_beat: float, clean: bool = False) -> Segment:
        """Start a song right now (first song, or rescue when the mix ran dry)."""
        with self._lock:
            last = self._chain[-1] if self._chain else None
            beat0 = float(np.ceil(last.beat(self.pos) / 4) * 4) if last else 0.0
            kept = tuple(replace(s, end=min(s.end, self.pos)) for s in self._chain if s.start < self.pos)
            seg = song(deck, audio, self.pos, at_beat, beat0, clean)
            self._chain = (*kept[-4:], seg)
            self.dry = False
        return seg

    def splice(
        self,
        base: Segment,
        score: Score,
        mix: np.ndarray,
        body_b: np.ndarray,
        extra: dict[str, Any],
        margin: float = 0.3,
        clean: bool = False,
        home: int | None = None,
    ) -> Segment | None:
        """Put a transition after `base`. None if its start has already gone by."""
        an = score.a.an
        start = base.start - base.offset + round(an.time(score.a_start) * SR)
        with self._lock:
            i = next(
                (i for i, s in enumerate(self._chain) if s.start == base.start and s.deck is base.deck), None
            )
            if i is None or start < self.pos + margin * SR or start <= base.start:
                return None
            if i + 1 < len(self._chain) and self._chain[i + 1].start <= self.pos + 0.05 * SR:
                return None  # the earlier plan is already sounding
            a = replace(self._chain[i], end=start)
            t = Segment(start, start + len(mix), mix, 0, a.beat(start), score=score, extra=extra, clean=clean)
            b = song(score.b, body_b, t.end, score.b_end, t.beat0 + score.beats, clean, home)
            self._chain = (*self._chain[max(i - 3, 0) : i], a, t, b)
        return t

    def swap(self, old: Segment, audio: np.ndarray, clean: bool) -> bool:
        """Change what a segment sounds like without moving anything, even while it plays."""
        n = len(old.audio)
        audio = audio[:n] if len(audio) >= n else np.pad(audio, ((0, n - len(audio)), (0, 0)))
        with self._lock:
            for i, s in enumerate(self._chain):
                if s.start == old.start and s.deck is old.deck and s.score is old.score:
                    new = replace(s, audio=audio, clean=clean)
                    self._chain = (*self._chain[:i], new, *self._chain[i + 1 :])
                    return True
        return False

    def unsplice(self, base: Segment) -> None:
        """Drop a planned transition that has not begun."""
        with self._lock:
            for i, s in enumerate(self._chain):
                later = self._chain[i + 1 :]
                if s.start == base.start and later and later[0].start > self.pos + 0.05 * SR:
                    end = min(s.natural_end, s.start + round((s.deck.an.last_sound + 0.5) * SR) - s.offset)
                    self._chain = (*self._chain[:i], replace(s, end=end))
                    return

    def read(self, n: int) -> np.ndarray:
        """The next n samples as float32. Pausing fades instead of clicking."""
        out = np.zeros((n, 2), np.float32)
        want = 1.0 if self.playing else 0.0
        if want == 0 and self._level == 0:
            return out
        with self._lock:
            got = 0
            while got < n:
                s = self.at(self.pos)
                if s is None:
                    self.dry = True
                    break
                m = min(n - got, s.end - self.pos)
                i = self.pos - s.start + s.offset
                piece = s.audio[i : i + m]
                out[got : got + len(piece)] = piece
                got += m
                self.pos += m
        out /= 32767.0
        if self._level != want or want == 0:
            step = np.arange(1, n + 1) / RAMP
            g = np.clip(self._level + (step if want else -step), 0, 1)
            out *= g[:, None].astype(np.float32)
            self._level = float(g[-1])
        return out
