"""Turns what is being heard into what the page draws."""

from __future__ import annotations

import bisect
import itertools
from typing import Any

import numpy as np

from . import bleep
from .analysis import ENV_HOP, Analysis, camelot
from .config import SR, STEMS
from .render import _at, deck_map, lane_curves
from .timeline import Segment, Timeline
from .transitions import BUILDERS, HARMONIC, Deck, Score

FFT = 4096
BANDS = 48


class Ring:
    """The last few seconds that were sent to the speakers."""

    def __init__(self, seconds: float = 3.0) -> None:
        self._x = np.zeros((int(seconds * SR), 2), np.float32)
        self._n = 0

    def push(self, block: np.ndarray) -> None:
        i = self._n % len(self._x)
        k = min(len(block), len(self._x) - i)
        self._x[i : i + k] = block[:k]
        self._x[: len(block) - k] = block[k:]
        self._n += len(block)

    def ending(self, ago: int, n: int) -> np.ndarray:
        """Mono, the n samples that ended `ago` samples before the newest."""
        idx = (self._n - ago - n + np.arange(n)) % len(self._x)
        return self._x[idx].mean(1)


_WINDOW = np.hanning(FFT).astype(np.float32)
_FREQ = np.fft.rfftfreq(FFT, 1 / SR)
_EDGES = np.searchsorted(_FREQ, np.geomspace(30, 16000, BANDS + 1))
_TILT = np.linspace(-6, 14, BANDS)  # music falls off with pitch; the picture should not


def spectrum(x: np.ndarray) -> tuple[list[float], float, float]:
    """(48 bands, rms, low), all 0..1."""
    mag = np.abs(np.fft.rfft(x * _WINDOW)) / (FFT / 4)
    peak = np.array([mag[a : max(b, a + 1)].max() for a, b in itertools.pairwise(_EDGES)])
    db = 20 * np.log10(peak + 1e-6) + _TILT
    bands = np.clip((db + 52) / 46, 0, 1)
    rms = float(np.clip(np.sqrt(np.mean(x[-2048:] ** 2)) * 3.2, 0, 1))
    return [round(float(v), 3) for v in bands], round(rms, 3), round(float(bands[2:9].max()), 3)


def card(an: Analysis) -> dict[str, Any]:
    """The tag card, corrected by what was actually measured."""
    return an.track.card() | {"bpm": round(an.bpm, 1), "key": an.camelot}


def song_info(deck: Deck) -> dict[str, Any]:
    an = deck.an
    return {
        "card": card(an),
        "sections": an.sections_json(),
        "hook": an.hook_json(),
        "shift": deck.semis,
        "play_bpm": round(an.bpm, 1),
    }


def transition_extra(score: Score) -> dict[str, Any]:
    """Heavy parts of a transition's picture, worked out once."""
    return {"lanes": lane_curves(score), "map": deck_map(score)}


def transition_info(seg: Segment, heard: int) -> dict[str, Any]:
    s = seg.score
    assert s is not None
    t0 = seg.start / SR
    return {
        "style": s.style,
        "label": s.label,
        "why": s.why,
        "start": round(t0, 3),
        "end": round(seg.end / SR, 3),
        "active": seg.start <= heard < seg.end,
        "bpm_from": round(s.a.an.bpm, 1),
        "bpm_to": round(s.b.an.bpm, 1),
        "key_from": camelot(s.a.key),
        "key_to": camelot(s.b.key),
        "shift": s.b.semis,
        # how well the keys agree says nothing about a mix in which only drums or effects overlap
        "score": (
            None
            if s.harmony is None or (s.style in BUILDERS and s.style not in HARMONIC)
            else round(float(np.clip(s.harmony, 0, 1)), 2)
        ),
        "stages": [
            {"at": round(t0 + float(np.interp(b, np.arange(s.beats + 1), s.times)), 2), "text": x}
            for b, x in s.stages
        ],
        "lanes": seg.extra["lanes"],
    }


def _env(an: Analysis, sec: float) -> np.ndarray:
    i = int(sec * SR / ENV_HOP)
    return an.env[i] if 0 <= i < len(an.env) else np.zeros(4, np.float32)


def _mapped(row: list[float | None], t: list[float], now: float) -> float | None:
    """Seconds into the song at `now` seconds into the transition, loops and jumps included."""
    i = min(max(bisect.bisect_right(t, now) - 1, 0), len(t) - 1)
    src = row[i]
    if src is None:
        return None
    rate = 1.0
    if i + 1 < len(t) and (after := row[i + 1]) is not None and t[i + 1] > t[i]:
        r = (after - src) / (t[i + 1] - t[i])
        rate = r if 0.3 < r < 3 else 1.0
    return src + (now - t[i]) * rate


def _decks(seg: Segment, heard: int) -> list[dict[str, Any]]:
    if seg.deck is not None:
        src = seg.src(heard)
        level = _env(seg.deck.an, src)
        rows = [("a", seg.deck.an, src, level, np.ones(4))]
    else:
        s = seg.score
        assert s is not None
        now = (heard - seg.start) / SR
        beat = float(np.interp(now, s.times, np.arange(s.beats + 1)))
        gains = {d: np.zeros(4) for d in "ab"}
        for c in s.clips:
            if c.at <= beat < c.at + c.n:
                g = np.array([_at(c.lanes[k], np.array([beat]))[0] for k in STEMS])
                gains[c.deck] = np.maximum(gains[c.deck], g)
        rows = []
        for role, deck in (("a", s.a), ("b", s.b)):
            at = _mapped(seg.extra["map"][role], seg.extra["map"]["t"], now)
            if at is not None:
                rows.append((role, deck.an, at, _env(deck.an, at), gains[role]))
    return [
        {
            "id": an.track.id,
            "role": role,
            "src": round(src, 3),
            "stems": {k: round(float(v), 3) for k, v in zip(STEMS, level * g)},
            "gain": round(float(min(g.max(), 1)), 3),
            "_an": an,
            "_voice": float(g[3]),
        }
        for role, an, src, level, g in rows
    ]


SUNG = 9.0  # seconds after which a line of lyrics has surely been sung


def _lyric(decks: list[dict[str, Any]]) -> dict[str, Any] | None:
    for d in sorted(decks, key=lambda d: -d["_voice"]):
        lines = d["_an"].track.lyrics
        if not lines or d["_voice"] < 0.3:
            continue
        i = bisect.bisect_right([t for t, _ in lines], d["src"] + 0.12) - 1
        if i < 0:
            continue
        last = i + 1 == len(lines)
        over = d["src"] - lines[i][0] > SUNG
        if over and last:
            continue
        # In a long gap the next line moves up and waits. In a short one this line stays until the next begins.
        early = over and lines[i + 1][0] - lines[i][0] > SUNG + 5
        i += early
        after = lines[i + 1][1] if i + 1 < len(lines) else None
        return {"id": d["id"], "n": i, "text": lines[i][1], "next": after or None, "early": early}
    return None


def frame(tl: Timeline, ring: Ring, latency: float, clean: bool = False) -> dict[str, Any] | None:
    """One picture of this instant, or None before anything has played."""
    late = int(latency * SR)
    heard = max(tl.pos - late, 0)
    seg = tl.at(heard) or (tl.chain[0] if tl.chain and heard < tl.chain[0].start else None)
    if seg is None:
        return None
    heard = max(heard, seg.start)
    beat = seg.beat(heard)
    bpm = 60 * SR / max((_when(seg, beat + 0.5) - _when(seg, beat - 0.5)), 1)
    decks = _decks(seg, heard)
    bands, rms, low = spectrum(ring.ending(late, FFT)) if tl.playing else ([0.0] * BANDS, 0.0, 0.0)
    fx: list[str] = []
    if seg.score is not None:
        here = beat - seg.beat0
        fx = list(dict.fromkeys(name for a, b, name in seg.score.tags if a <= here < b))
    lyric = _lyric(decks)
    if lyric and clean:
        lyric |= {k: bleep.mask(lyric[k]) for k in ("text", "next") if lyric[k]}
    return {
        "t": "f",
        "pos": round(heard / SR, 3),
        "bpm": round(bpm, 2),
        "beat": round(beat, 3),
        "bar_beat": round(beat % 4, 3),
        "bands": bands,
        "rms": rms,
        "low": low,
        "decks": [{k: v for k, v in d.items() if not k.startswith("_")} for d in decks],
        "fx": fx,
        "lyric": lyric,
    }


def _when(seg: Segment, beat: float) -> float:
    """Set sample of a set beat, near this segment."""
    b = beat - seg.beat0
    if seg.score is not None:
        t, n = seg.score.times, seg.score.beats
        if b < 0:
            return seg.start + b * (t[1] - t[0]) * SR
        if b > n:
            return seg.start + (t[-1] + (b - n) * (t[-1] - t[-2])) * SR
        return seg.start + float(np.interp(b, np.arange(n + 1), t)) * SR
    assert seg.deck is not None
    an = seg.deck.an
    return seg.start + (an.time(an.beat_at(seg.offset / SR) + b) - seg.offset / SR) * SR
