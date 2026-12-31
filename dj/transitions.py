"""The transition repertoire.

A transition is written as a `Score`: clips of two songs' stems placed on one shared beat
grid, plus effects. Builders below compose scores; `render.py` turns them into sound.
Beats are counted from the start of the transition. The incoming song ("b") always owns the
last beats alone, so the page and the player can continue with the plain song afterwards.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .analysis import Analysis, camelot, parse_camelot
from .config import STEMS

Env = tuple[tuple[float, float], ...]  # (beat, value) breakpoints
ON: Env = ((0, 1.0),)
OFF: Env = ((0, 0.0),)
TAIL = 4  # beats of plain incoming song at the end, under dying echoes


@dataclass(frozen=True, eq=False)
class Deck:
    an: Analysis
    semis: int = 0

    @property
    def key(self) -> int:
        k = self.an.key
        return (k % 12 + self.semis) % 12 + (12 if k >= 12 else 0)

    @property
    def keys(self) -> set[int]:
        """The key, and the one in the file's tags if that is different: then nobody can be sure."""
        tag = parse_camelot(self.an.track.key)
        return (
            {self.key} if tag is None else {self.key, (tag % 12 + self.semis) % 12 + (12 if tag >= 12 else 0)}
        )

    def chroma(self, which: str, src: np.ndarray) -> np.ndarray:
        c = getattr(self.an, which)
        c = c[np.clip(np.round(src).astype(int), 0, len(c) - 1)]
        return np.roll(c, self.semis, axis=1)

    def loud(self, stem: str, start: float, n: float) -> float:
        a, b = int(max(start, 0)), int(max(start + n, 1))
        s = self.an.stem_db[a:b, STEMS.index(stem)]
        return float(np.mean(s)) if len(s) else -100.0

    def sings(self, start: float, n: float) -> float:
        s = self.an.vocal_on[int(max(start, 0)) : int(max(start + n, 1))]
        return float(np.mean(s)) if len(s) else 0.0

    def groove(self, start: float, n: float) -> float:
        """0..1: how much of the song's full beat is playing here."""
        full = np.percentile(self.an.stem_db[:, 0], 85)
        return float(np.clip((self.loud("drums", start, n) - full + 15) / 12, 0, 1))


@dataclass(frozen=True)
class Clip:
    deck: str
    src: float  # beat index in the song
    at: float  # beat in the transition
    n: float  # length in transition beats
    lanes: dict[str, Env]
    hp: Env | None = None
    lp: Env | None = None
    echo: Env | None = None  # send level
    echo_beats: float = 0.75
    verb: Env | None = None
    stop: float = 0.0  # turntable stop over the last beats


@dataclass(frozen=True)
class Fx:
    kind: str  # riser | impact | chord
    at: float
    n: float
    level: float = 1.0
    notes: tuple[int, ...] = ()


@dataclass(frozen=True, eq=False)
class Score:
    style: str
    label: str
    why: str
    a: Deck
    b: Deck
    a_start: float  # beat of a where the transition begins
    b_end: float  # beat of b where plain playback continues
    times: np.ndarray  # seconds of each beat, len = beats + 1
    step: float  # beats of b per transition beat (2 or .5 when half/double time)
    clips: tuple[Clip, ...]
    fx: tuple[Fx, ...] = ()
    stages: tuple[tuple[float, str], ...] = ()
    harmony: float | None = None
    entry_label: str = "chorus"
    tags: tuple[tuple[float, float, str], ...] = field(default=())  # (from, to, effect name)

    @property
    def beats(self) -> int:
        return len(self.times) - 1


@dataclass(frozen=True, eq=False)
class Pair:
    """Everything a builder needs to know about moving from a to b."""

    a: Deck
    b: Deck
    exit: int  # phrase end in a (downbeat)
    entry: int  # where b should land (downbeat)
    entry_label: str
    step: float
    stretch: float  # tempo ratio after half/double-time matching, 1 = same
    harmony: float

    @property
    def pickup(self) -> float:
        s = self.b.an.hook if self.entry == self.b.an.hook.start else None
        s = s or next((q for q in self.b.an.sections if q.start == self.entry), None)
        return min(s.pickup, 2.2) if s and s.pickup > 0.12 else 0.0


SCALE = np.array([0, 2, 4, 5, 7, 9, 11])


def key_match(a: int, b: int) -> float:
    """1: the same key, 0.95: its relative minor or major, 0.3 or less: a voice or melody over the other song is off.

    DJs call the neighbours on the key wheel (8A and 9A) a match. That is fine for one song after the other, but not
    for singing one over the other.
    """
    ca, cb = camelot(a), camelot(b)
    na, nb, la, lb = int(ca[:-1]), int(cb[:-1]), ca[-1], cb[-1]
    d = min((na - nb) % 12, (nb - na) % 12)
    if la == lb:
        return {0: 1.0, 1: 0.3, 2: 0.2}.get(d, 0.1)
    if d == 0:
        return 0.95
    return 0.2 if d == 1 else 0.1


SAFE_HARMONY = 0.68  # below this, nobody sings over the other song's music


def in_key(notes: np.ndarray, key: int) -> float:
    """0..1: how much of this singing (beats, 12) uses notes of the key. The right key is usually above 0.7."""
    root = (key % 12 + (0 if key < 12 else 3)) % 12
    power = np.square(notes).sum(0)
    total = float(power.sum())
    return float(power[(root + SCALE) % 12].sum()) / total if total > 1e-12 else 1.0


def harmony(a: Deck, b: Deck, sa: np.ndarray, sb: np.ndarray) -> float:
    """0..1: can b be sung over a around here? How the keys relate, and whether each voice fits the other's key.

    Tried on real songs, notes in key find the right pitch about twice as often as comparing chords beat by beat.
    """
    fit = min(in_key(b.chroma("vocal", sb), a.key), in_key(a.chroma("vocal", sa), b.key) + 0.1)
    match = min(key_match(x, y) for x in a.keys for y in b.keys)
    return 0.6 * match + 0.4 * float(np.clip((fit - 0.45) / 0.3, 0, 1))


def voice_over(s: Score) -> float | None:
    """0..1: the worst fit of one song's voice over the other's music, on the beats where a mix really does that.

    None if it never does.
    """
    at = np.arange(s.beats) + 0.5
    decks = {"a": (s.a, 1.0), "b": (s.b, s.step)}
    voice = {d: np.zeros((s.beats, 12)) for d in decks}
    music = {d: np.zeros(s.beats) for d in decks}
    for c in s.clips:
        deck, step = decks[c.deck]
        t = at - c.at
        on = (t >= 0) & (t < c.n)
        level = {k: np.interp(at, *zip(*env, strict=True)) * on for k, env in c.lanes.items()}
        voice[c.deck] += deck.chroma("vocal", c.src + t * step) * level["vocals"][:, None]
        music[c.deck] = np.maximum(music[c.deck], np.maximum(level["bass"], level["other"]))
    fits = []
    for d, o in (("a", "b"), ("b", "a")):
        clash = (music[o] > 0.3) & (music[o] >= music[d]) & (voice[d].sum(1) > 0)
        if clash.sum() >= 4:
            fits.append(in_key(voice[d][clash], decks[o][0].key))
    return min(fits, default=None)


def sung_fit(s: Score) -> float:
    fit = voice_over(s)
    return 1.0 if fit is None else fit


# --- helpers ----------------------------------------------------------------


def lanes(**kw: Env) -> dict[str, Env]:
    base = kw.pop("rest", OFF)
    return {s: kw.get(s, base) for s in STEMS}


def ramp(b0: float, b1: float, v0: float = 0.0, v1: float = 1.0) -> Env:
    return ((b0, v0), (b1, v1))


def grid(p: Pair, a0: float, b_end: float, n: int, hold_a: float, hold_b: float) -> np.ndarray:
    """Beat times that start at a's exact tempo and end at b's exact tempo.

    In between the speed glides one way. Following every beat of both songs
    would copy a live drummer's drift onto whatever else is playing.
    """
    k = np.arange(n)
    b0 = b_end - n * p.step
    pa = np.array([p.a.an.time(a0 + i + 1) - p.a.an.time(a0 + i) for i in k])
    pb = np.array([p.b.an.time(b0 + (i + 1) * p.step) - p.b.an.time(b0 + i * p.step) for i in k])
    first, last = min(int(np.ceil(hold_a)), n), max(int(n - hold_b), 0)
    near = max(a0 - 8, 0)
    ta = (p.a.an.time(a0 + max(first, 1)) - p.a.an.time(near)) / (a0 + max(first, 1) - near)
    tb = float(pb[last : last + 8].mean()) if last < n else float(pb[-1])
    span = max(n - hold_a - hold_b, 1e-6)
    w = np.clip((k + 0.5 - hold_a) / span, 0, 1)
    w = w * w * (3 - 2 * w)
    beat = ta ** (1 - w) * tb**w
    beat = np.where(k < first, pa, np.where(k >= last, pb, beat))
    return np.concatenate([[0], np.cumsum(beat)])


def _names(p: Pair) -> tuple[str, str]:
    return p.a.an.track.title.split(" (")[0], p.b.an.track.title.split(" (")[0]


def _shift_text(p: Pair) -> str:
    if not p.b.semis:
        return ""
    way = "up" if p.b.semis > 0 else "down"
    s = "" if abs(p.b.semis) == 1 else "s"
    return f", with {_names(p)[1]} moved {way} {abs(p.b.semis)} semitone{s} to fit"


def _bars(n: float) -> str:
    b = round(n / 4)
    return "1 bar" if b == 1 else f"{b} bars"


def _land(p: Pair, at: float, tail: int = TAIL, pre: bool = True) -> list[Clip]:
    """b in full from `at`, its sung pickup sneaking in just before."""
    out = [Clip("b", p.entry, at, tail, lanes(rest=ON))]
    if pre and p.pickup:
        n = p.pickup / p.step
        out.append(Clip("b", p.entry - p.pickup, at - n, n, lanes(vocals=ON)))
    return out


# --- builders ---------------------------------------------------------------


def acapella_drop(p: Pair) -> Score | None:
    """b's build-up vocals ride a's chorus beat, then b's own chorus drops."""
    if abs(p.stretch - 1) > 0.16 or p.harmony < 0.66:
        return None
    n = (
        32
        if p.exit >= 40 and p.entry >= 32 * p.step and p.b.sings(p.entry - 32 * p.step, 32 * p.step) > 0.6
        else 16
    )
    lead = n * p.step
    if p.entry < lead or p.exit < n + 4 or p.b.sings(p.entry - lead, lead) < 0.55:
        return None
    if p.a.groove(p.exit - n, n) < 0.45:
        return None
    a, b = _names(p)
    inst = ((0, 1.0), (n - 0.55, 1.0), (n - 0.5, 0.0))
    t = grid(p, p.exit, p.entry + TAIL * p.step, n + TAIL, 2, TAIL + 1)
    clips = [
        Clip(
            "a",
            p.exit - n,
            0,
            n,
            lanes(drums=inst, bass=inst, other=((0, 1.0), (n - 4, 0.95), (n - 0.5, 0.35))),
            hp=((0, 20), (n - 4, 20), (n - 0.5, 160)),
        ),
        Clip("a", p.exit - 1, -0.0, 0.5, lanes(vocals=((0, 0.0),)), echo=OFF),
        Clip(
            "b",
            p.entry - lead,
            0,
            n,
            lanes(vocals=((0, 0.0), (0.1, 1.0)), other=ramp(n - 8, n, 0, 0.7)),
            hp=((0, 110), (n, 110)),
            verb=((0, 0.10), (n - 4, 0.14), (n, 0.3)),
        ),
        Clip("b", p.entry, n, TAIL, lanes(rest=ON)),
    ]
    return Score(
        "acapella_drop",
        "Acapella into the drop",
        f"{b}'s vocals sit on {a}'s chorus chords, so I sing {b} over {a}'s beat, then let the real {p.entry_label} hit{_shift_text(p)}.",
        p.a,
        p.b,
        p.exit,
        p.entry + TAIL * p.step,
        t,
        p.step,
        tuple(clips),
        (Fx("riser", n - 8, 8, 0.8), Fx("impact", n, 4, 0.8)),
        ((0, f"{b} vocals over the {a} beat"), (n - 8, "Build"), (n, f"{b} drops")),
        p.harmony,
        p.entry_label,
        ((n - 8, n, "filter"), (n - 8, n, "riser")),
    )


def beat_switch(p: Pair) -> Score | None:
    """a keeps singing its chorus while the band underneath turns into b."""
    n = 16
    if abs(p.stretch - 1) > 0.16 or p.harmony < 0.62 or p.exit < n + 8:
        return None
    a0 = p.exit - n
    if p.a.sings(a0, n) < 0.6:
        return None
    lead = n * p.step
    pre_ok = p.entry >= lead and p.b.groove(p.entry - lead, lead) > 0.55
    src = p.entry - lead if pre_ok else p.entry
    if p.b.groove(src, lead) < 0.45:
        return None
    a, b = _names(p)
    t = grid(p, a0, p.entry + TAIL * p.step, n + TAIL, 1, TAIL + 1)
    gone, come = ((0, 1.0), (3.9, 1.0), (4, 0.0)), ((0, 0.0), (3.9, 0.0), (4, 1.0))
    clips = [
        Clip("a", a0, 0, n, lanes(drums=gone, bass=gone, other=((0, 1.0), (4, 0.35), (8, 0.0)))),
        Clip(
            "a",
            a0,
            0,
            n,
            lanes(vocals=((0, 1.0), (n - 0.6, 1.0), (n, 0.0))),
            echo=((0, 0.0), (n - 2.5, 0.0), (n - 2, 0.8), (n, 0.8)),
            verb=((0, 0.0), (6, 0.12), (n, 0.25)),
        ),
        Clip(
            "b",
            src,
            0,
            n,
            lanes(drums=come, bass=come, other=((0, 0.0), (4, 0.0), (6, 0.8), (n, 0.9))),
            lp=((0, 900), (4, 2500), (10, 17000), (n, 19000)),
        ),
        *_land(p, n),
    ]
    return Score(
        "beat_switch",
        "Beat switch under the vocal",
        f"{a}'s chorus keeps singing while I swap the band underneath for {b}. Same groove, new song before you notice{_shift_text(p)}.",
        p.a,
        p.b,
        a0,
        p.entry + TAIL * p.step,
        t,
        p.step,
        tuple(clips),
        (Fx("impact", n, 4, 0.6),),
        ((0, f"{a} vocal holds on"), (4, f"{b} drums and bass take over"), (n, f"{b} {p.entry_label}")),
        p.harmony,
        p.entry_label,
        ((n - 2, n + 3, "echo"), (0, 10, "filter")),
    )


def long_blend(p: Pair) -> Score | None:
    """Classic club blend, but stem by stem: drums, then bass, then melody.

    This is the one that has to work for almost any two songs, so it is flexible: it runs after the
    exit if a still plays there and up to the exit if not, and when b has no beat before its entry,
    the band of the entry itself creeps in.
    """
    if abs(p.stretch - 1) > 0.21 or p.harmony < 0.7:
        return None
    n = 32 if p.entry >= 32 * p.step else 16
    lead = n * p.step
    src = p.entry - lead
    if src < 0 or p.b.groove(src, lead) < 0.35:
        src = p.entry
        if p.b.groove(src, lead) < 0.35:
            return None
    after = p.exit + n <= len(p.a.an.beats) - 2 and p.a.groove(p.exit, n / 2) >= 0.35
    a0 = p.exit if after else p.exit - n
    if a0 < 4:
        return None
    a, b = _names(p)
    q, h = n / 4, n / 2
    t = grid(p, a0, p.entry + TAIL * p.step, n + TAIL, 1, TAIL + 2)
    # one lead voice: a's stops at once when its last line is over, or sings up to the middle
    sung: Env = ((0, 1.0), (0.4, 1.0), (1.2, 0.0)) if after else ((0, 1.0), (h - 1, 1.0), (h, 0.0))
    out: Env = ((0, 0.7), (1, 0.7), (1.3, 0.0)) if after else ((0, 0.0), (h - 3, 0.0), (h - 2, 0.7), (h, 0.0))
    come: Env = ((0, 0.0), (h, 0.0), (h + 1, 1.0)) if src < p.entry else OFF
    clips = [
        Clip(
            "a",
            a0,
            0,
            n,
            lanes(
                drums=((0, 1.0), (q - 0.1, 1.0), (q, 0.0)),
                bass=((0, 1.0), (h - 0.1, 1.0), (h, 0.0)),
                other=((0, 1.0), (h, 0.9), (n - 2, 0.0)),
                vocals=sung,
            ),
            hp=((0, 20), (h, 60), (n, 500)),
            echo=out,
        ),
        Clip(
            "b",
            src,
            0,
            n,
            lanes(
                drums=((0, 0.0), (q - 0.1, 0.0), (q, 1.0)),
                bass=((0, 0.0), (h - 0.1, 0.0), (h, 1.0)),
                other=((0, 0.0), (q, 0.45), (h, 0.7), (n, 1.0)),
                vocals=come,
            ),
        ),
        *_land(p, n, pre=src == p.entry),
    ]
    return Score(
        "long_blend",
        "Long blend",
        f"{a} hands over to {b} one part at a time: drums, bass, then melody{_shift_text(p)}.",
        p.a,
        p.b,
        a0,
        p.entry + TAIL * p.step,
        t,
        p.step,
        tuple(clips),
        (),
        ((0, f"{b} creeps in"), (q, "Drums swap"), (h, "Bass swaps"), (n, f"All {b}")),
        p.harmony,
        p.entry_label,
        ((0, 4, "echo"), (h, n, "filter")),
    )


def riff_carry(p: Pair) -> Score | None:
    """a's melody loop keeps playing on top of b's chorus: an instant remix."""
    n = 32
    if abs(p.stretch - 1) > 0.14 or p.harmony < 0.78 or p.exit < 24:
        return None
    end = p.entry + n * p.step
    if end > len(p.b.an.beats) - 40 or p.a.loud("other", p.exit - 16, 16) < -34:
        return None
    a, b = _names(p)
    t = grid(p, p.exit, end + TAIL * p.step, n + TAIL, 0, TAIL + 18)
    loop = lanes(other=((0, 0.95), (15.5, 0.85), (24, 0.6), (n, 0.0)))
    hp = ((0, 160), (16, 200), (n, 900))
    clips = [
        Clip("a", p.exit - 16, 0, 16, loop, hp=hp),
        Clip("a", p.exit - 16, 16, 16, loop, hp=hp),
        Clip("a", p.exit, 0, 2, lanes(vocals=((0, 0.6), (1, 0.0))), echo=((0, 0.6), (1, 0.0))),
        Clip(
            "b",
            p.entry,
            0,
            n,
            lanes(drums=ON, bass=ON, vocals=ON, other=((0, 0.15), (8, 0.3), (16, 0.7), (24, 1.0))),
        ),
        Clip("b", end, n, TAIL, lanes(rest=ON)),
    ]
    return Score(
        "riff_carry",
        "Riff carry-over",
        f"{a}'s melody fits {b}'s chords, so I loop it over {b}'s {p.entry_label} like a remix{_shift_text(p)}.",
        p.a,
        p.b,
        p.exit,
        end + TAIL * p.step,
        t,
        p.step,
        tuple(clips),
        (Fx("impact", 0, 4, 0.6),),
        ((0, f"{b} {p.entry_label} over the {a} riff"), (16, f"{b}'s own melody returns"), (n, f"All {b}")),
        p.harmony,
        p.entry_label,
        ((0, 32, "loop"), (16, n, "filter")),
    )


def riff_drop(p: Pair) -> Score | None:
    """b's instrumental line creeps in over a's bare drums, then b lands in full on that same line."""
    n = 32
    if p.entry_label != "riff" or abs(p.stretch - 1) > 0.1 or p.exit < 20:
        return None
    if p.a.groove(p.exit - 16, 16) < 0.45 or p.entry + n * p.step > len(p.b.an.beats) - 8:
        return None
    a, b = _names(p)
    t = grid(p, p.exit, p.entry + TAIL * p.step, n + TAIL, 4, TAIL + 2)
    clips = [
        Clip("a", p.exit - 16, 0, 16, lanes(drums=ON)),
        Clip("a", p.exit - 16, 16, 15.5, lanes(drums=ON), hp=((0, 20), (27, 20), (31, 200))),
        Clip("a", p.exit, 0, 2, lanes(vocals=((0, 0.7), (1, 0.0))), echo=((0, 0.6), (1, 0.0))),
        Clip(
            "b",
            p.entry,
            0,
            n - 0.5,
            lanes(
                other=((0, 0.8), (8, 1.0), (n - 1, 1.0)), bass=((0, 0.0), (15.9, 0.0), (16, 0.9), (n, 0.9))
            ),
            hp=((0, 120), (15, 120), (16, 25)),
            lp=((0, 1400), (8, 5000), (16, 16000), (n - 1, 16000)),
            verb=((0, 0.25), (16, 0.1), (n - 1, 0.25)),
        ),
        Clip("b", p.entry, n, TAIL, lanes(rest=ON)),
    ]
    return Score(
        "riff_drop",
        "Riff first",
        f"Everyone knows {b} by its riff, so it sneaks in over {a}'s drums and then hits in full{_shift_text(p)}.",
        p.a,
        p.b,
        p.exit,
        p.entry + TAIL * p.step,
        t,
        p.step,
        tuple(clips),
        (Fx("riser", n - 8, 8, 0.6), Fx("impact", n, 4, 0.7)),
        ((0, f"{b}'s riff, far away"), (16, f"{b}'s bass joins"), (n, f"All {b}")),
        p.harmony,
        p.entry_label,
        ((0, 16, "filter"), (n - 8, n, "riser")),
    )


def hook_tease(p: Pair) -> Score | None:
    """Flashes of b's hook over a, before b is played properly."""
    n = 32
    h = p.b.an.hook
    if abs(p.stretch - 1) > 0.1 or p.harmony < SAFE_HARMONY or h.vocals < 0.5 or p.exit < n + 4:
        return None
    if p.a.groove(p.exit - n, n) < 0.45:
        return None
    a, b = _names(p)
    t = grid(p, p.exit, p.entry + TAIL * p.step, n + TAIL, 4, TAIL + 2)
    pk = min(h.pickup, 2.0) / p.step
    body = ((0, 1.0), (n - 2.05, 1.0), (n - 2, 0.0))
    clips = [
        Clip(
            "a",
            p.exit - n,
            0,
            n,
            lanes(drums=body, bass=body, other=body),
            hp=((0, 20), (20, 20), (n - 2, 700)),
        ),
    ]
    for at, ln, lp in ((6, 6, 1800), (14, 8, 3500), (22, 8, 15000)):
        end = at + ln
        clips.append(
            Clip(
                "b",
                h.start - pk * p.step,
                at + 2 - pk,
                ln - 2 + pk,
                lanes(vocals=((0, 0.95), (end - 0.4, 0.95), (end, 0.0))),
                hp=((0, 450),),
                lp=((0, lp),),
                echo=((0, 0.12), (end - 2, 0.15), (end - 1, 0.8)),
                verb=((0, 0.2),),
            )
        )
    clips += _land(p, n)
    return Score(
        "hook_tease",
        "Hook tease",
        f"I drop hints of {b}'s hook over {a}'s beat, each clearer than the last, then give you the real thing{_shift_text(p)}.",
        p.a,
        p.b,
        p.exit,
        p.entry + TAIL * p.step,
        t,
        p.step,
        tuple(clips),
        (Fx("riser", n - 8, 8, 0.9), Fx("impact", n, 4, 0.9)),
        (
            (0, f"{a} instrumental"),
            (8, f"A hint of {b}"),
            (16, "Clearer"),
            (24, "Build"),
            (n, f"{b} {p.entry_label}"),
        ),
        p.harmony,
        p.entry_label,
        ((6, n, "echo"), (20, n, "filter"), (n - 8, n, "riser")),
    )


def drum_bridge(p: Pair) -> Score | None:
    """b's band builds up over a's bare drums: key does not matter there and the tempo can move."""
    n = 16
    if abs(p.stretch - 1) > 0.45 or p.exit < 12 or p.a.groove(p.exit - 8, 8) < 0.5:
        return None
    if p.entry + 8 * p.step > len(p.b.an.beats) - 8:
        return None
    # when b has no beat of its own here, a's keeps going under it until b lands
    bare = p.b.groove(p.entry, 8 * p.step) < 0.5
    a, b = _names(p)
    t = grid(p, p.exit, p.entry + TAIL * p.step, n + TAIL, 1, TAIL + 3)
    clips = [
        Clip(
            "a",
            p.exit - 8,
            0,
            8,
            lanes(drums=((0, 1.0), (7.9, 1.0)), other=((0, 0.8), (0.6, 0.0)), vocals=((0, 0.8), (0.6, 0.0))),
            echo=((0, 0.6), (0.6, 0.5), (0.8, 0.0)),
        ),
        (
            Clip("a", p.exit - 8, 8, 7.5, lanes(drums=ON))
            if bare
            else Clip("a", p.exit - 8, 8, 4, lanes(drums=((8, 0.9), (12, 0.0))), hp=((8, 30), (12, 300)))
        ),
        Clip(
            "b",
            p.entry,
            2,
            6,
            lanes(drums=((2, 0.0), (4, 0.4), (8, 0.8)), other=((2, 0.0), (8, 0.6))),
            hp=((2, 700), (8, 150)),
        ),
        Clip(
            "b",
            p.entry,
            8,
            7.5,
            lanes(drums=ON, bass=((8, 0.0), (11.9, 0.0), (12, 0.9)), other=((8, 0.6), (15, 0.9))),
        ),
        *_land(p, n),
    ]
    if p.stretch < 0.97 or p.stretch > 1.03:
        move = f"walk the tempo from {60 / np.diff(t)[0]:.0f} to {60 / np.diff(t)[-1]:.0f} BPM"
    else:
        move = "change key where nobody can hear it"
    return Score(
        "drum_bridge",
        "Drum bridge",
        f"I strip {a} down to its drums, {move}, then build {b} up over them.",
        p.a,
        p.b,
        p.exit,
        p.entry + TAIL * p.step,
        t,
        p.step,
        tuple(clips),
        (Fx("riser", 8, 8, 0.8), Fx("impact", n, 4, 0.9)),
        ((0, f"Only {a}'s drums"), (2, f"{b} builds up on top"), (n, f"{b} {p.entry_label}")),
        None,
        p.entry_label,
        ((0, 4, "echo"), (8, n, "riser"), (4, 12, "filter")),
    )


def _bridge_chords(a: int, b: int) -> list[tuple[int, ...]]:
    """Four chords that walk from key a to key b, with small voice movements."""

    def triad(root: int, minor: bool, seventh: bool = False) -> list[int]:
        return [root, root + (3 if minor else 4), root + 7] + ([root + 10] if seventh else [])

    ra, ma, rb, mb = a % 12, a >= 12, b % 12, b >= 12
    scale_b = {(rb + s) % 12 for s in ((0, 2, 3, 5, 7, 8, 10) if mb else (0, 2, 4, 5, 7, 9, 11))}
    options = (
        [(ra + 8, False), (ra + 3, False), (ra + 5, True), (ra + 10, False)]
        if ma
        else [(ra + 9, True), (ra + 5, False), (ra + 2, True), (ra + 7, False)]
    )
    pivot = max(options, key=lambda o: sum(x % 12 in scale_b for x in triad(*o)))
    pre = triad(rb + 5, True) if mb else triad(rb + 2, True, True)
    seq = [triad(ra, ma), triad(*pivot), pre, triad(rb + 7, False, True)]
    out, prev = [], [55, 59, 62, 67]
    for ch in seq:
        voiced = []
        for pc in ch:
            target = min(
                (m for m in range(50, 74) if m % 12 == pc % 12), key=lambda m: min(abs(m - q) for q in prev)
            )
            voiced.append(target)
        prev = voiced
        bass = 36 + (ch[0] - 36) % 12
        out.append((bass, *sorted(set(voiced))))
    return out


def chord_bridge(p: Pair) -> Score | None:
    """I play a few chords of my own that lead from one key to the other."""
    n = 16
    if abs(p.stretch - 1) > 0.25:
        return None
    a, b = _names(p)
    t = grid(p, p.exit, p.entry + TAIL * p.step, n + TAIL, 1, TAIL + 6)
    chords = _bridge_chords(p.a.key, p.b.key)
    drums_ok = p.b.groove(p.entry, 4 * p.step) > 0.5
    clips = [
        Clip("a", p.exit - 4, 0, 4, lanes(drums=((0, 0.9), (4, 0.0))), hp=((0, 30), (4, 900))),
        Clip(
            "a",
            p.exit,
            0,
            1,
            lanes(vocals=((0, 0.9), (0.8, 0.0)), other=((0, 0.7), (0.8, 0.0))),
            echo=((0, 0.7), (1, 0.7)),
            verb=((0, 0.5),),
        ),
        *_land(p, n),
    ]
    if drums_ok:
        clips.insert(
            2, Clip("b", p.entry, 8, 4, lanes(drums=((8, 0.35), (12, 0.8))), hp=((8, 1500), (12, 200)))
        )
        clips.insert(3, Clip("b", p.entry, 12, 3, lanes(drums=((12, 0.85), (15, 1.0)))))
    fx = [Fx("chord", 4 * i, 4, 1.0, c) for i, c in enumerate(chords)]
    return Score(
        "chord_bridge",
        "Chord bridge",
        f"{a} and {b} are in keys that clash ({camelot(p.a.key)} and {camelot(p.b.key)}), so I play my own four chords that lead from one to the other.",
        p.a,
        p.b,
        p.exit,
        p.entry + TAIL * p.step,
        t,
        p.step,
        tuple(clips),
        (*fx, Fx("riser", 8, 8, 0.8), Fx("impact", n, 4, 0.9)),
        ((0, f"Chords leave {a}'s key"), (8, f"Turning towards {b}"), (n, f"{b} {p.entry_label}")),
        None,
        p.entry_label,
        ((0, 16, "chord bridge"), (0, 5, "echo"), (8, n, "riser")),
    )


def roll_slam(p: Pair) -> Score | None:
    """Filter up, stutter faster and faster, one beat of silence, chorus."""
    n = 8
    if p.exit < 12:
        return None
    a, b = _names(p)
    a0 = p.exit - n
    k = np.arange(n + TAIL)
    pa = np.array([p.a.an.time(a0 + i + 1) - p.a.an.time(a0 + i) for i in k[:n]])
    pb = np.array(
        [p.b.an.time(p.entry + (i + 1) * p.step) - p.b.an.time(p.entry + i * p.step) for i in range(TAIL)]
    )
    t = np.concatenate([[0], np.cumsum(np.concatenate([pa, pb]))])
    hp: Env = ((0, 20), (2, 60), (7, 1100))
    clips = [Clip("a", a0, 0, 4, lanes(rest=ON), hp=hp)]
    at = 4.0
    for size, count in ((1.0, 1), (0.5, 2), (0.25, 4)):
        for _ in range(count):
            clips.append(
                Clip(
                    "a", p.exit - 4, at, size, lanes(rest=ON), hp=hp, echo=((0, 0.0), (6.5, 0.0), (6.8, 0.7))
                )
            )
            at += size
    # pickup words are sung in b's own time, right up to the landing
    clips += _land(p, n)
    return Score(
        "roll_slam",
        "Loop roll and slam",
        f"I tighten {a} into a stutter, cut to one beat of nothing, and land straight on {b}'s {p.entry_label}.",
        p.a,
        p.b,
        a0,
        p.entry + TAIL * p.step,
        t,
        p.step,
        tuple(clips),
        (Fx("riser", 0, 7, 1.0), Fx("impact", n, 4, 1.0)),
        ((0, "Filter climbs"), (4, "Loop tightens"), (7, "Silence"), (n, f"{b} {p.entry_label}")),
        None,
        p.entry_label,
        ((0, 7, "filter"), (4, 7, "loop roll"), (0, 7, "riser"), (7, 10, "echo")),
    )


def echo_out(p: Pair) -> Score | None:
    """a's last words echo into space, b starts clean underneath."""
    n = 8
    if p.exit < 8:
        return None
    a, b = _names(p)
    a0 = p.exit - 4
    pa = [p.a.an.time(a0 + i + 1) - p.a.an.time(a0 + i) for i in range(n)]
    pb = [p.b.an.time(p.entry + (i + 1) * p.step) - p.b.an.time(p.entry + i * p.step) for i in range(TAIL)]
    t = np.concatenate([[0], np.cumsum(pa + pb)])
    clips = [
        Clip(
            "a",
            a0,
            0,
            4,
            lanes(rest=((0, 1.0), (3.9, 1.0), (4, 0.6))),
            echo=((0, 0.0), (2.9, 0.0), (3, 0.85), (4, 0.85)),
            verb=((0, 0.0), (3, 0.0), (3.2, 0.5)),
        ),
        *_land(p, n),
    ]
    return Score(
        "echo_out",
        "Echo out",
        f"{a} dissolves into echoes, and {b} walks in through the gap.",
        p.a,
        p.b,
        a0,
        p.entry + TAIL * p.step,
        t,
        p.step,
        tuple(clips),
        (Fx("impact", n, 4, 0.7),),
        ((0, f"Last words of {a}"), (4, "Echoes"), (n, f"{b} {p.entry_label}")),
        None,
        p.entry_label,
        ((3, 10, "echo"),),
    )


def spinback(p: Pair) -> Score | None:
    """Hand on the record: a grinds to a stop, b kicks the door in."""
    n = 4
    if p.exit < 8:
        return None
    a, b = _names(p)
    a0 = p.exit - n
    pa = [p.a.an.time(a0 + i + 1) - p.a.an.time(a0 + i) for i in range(n)]
    pb = [p.b.an.time(p.entry + (i + 1) * p.step) - p.b.an.time(p.entry + i * p.step) for i in range(TAIL)]
    t = np.concatenate([[0], np.cumsum(pa + pb)])
    clips = [
        Clip("a", a0, 0, 1, lanes(rest=ON)),
        Clip("a", a0 + 1, 1, 2.6, lanes(rest=ON), stop=2.6, verb=((0, 0.2),)),
        *_land(p, n),
    ]
    return Score(
        "spinback",
        "Turntable stop",
        f"No polite way to get from {a} to {b}, so I stop the record and start the party again.",
        p.a,
        p.b,
        a0,
        p.entry + TAIL * p.step,
        t,
        p.step,
        tuple(clips),
        (Fx("impact", n, 4, 1.0),),
        ((0, "Hand on the record"), (n, f"{b} {p.entry_label}")),
        None,
        p.entry_label,
        ((1, 4, "brake"),),
    )


def back_to_back(p: Pair) -> Score | None:
    """a finishes, a breath, b begins. Sometimes that is all a song needs."""
    a, b = _names(p)
    a0 = max(p.exit - 4, 0)
    at_end = p.a.an.time(p.exit) > p.a.an.last_sound - 6
    n = 8 if at_end else 4  # always land on a downbeat
    pa = [p.a.an.time(a0 + i + 1) - p.a.an.time(a0 + i) for i in range(n)]
    pb = [p.b.an.time(p.entry + (i + 1) * p.step) - p.b.an.time(p.entry + i * p.step) for i in range(TAIL)]
    t = np.concatenate([[0], np.cumsum(pa + pb)])
    ring: Env = ((0, 1.0), (4, 1.0), (8, 0.3))
    clips = [
        Clip("a", a0, 0, n, lanes(rest=ring), verb=((0, 0.0), (3, 0.0), (3.5, 0.45))),
        *_land(p, n),
    ]
    return Score(
        "back_to_back",
        "Back to back",
        f"{a} had its moment. {'A breath, then' if at_end else 'Now'} {b}, straight from the {p.entry_label}.",
        p.a,
        p.b,
        a0,
        p.entry + TAIL * p.step,
        t,
        p.step,
        tuple(clips),
        (),
        ((0, f"{a} rings out"), (n, f"{b} {p.entry_label}")),
        None,
        p.entry_label,
        ((3, n, "reverb"),),
    )


def _env(v: Any) -> Env:
    if isinstance(v, (int, float)):
        return ((0, float(v)),)
    pts = tuple((float(b), float(x)) for b, x in v)
    if not pts or any(b2 < b1 for (b1, _), (b2, _) in itertools.pairwise(pts)):
        raise ValueError("an envelope is a number or a list of [beat, value] in rising beat order")
    return pts


def _src(v: Any, p: Pair) -> float:
    """A beat of the song: a number, or relative to the plan: "exit-8", "entry+4"."""
    if isinstance(v, str):
        m = re.fullmatch(r"\s*(exit|entry)\s*(?:([+-])\s*(\d+(?:\.\d+)?))?\s*", v)
        if not m:
            raise ValueError(f'src {v!r} should be a beat number, or like "exit-8" or "entry+4"')
        return getattr(p, m[1]) + float(m[3] or 0) * (-1 if m[2] == "-" else 1)
    return float(v)


def custom(p: Pair, d: dict[str, Any]) -> Score:
    """A transition written out by hand (by the agent). See references/score.md.

    The last TAIL beats are always plain b, added here, so the hand-over is seamless.
    """
    n = int(d["beats"])
    if not 1 <= n <= 128:
        raise ValueError("beats must be 1..128")
    a0 = _src(d.get("a_start", p.exit), p)
    land = _src(d.get("b_land", p.entry), p)
    t = grid(
        p, a0, land + TAIL * p.step, n + TAIL, float(d.get("hold_a", 1)), TAIL + float(d.get("hold_b", 2))
    )
    clips = []
    for c in d["clips"]:
        if c["deck"] not in ("a", "b") or not set(c["lanes"]) <= {*STEMS, "rest"}:
            raise ValueError(f"clip needs deck a or b and lanes out of {', '.join(STEMS)}, rest")
        at, ln = float(c["at"]), float(c["n"])
        if at < 0 or ln <= 0 or at + ln > n + TAIL:
            raise ValueError(f"clip at {at} for {ln} beats does not fit in {n} beats")
        fx = {k: _env(c[k]) for k in ("hp", "lp", "echo", "verb") if c.get(k) is not None}
        for k in ("hp", "lp"):
            if k in fx and any(v < 15 for _, v in fx[k]):
                raise ValueError(f"{k} is a frequency in Hz, at least 15")
        env = lanes(**{k: _env(v) for k, v in c["lanes"].items()})
        clips.append(
            Clip(
                c["deck"],
                _src(c["src"], p),
                at,
                ln,
                env,
                echo_beats=float(c.get("echo_beats", 0.75)),
                stop=float(c.get("stop", 0)),
                **fx,
            )
        )
    clips.append(Clip("b", land, n, TAIL, lanes(rest=ON)))
    fxs = []
    for f in d.get("fx", ()):
        if f["kind"] not in ("riser", "impact", "chord"):
            raise ValueError("fx kind is riser, impact or chord")
        fxs.append(
            Fx(
                f["kind"],
                float(f["at"]),
                float(f.get("n", 4)),
                float(f.get("level", 0.8)),
                tuple(f.get("notes", ())),
            )
        )
    names = [
        (c.at, c.at + c.n, k)
        for c in clips
        for k, e in (("echo", c.echo), ("filter", c.hp or c.lp), ("brake", c.stop))
        if e
    ]
    names += [
        (f.at, f.at + f.n, "chords" if f.kind == "chord" else f.kind) for f in fxs if f.kind != "impact"
    ]
    return Score(
        "custom",
        str(d.get("label", "Custom mix")),
        str(d.get("why", "")),
        p.a,
        p.b,
        a0,
        land + TAIL * p.step,
        t,
        p.step,
        tuple(clips),
        tuple(fxs),
        tuple((float(b), str(x)) for b, x in d.get("stages", ())),
        p.harmony,
        p.entry_label,
        tuple(names),
    )


BUILDERS: dict[str, Callable[[Pair], Score | None]] = {
    f.__name__: f
    for f in (
        acapella_drop,
        beat_switch,
        long_blend,
        riff_carry,
        riff_drop,
        hook_tease,
        drum_bridge,
        chord_bridge,
        roll_slam,
        echo_out,
        spinback,
        back_to_back,
    )
}
HARMONIC = ("acapella_drop", "beat_switch", "long_blend", "riff_carry", "hook_tease")
QUICK = ("echo_out", "roll_slam", "spinback")
