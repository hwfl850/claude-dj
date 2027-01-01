"""Musical judgement: where to leave a song, where to enter the next, and how."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .analysis import Analysis, parse_camelot
from .library import song_name
from .models import Track
from .songs import Facts
from .transitions import (
    BUILDERS,
    HARMONIC,
    QUICK,
    SAFE_HARMONY,
    STEMS,
    Deck,
    Pair,
    Score,
    custom,
    harmony,
    key_match,
    sung_fit,
    voice_over,
)

PLAY_SECONDS = {"short": 55.0, "medium": 95.0, "full": 1e4}
FAR_KEY = 2  # from this many semitones on, a song goes back to its own key when it gets the chance
SUNG_FIT = 0.62  # below this share of notes in key, a voice over another song sounds wrong
# where the music stops for a moment (roll_slam to back_to_back), it is a last resort: people want a real mix
WEIGHTS: dict[str, dict[str, float]] = {
    "creative": {
        "acapella_drop": 1.3,
        "beat_switch": 1.25,
        "riff_carry": 1.18,
        "riff_drop": 1.5,
        "hook_tease": 1.05,
        "long_blend": 1.25,
        "drum_bridge": 0.75,
        "chord_bridge": 0.2,
        "roll_slam": 0.03,
        "echo_out": 0.04,
        "spinback": 0.01,
        "back_to_back": 0.02,
    },
    "smooth": {
        "acapella_drop": 0.9,
        "beat_switch": 1.1,
        "riff_carry": 0.9,
        "riff_drop": 1.0,
        "hook_tease": 0.6,
        "long_blend": 1.4,
        "drum_bridge": 0.8,
        "chord_bridge": 0.3,
        "roll_slam": 0.02,
        "echo_out": 0.04,
        "spinback": 0.01,
        "back_to_back": 0.03,
    },
    "back_to_back": {
        "acapella_drop": 0.3,
        "beat_switch": 0.3,
        "riff_carry": 0.2,
        "riff_drop": 0.3,
        "hook_tease": 0.3,
        "long_blend": 0.3,
        "drum_bridge": 0.3,
        "chord_bridge": 0.3,
        "roll_slam": 0.6,
        "echo_out": 0.8,
        "spinback": 0.3,
        "back_to_back": 1.3,
    },
}


@dataclass(frozen=True)
class Move:
    """A fully specified way from one song to the next. Plain data, so it travels as JSON."""

    style: str
    exit: int
    entry: int
    entry_label: str
    semis: int
    step: float
    stretch: float
    harmony: float
    score: float

    def json(self, a: Analysis, b: Analysis) -> dict[str, Any]:
        d = asdict(self)
        d |= {"exit_time": round(a.time(self.exit), 1), "entry_time": round(b.time(self.entry), 1)}
        d |= {
            "harmony": round(self.harmony, 2),
            "stretch": round(self.stretch, 3),
            "score": round(self.score, 2),
        }
        return d


def tempo_match(a: float, b: float) -> tuple[float, float]:
    """(step, stretch): b beats per a beat, and the tempo ratio that remains."""
    step = min((1.0, 2.0, 0.5), key=lambda s: abs(math.log(b / (a * s))) + (0.05 if s != 1 else 0))
    return step, b / (a * step)


def music_end(a: Analysis) -> int:
    """Last downbeat before the song fades or stops."""
    total = 10 * np.log10((10 ** (a.stem_db / 10)).sum(1) + 1e-9)
    loud = np.flatnonzero(total > np.percentile(total, 75) - 9)
    last = int(loud[-1]) + 1 if len(loud) else len(a.beats) - 1
    return a.snap_down(min(last, len(a.beats) - 2))


def exits(a: Analysis, earliest: int, start: int, length: str) -> list[tuple[int, float]]:
    """Phrase ends after `earliest`, scored 0..1.5. `start` = where this song came in."""
    end = music_end(a)
    marks: dict[int, float] = {}
    for s in a.sections:
        marks[s.end] = max(marks.get(s.end, 0), 0.5 if s.label in ("chorus", "drop") else 0.12)
        if s.label in ("chorus", "drop"):
            for k in range(s.start + 32, s.end - 12, 32):
                marks.setdefault(k, 0.18)
    marks[end] = max(marks.get(end, 0), 0.3)
    want = PLAY_SECONDS[length]
    out = []
    for beat, bonus in marks.items():
        beat = a.snap_down(beat)
        if beat < earliest or beat > end:
            continue
        played = a.time(beat) - a.time(start)
        fit = a.time(beat) / a.time(end) if length == "full" else 1 - min(abs(played - want) / want, 1)
        if length != "full" and played < 0.45 * want:
            fit -= 0.6
        around = a.vocal_on[max(beat - 1, 0) : beat + 1]
        crossing = 0.15 if len(around) == 2 and around.all() else 0.0
        out.append((beat, fit + bonus - crossing))
    if not out:
        out = [(max(a.snap_down(earliest + 4), a.snap_down(min(end, len(a.beats) - 2))), 0.1)]
    return sorted(out, key=lambda t: -t[1])


def homecoming(b: Analysis, entry: float) -> int | None:
    """Where a song in a borrowed key can go back to its own: a new section, with nobody singing across the line."""
    soon, late = b.time(entry) + 28, b.time(music_end(b)) - 35

    def free(beat: int) -> bool:
        return soon <= b.time(beat) <= late and not b.vocal_on[max(beat - 1, 0) : beat + 1].all()

    for s in b.sections:
        if s.energy > 0.35 and free(s.start):
            return s.start
    # no such section: any 4-bar line between two sung lines will do, or else the bar line where the voice rests most
    bars = 4 * b.meter
    line = next((k for s in b.sections for k in range(s.start, s.end - 4, bars) if free(k)), None)
    if line is not None:
        return line
    voice = b.stem_db[:, STEMS.index("vocals")]
    rests = [(float(voice[k - 1]), int(k)) for k in b.downbeats() if k > 0 and soon <= b.time(k) <= late]
    best = min(rests, default=(0.0, 0))
    return best[1] if best[0] < np.percentile(voice, 75) - 8 else None


def homecoming_of(score: Score) -> int | None:
    """The same for the song that comes in with this mix. A small change of key can stay."""
    return homecoming(score.b.an, score.b_end) if abs(score.b.semis) >= FAR_KEY else None


def riffs(b: Analysis, n: int = 16) -> list[int]:
    """Beats where a memorable instrumental line starts, best first: nobody sings, the melody is loud, it returns."""
    melody = b.stem_db[:, STEMS.index("other")]
    full = np.percentile(melody, 90)
    notes = np.sqrt(b.tonal)
    notes = notes - notes.mean(1, keepdims=True)
    notes = notes / (np.linalg.norm(notes, axis=1, keepdims=True) + 1e-9)
    starts = [int(d) for d in b.downbeats() if d + n + 24 <= len(b.beats)]
    if not starts:
        return []
    shapes = np.array([notes[d : d + n].ravel() for d in starts]) / np.sqrt(n)
    found = []
    for i, d in enumerate(starts):
        sung, loud = float(b.vocal_on[d : d + n].mean()), float(melody[d : d + n].mean() - full)
        if sung > 0.15 or loud < -4:
            continue
        again = np.sort((shapes @ shapes[i])[np.abs(np.array(starts) - d) >= n])[-4:]
        repeats = float(again.mean()) if len(again) == 4 else 0.0
        score = repeats + loud / 12 - sung
        if repeats >= 0.7 and score >= 0.7 and d < 0.7 * len(b.beats):
            # the line starts where its section does, if that is within a bar
            near = [q.start for q in b.sections if abs(q.start - d) <= b.meter and q.vocals < 0.3]
            early = 0.5 * d / len(b.beats)  # landing late leaves little of the song to play
            found.append((score - early, b.snap_down(near[0]) if near else d))
    out: list[int] = []
    for _, d in sorted(found, key=lambda f: (-f[0], f[1])):
        if all(abs(d - o) >= n for o in out):
            out.append(d)
    return out[:3]


def stay(b: Analysis, entry: float, length: str = "medium") -> float:
    """0.2..1: is there enough of the song after `entry` to enjoy it, and to get the next mix ready?"""
    want = min(PLAY_SECONDS[length], 135) + 15
    return float(np.clip((b.time(music_end(b)) - b.time(entry)) / want, 0.2, 1))


def opening(b: Analysis) -> tuple[int, str, float]:
    """The first part of the song that is not just quiet."""
    first = next((s for s in b.sections if s.energy > 0.35 or s.vocals > 0.4), b.sections[0])
    return b.snap_down(first.start), "intro" if first.vocals < 0.4 else "first verse", 0.55


def entries(b: Analysis, length: str = "medium") -> list[tuple[int, str, float]]:
    """Good places to come in: a memorable line, the hook, a chorus like it that comes earlier, the beginning."""
    out = [(b.hook.start, b.hook.label, 1.0)]
    if (
        stay(b, b.hook.start, length) < 1
    ):  # often the last chorus is the biggest, but then the song is over soon
        alike = [
            s for s in b.sections
            if s.label in ("chorus", "drop") and s.start < b.hook.start and s.energy >= b.hook.energy - 0.15
        ]  # fmt: skip
        if alike:
            s = max(alike, key=lambda s: stay(b, s.start, length) + 0.5 * float(s.energy))
            out.insert(0, (s.start, s.label, 1.0))
    line = max(riffs(b), key=lambda d: stay(b, d, length), default=None)  # the best one, unless it comes late
    first = opening(b)
    found = [(line, "riff", 1.0)] if line is not None else []
    for e in [*out, first]:
        if all(e[0] != o[0] for o in found):
            found.append(e)
    roomy = [e for e in found if stay(b, e[0], length) >= 0.6]
    return roomy or found


def landing(b: Analysis) -> int:
    """Where to come in without a mix."""
    return max(entries(b), key=lambda e: e[2] * stay(b, e[0]))[0]


def _quiet(b: Analysis, entry: int) -> bool:
    """Does b start softly here, far below its own full level?"""
    total = 10 * np.log10((10 ** (b.stem_db / 10)).sum(1) + 1e-9)
    return float(np.mean(total[entry : entry + 8])) < float(np.percentile(total, 75)) - 7


# where a high-pass filter starts to thin a stem out (Hz), and how many dB it takes per octave above that
THINS = {"drums": (60, 2.0), "bass": (60, 7.0), "other": (200, 3.0), "vocals": (250, 3.0)}


def dip(score: Score) -> float:
    """dB by which the mix will fall below the quieter of the two songs around it, foretold from the stems."""
    at = np.arange(score.beats) + 0.5
    decks = {"a": (score.a.an, 1.0), "b": (score.b.an, score.step)}
    power = np.zeros(score.beats)
    for c in score.clips:
        an, step = decks[c.deck]
        t = at - c.at
        on = (t >= 0) & (t < c.n)
        src = np.clip((c.src + t * step).astype(int), 0, len(an.stem_db) - 1)
        cut = np.interp(at, *zip(*c.hp, strict=True)) if c.hp else np.full(len(at), 20.0)
        for i, stem in enumerate(STEMS):
            corner, slope = THINS[stem]
            level = np.interp(at, *zip(*c.lanes[stem], strict=True)) * on * an.gain
            loss = slope * np.maximum(np.log2(cut / corner), 0)
            power += level**2 * 10 ** ((an.stem_db[src, i] - loss) / 10)
    around = []
    for an, lo in ((score.a.an, round(score.a_start) - 8), (score.b.an, round(score.b_end))):
        part = an.stem_db[max(lo, 0) : max(lo + 8, 1)]
        around.append(10 * math.log10((10 ** (part / 10)).sum(1).mean() * an.gain**2 + 1e-7))
    pairs = (power + np.append(power[1:], power[-1])) / 2
    return min(around) - float(10 * np.log10(pairs.min() + 1e-7))


def bars_agree(score: Score) -> bool:
    """Do the bar lines of both songs fall together wherever a long piece of each plays?"""
    if score.a.an.meter != score.b.an.meter:
        return False
    bar = min(score.a.an.meter, score.a.an.meter / score.step)
    ones = []
    for c in score.clips:
        an, step = (score.a.an, 1.0) if c.deck == "a" else (score.b.an, score.step)
        if c.n >= 6 and 0 <= c.src < len(an.barpos):
            ones.append((c.at - an.barpos[round(c.src)] / step) % bar)
    return all(min(abs(x - ones[0]), bar - abs(x - ones[0])) < 0.3 for x in ones)


def options(
    a: Analysis,
    a_semis: int,
    earliest: int,
    start: int,
    b: Analysis,
    style: str = "creative",
    length: str = "medium",
    recent: Sequence[str] = (),
    quick: bool = False,
    only: dict[str, Any] | None = None,
    rng: random.Random | None = None,
) -> list[Move]:
    """Every workable move from a to b, best first. `only` pins style/exit/entry/semis."""
    rng = rng or random.Random()
    only = {k: v for k, v in (only or {}).items() if v is not None}
    step, stretch = tempo_match(a.bpm, b.bpm)
    outs = exits(a, earliest, start, length)[:6]
    if "exit" in only:
        outs = [(a.snap_down(int(only["exit"])), 1.0)]
    ins = entries(b, length)
    if "entry" in only:
        e = b.snap_down(int(only["entry"]))
        lab = next((s.label for s in b.sections if s.start <= e < s.end), "song")
        if any(abs(e - d) <= b.meter for d in riffs(b)):
            lab = "riff"
        ins = [(e, lab, 1.0)]
    shifts = [int(only["semis"])] if "semis" in only else sorted(range(-5, 6), key=abs)
    weights = WEIGHTS.get(style, WEIGHTS["creative"])
    moves = []
    for ex, ex_score in outs:
        for en, label, en_score in ins:
            quiet, room = _quiet(b, en), 1.0 if "entry" in only else stay(b, en, length)
            ranked = []
            for k in shifts:
                da, db = Deck(a, a_semis), Deck(b, k)
                sa = np.arange(max(ex - 16, 0), max(ex, 1))
                before = en >= 16 * step and db.sings(en - 16 * step, 16 * step) > 0.5
                sb = (en - 16 * step if before else en) + np.arange(len(sa)) * step
                ranked.append((harmony(da, db, sa, sb) - 0.045 * abs(k), k, da, db))
            best = max(ranked, key=lambda r: r[0])
            plain = next((r for r in ranked if r[1] == 0), ranked[0])
            for name, build in BUILDERS.items():
                if ("style" in only and name != only["style"]) or (quick and name not in QUICK):
                    continue
                # where only drums overlap, a small change still makes one song follow the other smoothly
                near = name in ("riff_drop", "drum_bridge") and abs(best[1]) <= FAR_KEY
                har, k, da, db = best if name in HARMONIC or near else plain
                har += 0.045 * abs(k)
                pair = Pair(da, db, ex, en, label, step, stretch, har)
                score = build(pair)
                if score is None or (name in HARMONIC and sung_fit(score) < SUNG_FIT):
                    continue
                w = weights[name]
                if name in HARMONIC:
                    w *= 0.55 + 0.6 * har - 0.04 * abs(k) - 0.8 * abs(stretch - 1)
                elif name == "chord_bridge":
                    w *= 1.15 if key_match(da.key, db.key) < 0.5 else 0.55
                elif name == "drum_bridge":
                    w *= 1.1 if abs(stretch - 1) > 0.05 or key_match(da.key, db.key) < 0.5 else 0.75
                elif name == "back_to_back" and ex == music_end(a):
                    w *= 1.3
                if name not in QUICK:
                    w *= 1.0 if bars_agree(score) else 0.15
                    w *= float(np.clip(1.3 - 0.06 * dip(score), 0.2, 1))  # the renderer lifts the first 5 dB
                if quiet and name not in ("back_to_back", "long_blend"):
                    w *= 0.45  # nothing to land on
                if name in recent[-1:]:
                    w *= 0.4
                elif name in recent[-3:]:
                    w *= 0.7
                w *= room
                s = w * (0.6 + 0.4 * ex_score) * (0.7 + 0.3 * en_score) * rng.uniform(0.88, 1.12)
                moves.append(Move(name, ex, en, label, k, step, stretch, har, s))
    return sorted(moves, key=lambda m: -m.score)


def build(
    move: Move, a: Analysis, a_semis: int, b: Analysis, script: dict[str, Any] | None = None
) -> Score | None:
    pair = Pair(
        Deck(a, a_semis),
        Deck(b, move.semis),
        move.exit,
        move.entry,
        move.entry_label,
        move.step,
        move.stretch,
        move.harmony,
    )
    return custom(pair, script) if script else BUILDERS[move.style](pair)


def clashes(score: Score, har: float) -> bool:
    """Does a voice sing over music that it does not fit? Both the keys and the sung notes have to agree."""
    fit = voice_over(score)
    return fit is not None and (fit < SUNG_FIT or har < SAFE_HARMONY)


# --- which song next --------------------------------------------------------


def _era(t: Track) -> int:
    return (t.year or 2012) // 10


def affinity(
    now: Track, now_bpm: float, now_key: int, t: Track, energy: str, facts: Facts | None = None
) -> float:
    """How well t would follow `now`, fast enough for the whole library: from its tags, or better, what we know."""
    s = 0.0
    bpm, k = facts or (t.bpm, parse_camelot(t.key))
    if bpm:
        _, stretch = tempo_match(now_bpm, bpm)
        s += 1.1 * max(0, 1 - abs(stretch - 1) / 0.12)
        lean = {"chill": -0.004, "build": 0.003, "peak": 0.006}.get(energy, 0.0)
        s += float(np.clip(lean * (bpm - now_bpm), -0.3, 0.3))
    if k is not None:
        s += 1.3 * max(
            key_match(now_key, (k % 12 + d) % 12 + (12 if k >= 12 else 0)) - 0.12 * abs(d)
            for d in range(-3, 4)
        )
    g1, g2 = now.genre.lower(), t.genre.lower()
    if g1 and g1 == g2:
        s += 0.55
    elif {g1, g2} <= {"pop", "dance", "electronic", "r&b/soul", "hip-hop/rap", "rap"}:
        s += 0.3
    elif {g1, g2} <= {"rock", "alternative", "indie rock", "singer/songwriter", "hard rock"}:
        s += 0.35
    s += 0.25 - 0.12 * abs(_era(now) - _era(t))
    if t.lyrics:
        s += 0.15
    if t.artist == now.artist:
        s -= 0.5
    return s


def shortlist(
    pool: Sequence[Track],
    now: Track,
    now_bpm: float,
    now_key: int,
    played: Sequence[str],
    artists: Sequence[str],
    energy: str = "any",
    n: int = 6,
    known: Mapping[str, Facts] | None = None,
    rng: random.Random | None = None,
) -> list[Track]:
    """A varied handful of good next songs."""
    rng, known = rng or random.Random(), known or {}
    scored = []
    for t in pool:
        if t.id in played or song_name(t)[0] == song_name(now)[0]:  # nor another version or a cover
            continue
        s = affinity(now, now_bpm, now_key, t, energy, known.get(t.id)) + rng.uniform(0, 0.55)
        s -= 0.6 if t.artist in artists else 0
        s += 0.08 if t.id in known else 0
        scored.append((s, t))
    scored.sort(key=lambda x: -x[0])
    out: list[Track] = []
    for _, t in scored:
        if all(t.artist != o.artist for o in out):
            out.append(t)
        if len(out) == n:
            break
    return out
