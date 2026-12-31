"""Turn a Score into sound, and a song into its playable "body"."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from . import audio as au
from . import bleep
from .analysis import Span, decode, ensure, load_stem, merge, missing, write_stem
from .config import MIX_DIR, SR, STEMS
from .planner import homecoming_of
from .transitions import Clip, Deck, Env, Score

GAPS = ("roll_slam", "echo_out", "spinback", "back_to_back")  # their silence is the point
SEAM = 0.012  # seconds of crossfade where a transition meets the plain songs


BODIES = 5  # songs kept ready to play, about 80 MB each
MARGIN = 1.0  # seconds a key-changed part is made longer on both sides, so that it can be used again
CONTEXT = 0.7  # seconds the stretcher wants to hear around the part it works on


def shift_tag(semis: int) -> str:
    """Part of a cached file's name. "k2": files without it may come from a version that did not really shift."""
    return f"{semis:+d}k2" if semis else "+0"


def _voices(deck: Deck, stem: str) -> str:
    """Name of a stem in this deck's key. Drums are never shifted."""
    return stem if not deck.semis or stem == "drums" else f"{stem}{shift_tag(deck.semis)}"


def prepare_stems(deck: Deck, spans: list[Span]) -> None:
    """Have these parts of all four stems, in the key of the deck."""
    track, end = deck.an.track, deck.an.duration
    spans = merge(spans)
    if not deck.semis:
        ensure(track, spans)
        return
    todo = [(max(t0 - MARGIN, 0.0), min(t1 + MARGIN, end)) for t0, t1 in _unshifted(deck, spans)]
    ensure(track, spans + [(t0 - CONTEXT, t1 + CONTEXT) for t0, t1 in todo])

    def make(job: tuple[str, Span]) -> None:
        stem, (t0, t1) = job
        i, j = round(t0 * SR), round(t1 * SR)
        x = load_stem(track.id, stem, i / SR - CONTEXT, j / SR + CONTEXT)
        if np.abs(x).max(initial=0) > 1e-3:
            out = np.array([0.0, (j - i) / SR])
            x = au.warp(x, out + CONTEXT, out, deck.semis, voice=stem == "vocals")
        write_stem(track.id, _voices(deck, stem), au._pad(x, j - i), i)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(make, [(s, part) for part in todo for s in STEMS if s != "drums"]))


def _unshifted(deck: Deck, spans: list[Span]) -> list[Span]:
    """Which of these parts have yet to be brought to the key of the deck."""
    return missing(deck.an.track.id, spans, [_voices(deck, s) for s in STEMS]) if deck.semis else []


def _read(deck: Deck, stem: str, t0: float, t1: float, clean: bool = False) -> np.ndarray:
    x = load_stem(deck.an.track.id, _voices(deck, stem), t0, t1) * deck.an.gain
    if clean and stem == "vocals":
        return bleep.cover(x, t0, bleep.prepare(deck.an.track, deck.an.duration))
    return x


def _int16(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def _mixed(deck: Deck, i: int, j: int, clean: bool) -> np.ndarray:
    """Samples i to j of the song put together from its stems, exactly as the plain song sounds there."""
    # the peak limiter is heard around a loud moment, so give it some room to settle
    i0, j1 = max(i - SR // 4, 0), j + SR // 4
    with ThreadPoolExecutor(4) as pool:
        x = sum(pool.map(lambda s: _read(deck, s, i0 / SR, j1 / SR, clean), STEMS))
    return au.limit(au._pad(x, j1 - i0))[i - i0 : j - i0]


def body(deck: Deck, clean: bool = False, start: float = 0.0, home: int | None = None) -> Path:
    """The whole song, level-matched, as raw int16 for the player.

    In another key only the part that will be heard in it is shifted: from `start` (seconds) to beat `home`, where
    the song returns to its own key, or to its end.
    """
    MIX_DIR.mkdir(parents=True, exist_ok=True)
    an = deck.an
    key = f"{shift_tag(deck.semis)}@{start:.2f}-{home}" if deck.semis else "+0"
    out = MIX_DIR / f"body-{an.track.id}{key}{'-clean' if clean else ''}.npy"
    if out.exists():
        out.touch()
        return out
    found = bleep.prepare(an.track, an.duration) if clean else []
    if deck.semis:
        song = np.load(body(Deck(an), clean))
        i = max(round(start * SR), 0)
        j = min(round(an.time(home) * SR), len(song)) if home is not None else len(song)
        prepare_stems(deck, [(i / SR - 0.25, j / SR + 0.25)])
        song[i:] = join(_int16(_mixed(deck, i, j, clean)), song[i:], j - i)
    elif found:
        song = np.load(body(deck))
        prepare_stems(deck, [(a - 0.25, b + 0.25) for a, b in found])
        for a, b in found:
            i, j = max(round(a * SR), 0), min(round(b * SR), len(song))
            song[i:j] = _int16(_mixed(deck, i, j, True))
    elif clean:
        return body(deck)
    else:
        song = _int16(au.limit(decode(an.track.path) * an.gain))
    tmp = out.with_suffix(".tmp.npy")
    np.save(tmp, song)
    tmp.replace(out)
    old = sorted(MIX_DIR.glob("body-*.npy"), key=lambda f: f.stat().st_mtime, reverse=True)
    for f in old[BODIES:]:
        f.unlink(missing_ok=True)
    return out


def join(first: np.ndarray, then: np.ndarray, at: int) -> np.ndarray:
    """One take up to sample `at`, the other from there, with a crossfade too short to hear."""
    n = len(then)
    at = min(at, len(first), n)
    k = min(int(0.012 * SR), at, n - at)
    out = np.concatenate([first[: at - k], then[at - k : n]])
    w = np.linspace(0, 1, k, dtype=np.float32)[:, None]
    out[at - k : at] = (first[at - k : at] * (1 - w) + then[at - k : at] * w).astype(np.int16)
    return out


def _plain(deck: Deck, t0: float, t1: float, clean: bool = False) -> np.ndarray:
    """A moment of the song as it plays on its own."""
    i, j = max(round(t0 * SR), 0), max(round(t1 * SR), 1)
    if deck.semis:
        return _mixed(deck, i, j, clean)
    return np.load(body(deck, clean), mmap_mode="r")[i:j].astype(np.float32) / 32767


def _sources(score: Score, clip: Clip) -> Span:
    """Which seconds of its song a clip plays."""
    deck, step = (score.a, 1.0) if clip.deck == "a" else (score.b, score.step)
    return deck.an.time(clip.src), deck.an.time(clip.src + clip.n * step)


def body_needs(deck: Deck, clean: bool = False, start: float = 0.0, home: int | None = None) -> list[Span]:
    """The parts of the stems that `body` takes."""
    out = [(t0 - 0.3, t1 + 0.3) for t0, t1 in bleep.prepare(deck.an.track, deck.an.duration)] if clean else []
    if deck.semis:
        room = 0.3 + MARGIN + CONTEXT
        out.append((start - room, (deck.an.duration if home is None else deck.an.time(home)) + room))
    return merge(out)


def needs(score: Score, clean: bool = False) -> dict[str, list[Span]]:
    """The parts of both songs that this mix, and the song after it, take from the stems."""
    room = {"a": CONTEXT, "b": CONTEXT}
    for d, deck in (("a", score.a), ("b", score.b)):
        if deck.semis:
            room[d] += MARGIN + CONTEXT
    out = {d: [(t0 - room[d], t1 + room[d]) for t0, t1 in s] for d, s in played(score).items()}
    if clean:
        out["a"] += body_needs(Deck(score.a.an), True)
        out["b"] += body_needs(Deck(score.b.an), True)
    return {d: merge(s) for d, s in out.items()}


def effort(score: Score) -> tuple[float, float]:
    """Seconds of music to split into stems and to shift before this mix can be made."""
    split = sum(
        t1 - t0
        for deck, parts in zip((score.a, score.b), needs(score).values(), strict=True)
        for t0, t1 in missing(deck.an.track.id, parts)
    )
    shift = sum(
        t1 - t0
        for deck, parts in zip((score.a, score.b), played(score).values(), strict=True)
        for t0, t1 in _unshifted(deck, parts)
    )
    return split, shift


def played(score: Score) -> dict[str, list[Span]]:
    """The seconds of both songs that have to be put together from stems."""
    out: dict[str, list[Span]] = {"a": [], "b": []}
    for c in score.clips:
        if not all(_silent(e) for e in c.lanes.values()):
            out[c.deck].append(_sources(score, c))
    a, b = score.a, score.b
    if a.semis:
        out["a"].append((a.an.time(score.a_start - 8) - 0.3, a.an.time(score.a_start) + 0.3))
    if b.semis:
        home = homecoming_of(score)
        end = b.an.duration if home is None else b.an.time(home)
        out["b"].append((_start(score) - 0.3, max(end, b.an.time(score.b_end + 8)) + 0.3))
    return {d: merge(s) for d, s in out.items()}


def _start(score: Score) -> float:
    """From where on the song that comes in can be heard on its own."""
    return max(score.b.an.time(score.b_end) - 1, 0.0)


def next_body(score: Score, clean: bool = False) -> Path:
    """The song that comes in, ready to play on after the mix."""
    if not score.b.semis:
        return body(score.b, clean)
    return body(score.b, clean, _start(score), homecoming_of(score))


def _at(env: Env, beats: np.ndarray, log: bool = False) -> np.ndarray:
    x, y = np.array([p[0] for p in env], float), np.array([p[1] for p in env], float)
    if log:
        return np.exp(np.interp(beats, x, np.log(y)))
    return np.interp(beats, x, y)


def _silent(env: Env | None) -> bool:
    return env is None or all(v == 0 for _, v in env)


def render(score: Score, clean: bool = False) -> np.ndarray:
    """float32 (n, 2). Starts exactly on beat a_start of a, ends exactly on b_end of b."""
    beats = np.arange(score.beats + 1)
    total = round(score.times[-1] * SR)
    sample_beats = np.interp(np.arange(total) / SR, score.times, beats)
    parts = {d: [(t0 - CONTEXT, t1 + CONTEXT) for t0, t1 in s] for d, s in played(score).items()}
    prepare_stems(score.a, parts["a"])
    prepare_stems(score.b, parts["b"])

    def one(clip: Clip) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, float]:
        deck, step = (score.a, 1.0) if clip.deck == "a" else (score.b, score.step)
        inner = np.arange(np.floor(clip.at) + 1, np.ceil(clip.at + clip.n))
        q = np.concatenate([[clip.at], inner, [clip.at + clip.n]])
        q = q[np.concatenate([[True], np.diff(q) > 1e-6])]
        out = np.interp(q, beats, score.times)
        src = np.array([deck.an.time(clip.src + (v - clip.at) * step) for v in q])
        i0 = round(out[0] * SR)
        n = round((out[-1] - out[0]) * SR)
        sb = sample_beats[i0 : i0 + n]
        n = len(sb)
        mix = np.zeros((n, 2), np.float32)
        t0 = src[0] - CONTEXT
        groups: dict[Env, list[str]] = {}
        for s in STEMS:
            if not _silent(clip.lanes[s]):
                groups.setdefault(clip.lanes[s], []).append(s)
        for env, names in groups.items():
            x = sum(_read(deck, s, t0, src[-1] + CONTEXT, clean) for s in names)
            y = au.warp(x, src - t0, out)
            mix[: len(y)] += y[:n] * _at(env, sb)[:, None].astype(np.float32)[: len(y)]
        if clip.stop:
            sec = min(np.interp(clip.at + clip.stop, beats, score.times) - out[0], n / SR)
            y = au.brake(mix, sec)
            mix = au._pad(y, n)
        if clip.hp:
            mix = au.sweep(mix, _at(clip.hp, sb, log=True), "highpass")
        if clip.lp:
            mix = au.sweep(mix, _at(clip.lp, sb, log=True), "lowpass")
        first, last = clip.at <= 1e-6, clip.at + clip.n >= score.beats - 1e-6
        mix = au.fade_edges(mix, 0 if first else 0.004, 0 if last else 0.008)
        none = np.zeros((0, 2), np.float32)
        es = mix * _at(clip.echo, sb)[:, None] if not _silent(clip.echo) else none
        vs = mix * _at(clip.verb, sb)[:, None] if not _silent(clip.verb) else none
        beat = float(np.interp(clip.at + 1, beats, score.times) - out[0])
        return i0, mix, es.astype(np.float32), vs.astype(np.float32), clip.echo_beats * beat

    master = np.zeros((total, 2), np.float32)
    wet = np.zeros_like(master)
    clips = [c for c in score.clips if not all(_silent(e) for e in c.lanes.values())]
    with ThreadPoolExecutor(5) as pool:
        for i0, dry, es, vs, delay in pool.map(one, clips):
            m = min(len(dry), total - i0)
            master[i0 : i0 + m] += dry[:m]
            if len(es):
                wet[i0:] += au.echo(es, delay, 0.62, total - i0)
            if len(vs):
                wet[i0:] += au.reverb(vs, total - i0)
    for f in score.fx:
        i0 = round(float(np.interp(f.at, beats, score.times)) * SR)
        i1 = round(float(np.interp(min(f.at + f.n, score.beats), beats, score.times)) * SR)
        if f.kind == "riser":
            y = au.fade_edges(au.riser((i1 - i0) / SR, 0.11 * f.level), 0.01, 0.01)
        elif f.kind == "impact":
            y = au.impact(0.3 * f.level)
        else:
            y = au.pad_chord(f.notes, (i1 - i0) / SR + 0.1, 0.10 * f.level)
            y = y * _pump(len(y), sample_beats[i0:])[:, None]
            rv = au.reverb(y * 0.35, total - i0)
            wet[i0:] += rv
        m = min(len(y), total - i0)
        master[i0 : i0 + m] += y[:m]
    if score.style not in GAPS:
        ride = _ride(score, master, sample_beats)[:, None]
        master *= ride
        wet *= ride
    # effects must be gone when the plain song takes over
    fade = np.interp(sample_beats, [score.beats - 2, score.beats - 0.05], [1, 0])
    out = au.limit(master + wet * fade[:, None].astype(np.float32))
    return _seams(score, out, clean)


def _level(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(x**2) + 1e-7)) if len(x) else -70.0


def _ride(score: Score, x: np.ndarray, sample_beats: np.ndarray, most: float = 5.0) -> np.ndarray:
    """Fader riding: lift passages that thin out as stems leave, never touching the two ends."""
    around = []
    for deck, beat, side in ((score.a, score.a_start, -8), (score.b, score.b_end, 8)):
        t0, t1 = sorted((deck.an.time(beat), deck.an.time(beat + side)))
        around.append(_level(_plain(deck, t0, t1)))
    n = score.beats
    cuts = np.searchsorted(sample_beats, np.arange(n + 1))
    now = np.array([_level(x[cuts[max(i - 1, 0)] : cuts[min(i + 2, n)]]) for i in range(n)])
    want = np.linspace(around[0], around[1], n) - 1.5
    gain = np.clip(want - now, 0, most)
    gain = np.convolve(np.pad(gain, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    gain[0] = 0
    gain[-3:] = 0
    db = np.interp(sample_beats, np.arange(n) + 0.5, gain)
    return (10 ** (db / 20)).astype(np.float32)


def _pump(n: int, sb: np.ndarray) -> np.ndarray:
    """Sidechain-like breathing on every beat."""
    phase = np.resize(sb % 1.0, n) if len(sb) < n else sb[:n] % 1.0
    return (0.45 + 0.55 * np.clip(phase / 0.45, 0, 1) ** 0.8).astype(np.float32)


def _seams(score: Score, y: np.ndarray, clean: bool = False) -> np.ndarray:
    """Hide the joins: the first and last instants are the plain songs themselves."""
    n = int(SEAM * SR)
    w = np.linspace(0, 1, n, dtype=np.float32)[:, None]
    t = score.a.an.time(score.a_start)
    head = au._pad(_plain(score.a, t, t + SEAM, clean), n)
    y[:n] = head * (1 - w) + y[:n] * w
    j = round(score.b.an.time(score.b_end) * SR)
    tail = _plain(score.b, max(j - n, 0) / SR, j / SR, clean)
    y[-len(tail) :] = y[-len(tail) :] * (1 - w[-len(tail) :]) + tail * w[-len(tail) :]
    return y


def lane_curves(score: Score, points: int = 64) -> dict[str, dict[str, list[float]]]:
    """Gain of every stem of both songs across the transition, for the page."""
    at = np.linspace(0, score.times[-1], points)
    q = np.interp(at, score.times, np.arange(score.beats + 1))
    out = {d: {s: np.zeros(points) for s in STEMS} for d in "ab"}
    for c in score.clips:
        inside = (q >= c.at - 1e-6) & (q <= c.at + c.n + 1e-6)
        for s in STEMS:
            g = _at(c.lanes[s], q) * inside
            out[c.deck][s] = np.maximum(out[c.deck][s], g)
    return {d: {s: [round(float(v), 3) for v in out[d][s]] for s in STEMS} for d in "ab"}


def deck_map(score: Score) -> dict[str, Any]:
    """Where in each song we are, for every quarter beat (NaN = that song is silent)."""
    q = np.arange(0, score.beats + 0.01, 0.25)
    maps: dict[str, list[float | None]] = {}
    for d, deck, step in (("a", score.a, 1.0), ("b", score.b, score.step)):
        row: list[float | None] = [None] * len(q)
        for c in score.clips:
            if c.deck != d or all(_silent(e) for e in c.lanes.values()):
                continue
            for i, v in enumerate(q):
                if c.at - 1e-6 <= v < c.at + c.n - 1e-6 and any(
                    _at(e, np.array([v]))[0] > 0.02 for e in c.lanes.values()
                ):
                    row[i] = round(deck.an.time(c.src + (v - c.at) * step), 3)
        maps[d] = row
    return {"t": [round(float(x), 3) for x in np.interp(q, np.arange(score.beats + 1), score.times)], **maps}
