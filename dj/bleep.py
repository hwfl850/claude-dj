"""Find swear words in a song and cover them with a beep.

The words come from listening to the vocals stem, and from the lyrics when there are any.
Only the vocals are covered, so the band plays on underneath.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import tempfile
from collections.abc import Callable
from difflib import SequenceMatcher
from pathlib import Path
from typing import NamedTuple

import numpy as np
import soundfile as sf

from .analysis import ensure, load_stem
from .config import CACHE_DIR, LISTEN_DIR, MIX_DIR, SR
from .models import Track

log = logging.getLogger("dj.bleep")
VERSION = 1
RATE = 16000
LONGEST = 20.0  # seconds the model hears at once
EARLY, LATE = 0.10, 0.12  # beep a little around the word: sung words have soft edges
SHORTEST, LONGEST_WORD = 0.28, 1.2
FADE = int(0.006 * SR)
TONE = 1000.0

BAD = re.compile(
    r"""^(?:
      \w*(?:fuc?k|shit|bitch|whore)\w*
    | (?:biatch|nigg|cunt|slut|faggot)\w*
    | mother?f\w* | mofo\w* | (?:god|gott?)dam\w*
    | (?:bad|dumb|jack|fat|punk|bitch|lazy|broke|smart|big|crazy)?ass | ass(?:es|hole|holes)
    | puss(?:y|ies) | dick(?:s|head|heads)? | cock(?:s|sucker|suckers)? | hoes? | bastards? | fags? | twats? | wank\w*
    | [a-z]+\*+[a-z]*
    )$""",
    re.VERBOSE,
)


class Word(NamedTuple):
    start: float
    end: float
    text: str


Span = tuple[float, float]


def is_bad(word: str) -> bool:
    w = re.sub(r"[^a-z*]", "", word.lower().replace("’", "").replace("'", ""))
    return bool(BAD.match(w))


def mask(line: str) -> str:
    """The same line with swear words starred out, for the page."""
    return re.sub(r"[\w*'’]+", lambda m: m[0][0] + "*" * (len(m[0]) - 1) if is_bad(m[0]) else m[0], line)


# --- listening


def _program() -> list[str]:
    """The command that turns wav files into timed words. Raises FileNotFoundError if not set up."""
    prog = next(LISTEN_DIR.glob("*/bin/sherpa-onnx-offline"), None)
    model = next(LISTEN_DIR.glob("*/encoder.int8.onnx"), None)
    if prog is None or model is None:
        raise FileNotFoundError("the word listener is not installed. Run bin/setup")
    d = model.parent
    parts = [f"--{k}={d / f'{k}.int8.onnx'}" for k in ("encoder", "decoder", "joiner")]
    return [
        str(prog),
        f"--tokens={d / 'tokens.txt'}",
        *parts,
        "--model-type=nemo_transducer",
        "--num-threads=3",
    ]


def _pieces(x: np.ndarray) -> list[tuple[int, int]]:
    """Cut at the quietest moments, so no word is split."""
    hop = RATE // 50
    n = len(x) // hop
    e = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1))
    most, out, i = int(LONGEST * 50), [], 0
    while i < n:
        j = min(i + most, n)
        if j < n:
            lo = i + most // 2
            j = lo + int(np.argmin(np.convolve(e[lo:j], np.ones(9) / 9, "same")))
        if e[i:j].max() > 0.004:
            out.append((i * hop, j * hop))
        i = j
    return out


def join(tokens: list[str], starts: list[float], lengths: list[float], at: float) -> list[Word]:
    """Word pieces to words. A piece that begins with a space begins a word."""
    out: list[Word] = []
    for tok, t, d in zip(tokens, starts, lengths, strict=True):
        text = tok.replace("▁", " ")
        if out and not text.startswith(" "):
            out[-1] = Word(out[-1].start, at + t + d, out[-1].text + text)
        else:
            out.append(Word(at + t, at + t + d, text.strip()))
    return out


def listen(track: Track, duration: float, progress: Callable[[str], None]) -> list[Word]:
    import soxr

    cmd = _program()
    ensure(track, [(0.0, duration)], progress)
    progress("listening for bad words")
    x = load_stem(track.id, "vocals")
    y = soxr.resample(x.mean(1), SR, RATE)
    cuts = _pieces(y)
    if not cuts:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for k, (a, b) in enumerate(cuts):
            files.append(f"{tmp}/{k:03}.wav")
            sf.write(files[-1], y[a:b] / max(np.abs(y[a:b]).max(), 0.05) * 0.7, RATE)
        r = subprocess.run([*cmd, *files], capture_output=True, text=True, timeout=180, check=False)
    rows = [json.loads(s) for s in (r.stdout + "\n" + r.stderr).splitlines() if s.startswith("{")]
    if r.returncode or len(rows) != len(cuts):
        raise RuntimeError(f"the word listener failed: {r.stderr[-200:]}")
    return [
        w
        for (a, _), row in zip(cuts, rows, strict=True)
        for w in join(row["tokens"], row["timestamps"], row["durations"], a / RATE)
    ]


# --- deciding what to cover


def _norm(word: str) -> str:
    return re.sub(r"[^a-z*]", "", word.lower())


def from_lyrics(lyrics: tuple[tuple[float, str], ...], heard: list[Word], duration: float) -> list[Span]:
    """Swear words the lyrics know about but the model did not hear, placed between the words it did."""
    out: list[Span] = []
    for i, (t0, line) in enumerate(lyrics):
        text = line.split()
        if not any(is_bad(w) for w in text):
            continue
        t1 = next((t for t, _ in lyrics[i + 1 :] if t > t0), duration)
        t1 = min(t1, t0 + max(3.0, 0.7 * len(text)))
        near = [w for w in heard if t0 - 0.6 <= w.start < t1 + 0.6]
        # anchors: (word number in the line, seconds)
        at: list[tuple[float, float]] = []
        m = SequenceMatcher(None, [_norm(w) for w in text], [_norm(w.text) for w in near], autojunk=False)
        for a, b, n in m.get_matching_blocks():
            for k in range(n):
                at += [(a + k, near[b + k].start), (a + k + 0.99, near[b + k].end)]
        if not at or at[0][0] > 0:
            at.insert(0, (0, min(t0, at[0][1] if at else t0)))
        if at[-1][0] < len(text) - 1:
            at.append((len(text), max(t1, at[-1][1])))
        n_, s_ = zip(*at, strict=True)
        for k, w in enumerate(text):
            if not is_bad(w):
                continue
            a, b = float(np.interp(k, n_, s_)), float(np.interp(k + 1, n_, s_))
            if any(is_bad(h.text) and h.start < b + 0.7 and h.end > a - 0.7 for h in heard):
                continue
            out.append((a - 0.15, b + 0.15))  # a guess, so cover more
    return out


def spans_of(heard: list[Word], lyrics: tuple[tuple[float, str], ...], duration: float) -> list[Span]:
    raw: list[Span] = from_lyrics(lyrics, heard, duration)
    for i, w in enumerate(heard):
        if not is_bad(w.text):
            continue
        after = heard[i + 1].start if i + 1 < len(heard) else duration
        # the model times where a word starts well, but often ends it too soon
        end = max(w.end, min(after, w.start + 0.55))
        raw.append((w.start - EARLY, min(max(end + LATE, w.start + SHORTEST), w.start + LONGEST_WORD)))
    out: list[Span] = []
    for a, b in sorted(raw):
        a, b = max(a, 0.0), min(b, duration)
        if out and a < out[-1][1] + 0.05:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        elif b > a:
            out.append((a, b))
    return out


def _file(track_id: str) -> Path:
    return CACHE_DIR / track_id / "bleeps.json"


def _read(track_id: str) -> tuple[list[Span], bool] | None:
    """What to cover, and whether the song was listened to (or only its lyrics read)."""
    try:
        d = json.loads(_file(track_id).read_text())
        return ([(a, b) for a, b in d["spans"]], d["listened"]) if d["version"] == VERSION else None
    except (OSError, ValueError, KeyError):
        return None


def known(track_id: str) -> bool:
    return _read(track_id) is not None


def prepare(track: Track, duration: float, progress: Callable[[str], None] = lambda _: None) -> list[Span]:
    """Listen to the song once and remember."""
    before = _read(track.id)
    if before and before[1]:
        return before[0]
    try:
        heard, full = listen(track, duration, progress), True
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        if before:
            return before[0]
        if not track.lyrics:
            raise RuntimeError(f"I couldn't check {track.title} for bad words: {e}") from e
        log.warning("using the lyrics alone for %s: %s", track.title, e)
        heard, full = [], False
    found = spans_of(heard, track.lyrics, duration)
    for old in MIX_DIR.glob(f"body-{track.id}*-clean.npy"):
        old.unlink(missing_ok=True)
    tmp = _file(track.id).with_suffix(".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps({"version": VERSION, "listened": full, "spans": found, "words": heard}))
    tmp.replace(_file(track.id))
    return found


# --- covering


def cover(x: np.ndarray, t0: float, found: list[Span]) -> np.ndarray:
    """`x` is vocals that start `t0` seconds into the song. Swear words become a beep as loud as the singing."""
    out = x
    for a, b in found:
        i, j = round((a - t0) * SR), round((b - t0) * SR)
        lo, hi = max(i, 0), min(j, len(x))
        if hi <= lo:
            continue
        if out is x:
            out = x.copy()
        k = np.arange(lo, hi)
        edge = np.clip(np.minimum(k - i, j - k) / FADE, 0, 1).astype(np.float32)[:, None]
        loud = float(np.sqrt(np.mean(x[lo:hi] ** 2)))
        tone = np.sin(2 * np.pi * TONE * (k - i) / SR).astype(np.float32)[:, None]
        out[lo:hi] = x[lo:hi] * (1 - edge) + tone * edge * float(np.clip(loud * 1.1, 0.03, 0.16))
    return out
