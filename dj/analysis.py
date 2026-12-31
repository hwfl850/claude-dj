"""Turn an audio file into musical knowledge: beats, bars, key, stems, sections, hook.

Heavy work (GPU + numpy). Runs in the worker process, never in the audio process.
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import re
import subprocess
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from . import songs
from .config import CACHE_DIR, SR, STEMS
from .models import Track

log = logging.getLogger(__name__)

ENV_HOP = 882  # 20 ms

TARGET_LUFS = -13.0

MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
CAMELOT_MAJOR = (8, 3, 10, 5, 12, 7, 2, 9, 4, 11, 6, 1)  # C, Db, D ... -> number + "B"
CAMELOT_MINOR = (5, 12, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10)  # Cm, C#m ... -> number + "A"


@dataclass(frozen=True)
class Section:
    start: int  # beat index
    end: int
    label: str
    energy: float
    vocals: float
    pickup: float = 0.0  # beats of vocal that begin before `start`


@dataclass(frozen=True, eq=False)
class Analysis:
    track: Track
    duration: float
    gain: float  # linear, brings the song to TARGET_LUFS
    bpm: float
    meter: int
    beats: np.ndarray  # seconds
    barpos: np.ndarray  # 0 = downbeat
    key: int  # 0-11 tonic, +12 when minor
    tonal: np.ndarray  # (beats, 12) chroma of bass + other
    vocal: np.ndarray  # (beats, 12) chroma of vocals
    stem_db: np.ndarray  # (beats, 4) loudness per stem
    vocal_on: np.ndarray  # (beats,) bool
    env: np.ndarray  # (frames, 4) 0..1 per ENV_HOP, for the page
    wave: np.ndarray  # (points, 3) low/mid/high 0..1
    sections: tuple[Section, ...]
    hook: Section
    first_sound: float
    last_sound: float

    @property
    def camelot(self) -> str:
        return camelot(self.key)

    def time(self, beat: float) -> float:
        """Seconds of a (fractional, possibly out of range) beat index."""
        n = len(self.beats)
        if beat < 0:
            return float(self.beats[0] + beat * (self.beats[1] - self.beats[0]))
        if beat > n - 1:
            return float(self.beats[-1] + (beat - n + 1) * (self.beats[-1] - self.beats[-2]))
        return float(np.interp(beat, np.arange(n), self.beats))

    def beat_at(self, seconds: float) -> float:
        return float(np.interp(seconds, self.beats, np.arange(len(self.beats))))

    def downbeats(self) -> np.ndarray:
        return np.flatnonzero(self.barpos == 0)

    def snap_down(self, beat: float) -> int:
        d = self.downbeats()
        return int(d[np.argmin(np.abs(d - beat))])

    def sections_json(self) -> list[dict[str, Any]]:
        return [
            {"start": self.time(s.start), "end": self.time(s.end), "label": s.label} for s in self.sections
        ]

    def hook_json(self) -> list[float]:
        return [self.time(self.hook.start), self.time(self.hook.end)]


def camelot(key: int) -> str:
    return f"{CAMELOT_MINOR[key - 12]}A" if key >= 12 else f"{CAMELOT_MAJOR[key]}B"


def parse_camelot(text: str | None) -> int | None:
    m = re.fullmatch(r"(\d{1,2})([AB])", text or "")
    if not m:
        return None
    n = int(m[1])
    table = CAMELOT_MINOR if m[2] == "A" else CAMELOT_MAJOR
    return table.index(n) + (12 if m[2] == "A" else 0) if n in table else None


def decode(path: str | Path) -> np.ndarray:
    """Any audio file -> float32 (n, 2) at SR."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0"]
    cmd += ["-ar", str(SR), "-ac", "2", "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy()


# --- models -----------------------------------------------------------------

_models: dict[str, Any] = {}


def _device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def _splitter() -> tuple[Callable[[np.ndarray], np.ndarray], int, list[int]]:
    """The stem model: (pieces, 2, samples) -> (pieces, 4, 2, samples), its piece length, and where STEMS are.

    It runs on MLX, three times as fast as PyTorch and the same to within the rounding of a 16-bit file. PyTorch is
    there in case MLX is not.
    """
    if "demucs" in _models:
        return _models["demucs"]
    import torch
    from demucs.pretrained import get_model

    model = get_model("htdemucs").models[0].eval()
    size = int(model.samplerate * model.segment)
    try:
        import mlx.core as mx
        from demucs_mlx.mlx_convert import convert_single_model

        fast = convert_single_model(model)
        fast.eval()
        mx.set_cache_limit(1 << 30)
        forward = mx.compile(lambda z: fast(z))

        def run(pieces: np.ndarray) -> np.ndarray:
            return np.array(forward(mx.array(pieces)))

        run(np.zeros((2, 2, size), np.float32))
    except Exception as e:  # noqa: BLE001 - whatever is wrong with it, the music goes on
        log.warning("splitting songs the slow way: %s", e)
        model = model.to(_device())

        def run(pieces: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return model(torch.from_numpy(pieces).to(_device())).cpu().numpy()

    order = [model.sources.index(s) for s in STEMS]
    _models["demucs"] = run, size, order
    return _models["demucs"]


def separate(x: np.ndarray, i: int = 0, j: int | None = None) -> np.ndarray:
    """(n, 2) -> (4, j - i, 2): the stems of samples i to j. They always sum back to the original exactly.

    The model hears a song in overlapping pieces that fade into each other. A part is made from the very same pieces
    as the whole song would be, so it sounds the same and only costs its own length.
    """
    run, size, order = _splitter()
    n = len(x)
    j = n if j is None else j
    mean, std = x.mean(), x.std() + 1e-8
    fade = np.minimum(np.arange(1, size + 1), np.arange(size, 0, -1)).astype(np.float32) / (size // 2)
    out, total = np.zeros((4, 2, j - i), np.float32), np.zeros(j - i, np.float32)
    starts = [s for s in range(0, n, int(0.75 * size)) if s < j and s + size > i]
    for k in range(0, len(starts), 2):
        some = starts[k : k + 2]
        # the last piece of a song is short: it hears more of what came before it, and silence after
        heard = [s - max(s + size - n, 0) // 2 for s in some]
        pieces = np.zeros((len(some), 2, size), np.float32)
        for piece, h in zip(pieces, heard, strict=True):
            a, b = max(h, 0), min(h + size, n)
            piece[:, a - h : b - h] = (x[a:b].T - mean) / std
        for s, h, y in zip(some, heard, run(pieces), strict=True):
            a, b = max(s, i), min(s + size, n, j)
            w = fade[a - s : b - s]
            out[..., a - i : b - i] += w * y[order][..., a - h : b - h]
            total[a - i : b - i] += w
    stems = (out / total * std + mean).transpose(0, 2, 1).astype(np.float32)
    stems[STEMS.index("other")] += x[i:j] - stems.sum(0)
    return stems


def detect_beats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from beat_this.inference import Audio2Beats

    if "beats" not in _models:
        _models["beats"] = Audio2Beats(checkpoint_path="final0", device=_device(), dbn=False)
    b, d = _models["beats"](x.mean(1), SR)
    return np.asarray(b, float), np.asarray(d, float)


# --- rhythm -----------------------------------------------------------------


def _runs(raw: np.ndarray, period: float) -> list[np.ndarray]:
    """Stretches of raw beats that share one pulse. A held note or a cut starts a new one."""
    runs, cur, local = [], [raw[0]], period
    for b in raw[1:]:
        steps = (b - cur[-1]) / local
        n = max(round(steps), 1)
        if abs(steps - n) < 0.2 and n <= 8:
            local = 0.85 * local + 0.15 * float(np.clip((b - cur[-1]) / n, 0.9 * period, 1.1 * period))
            cur.append(b)
        else:
            runs.append(cur)
            cur = [b]
    runs.append(cur)
    out: list[list[float]] = []
    for r in (r for r in runs if len(r) >= 6):  # shorter ones are detection slips
        steps = (r[0] - out[-1][-1]) / period if out else 0.5
        if out and abs(steps - round(steps)) < 0.12:
            out[-1].extend(r)
        else:
            out.append(list(r))
    return [np.array(r) for r in out] or [raw]


def _smooth_run(t: np.ndarray, period: float) -> np.ndarray:
    """One beat per count through a run, following the players but not the detection jitter."""
    k = np.concatenate([[0], np.cumsum(np.maximum(np.round(np.diff(t) / period), 1))])
    out = np.empty(int(k[-1]) + 1)
    for g in range(len(out)):
        w = np.exp(-0.5 * ((k - g) / 3.0) ** 2) + 1e-9
        mk, mt = np.average(k, weights=w), np.average(t, weights=w)
        slope = np.average((k - mk) * (t - mt), weights=w) / np.average((k - mk) ** 2, weights=w)
        out[g] = mt + slope * (g - mk)
    return out


def _constant(raw: np.ndarray, run: np.ndarray, period: float) -> tuple[float, float] | None:
    """(period, offset) if the whole song sits on one machine-steady grid.

    Detections on the half beat count as agreement: trackers slip there in sparse passages.
    """
    k = np.concatenate([[0], np.cumsum(np.maximum(np.round(np.diff(run) / period), 1))])
    slope, inter = np.polyfit(k, run, 1)
    for _ in range(4):
        k = np.round(2 * (raw - inter) / slope) / 2
        res = np.abs(raw - (slope * k + inter))
        ok = res < 0.03
        if ok.sum() < 8:
            return None
        slope, inter = np.polyfit(k[ok], raw[ok], 1)
    if np.mean(res < 0.03) < 0.78 or np.median(res) > 0.013:
        return None
    return float(slope), float(inter)


def regular_grid(raw: np.ndarray, duration: float) -> np.ndarray:
    """Clean raw detections into one beat per count, from the start to the end of the file.

    Machine-made songs get an exact constant grid; played ones a smoothed, drifting grid that
    may pause where the band does.
    """
    if len(raw) < 8:
        return np.arange(0, max(duration, 8), 0.5)
    period = float(np.median(np.diff(raw)))
    runs = _runs(raw, period)
    fit = _constant(raw, max(runs, key=len), period)
    if fit:
        slope, inter = fit
        grid = slope * np.arange(np.floor(-inter / slope), np.ceil((duration - inter) / slope) + 1) + inter
        return grid[(grid >= -0.02) & (grid <= duration + 0.02)].clip(0, duration)
    parts = [_smooth_run(r, period) for r in runs]
    grid = parts[0]
    for nxt in parts[1:]:
        gap = nxt[0] - grid[-1]
        if gap <= 0.3 * period:
            nxt = nxt[nxt > grid[-1] + 0.6 * period]
            gap = nxt[0] - grid[-1] if len(nxt) else 0
        fill = np.linspace(grid[-1], grid[-1] + gap, max(round(gap / period), 1) + 1)[1:-1]
        grid = np.concatenate([grid, fill, nxt])
    first, last = np.diff(grid[:9]).mean(), np.diff(grid[-9:]).mean()
    before = np.arange(grid[0] - first, -0.02, -first)[::-1]
    after = np.arange(grid[-1] + last, duration + 0.02, last)
    return np.concatenate([before, grid, after]).clip(0, duration)


def refine_phase(grid: np.ndarray, drums: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Shift the grid by up to 35 ms so beats sit on the drum attacks."""
    hop = 110  # 2.5 ms
    src = drums if np.sqrt((drums**2).mean()) > 0.08 * np.sqrt((x**2).mean()) else x
    mono = src.mean(1)
    n = len(mono) // hop
    e = np.log1p(200 * np.sqrt((mono[: n * hop].reshape(n, hop) ** 2).mean(1)))
    on = np.maximum(0, e[2:] - e[:-2])
    offs = np.arange(-14, 15)
    base = np.round(grid * SR / hop).astype(int)
    score = np.array([on[np.clip(base + o, 0, len(on) - 1)].mean() for o in offs])
    score = np.convolve(score, [0.25, 0.5, 0.25], "same") * (1 - 0.01 * np.abs(offs))
    best = offs[int(np.argmax(score))]
    return grid + (best + 1) * hop / SR if score.max() > 1.15 * score.mean() else grid


def bar_positions(grid: np.ndarray, downs: np.ndarray) -> tuple[np.ndarray, int]:
    """Viterbi over the position in the bar, so odd half bars do not derail the count."""
    period = np.median(np.diff(grid))
    gap = np.median(np.diff(downs)) / period if len(downs) > 3 else 4
    meter = 3 if 2.6 < gap < 3.4 else 4
    n = len(grid)
    hit = np.zeros(n)
    if len(downs):
        near = np.abs(grid[:, None] - downs[None]).min(1)
        hit = (near < 0.25 * period).astype(float)
    cost = np.zeros(meter)
    back = np.zeros((n, meter), int)
    for i in range(n):
        stay = np.roll(cost, 1)
        jump = cost.min() + 3.5
        take = jump < stay
        back[i] = np.where(take, int(np.argmin(cost)), (np.arange(meter) - 1) % meter)
        cost = np.minimum(stay, jump)
        cost = cost + np.where(np.arange(meter) == 0, 1 - hit[i], hit[i])
    pos = np.empty(n, int)
    pos[-1] = int(np.argmin(cost))
    for i in range(n - 1, 0, -1):
        pos[i - 1] = back[i][pos[i]]
    return pos, meter


def counted_double(grid: np.ndarray, tagged: float | None) -> bool:
    """The tracker counted twice as fast as rekordbox, and faster than anyone would dance."""
    bpm = 60 / float(np.median(np.diff(grid)))
    return bool(tagged) and bpm > 150 and abs(bpm / tagged - 2) < 0.1


def half_time(
    grid: np.ndarray, downs: np.ndarray, phrases: tuple[tuple[float, str], ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Every other beat, and every other downbeat: the ones rekordbox's phrases start on."""
    starts = np.flatnonzero(bar_positions(grid, downs)[0] == 0)
    odd = int(np.mean(starts % 2) > 0.5) if len(starts) else 0
    bars = grid[starts[starts % 2 == odd]]
    period = float(np.median(np.diff(grid)))
    hits = [
        sum(np.abs(bars[c::2] - t).min() < period for t, _ in phrases) if len(bars) > 1 else 0 for c in (0, 1)
    ]
    return grid[odd::2], bars[int(hits[1] > hits[0]) :: 2]


# --- harmony ----------------------------------------------------------------


def beat_chroma(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    import librosa

    y = librosa.resample(x.mean(1), orig_sr=SR, target_sr=22050, res_type="soxr_mq")
    c = librosa.feature.chroma_cqt(y=y, sr=22050, hop_length=1024, norm=None, n_octaves=6)
    frames = np.clip((np.append(grid, grid[-1] + 0.5) * 22050 / 1024).astype(int), 0, c.shape[1])
    cum = np.concatenate([np.zeros((12, 1)), np.cumsum(c, 1)], 1)
    a, b = frames[:-1], np.maximum(frames[1:], frames[:-1] + 1).clip(max=c.shape[1])
    return ((cum[:, b] - cum[:, a.clip(max=c.shape[1] - 1)]) / np.maximum(b - a, 1)).T.astype(np.float32)


def estimate_key(chroma: np.ndarray, hint: int | None) -> int:
    v = np.sqrt(chroma).mean(0)
    v = (v - v.mean()) / (v.std() + 1e-9)
    scores = np.empty(24)
    for i in range(12):
        for off, prof in ((0, MAJOR), (12, MINOR)):
            p = np.roll(prof, i)
            scores[i + off] = np.mean(v * (p - p.mean()) / p.std())
    if hint is not None:
        scores[hint] += 0.12  # rekordbox agrees: break near ties
    return int(np.argmax(scores))


# --- structure --------------------------------------------------------------


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = re.sub(r"\(.*?\)|\[.*?\]", " ", text)
    return re.sub(r"[^a-z0-9 ]", "", text).strip()


def repeated_lines(track: Track) -> np.ndarray:
    """Per lyric line, how chorus-like it is: repeats far apart in time, title words."""
    lines = [_norm(t) for _, t in track.lyrics]
    times = np.array([t for t, _ in track.lyrics])
    title = _norm(re.split(r" - |\(|\[", track.title)[0])
    score = np.zeros(len(lines))
    for i, a in enumerate(lines):
        if len(a) < 3:
            continue
        far = [
            j
            for j, b in enumerate(lines)
            if abs(times[j] - times[i]) > 15 and (a == b or (len(a) > 12 and (a in b or b in a)))
        ]
        groups = len({int(times[j] // 20) for j in far})
        score[i] = min(groups, 3) / 3
        if title and len(title) > 2 and title in a:
            score[i] += 0.35
    return score


def find_structure(
    track: Track,
    grid: np.ndarray,
    barpos: np.ndarray,
    meter: int,
    stem_db: np.ndarray,
    vocal_on: np.ndarray,
    tonal: np.ndarray,
) -> tuple[tuple[Section, ...], Section]:
    downs = np.flatnonzero(barpos == 0)
    downs = downs[downs < len(grid) - 1]
    if len(downs) < 6:
        whole = Section(0, len(grid) - 1, "song", 1.0, float(vocal_on.mean()))
        return (whole,), whole
    ends = np.append(downs[1:], len(grid) - 1)
    lin = 10 ** (stem_db / 20)
    total = 20 * np.log10(np.sqrt((lin**2).sum(1)) + 1e-6)
    bar = lambda v: np.array([v[a:b].mean(0) for a, b in zip(downs, ends)])
    b_tot, b_voc = bar(total), bar(vocal_on.astype(float))
    b_stem = np.clip(bar(stem_db), -60, 0)
    ref = np.percentile(b_tot, 90)
    energy = np.clip((b_tot - ref + 14) / 15, 0, 1)
    drums_on = b_stem[:, 0] > np.percentile(b_stem[:, 0], 85) - 11

    # chorus-ness from lyrics, painted onto bars
    n = len(downs)
    lyr = np.zeros(n)
    starts = np.zeros(n)
    rep = repeated_lines(track)
    times = [t for t, _ in track.lyrics]
    for i, t in enumerate(times):
        t1 = times[i + 1] if i + 1 < len(times) else t + 5
        a = int(np.searchsorted(grid[downs], t + 0.25 * (grid[1] - grid[0]) * meter, "right")) - 1
        b = int(np.searchsorted(grid[downs], min(t1, t + 8), "right")) - 1
        for k in range(max(a, 0), max(b, a) + 1):
            if k < n:
                lyr[k] = max(lyr[k], rep[i])
        if 0 <= a < n and rep[i] > 0.3 and (i == 0 or rep[i - 1] < rep[i] - 0.25):
            starts[a] = 1
    rb = np.zeros(n)
    for i, (t, label) in enumerate(track.phrases):
        t1 = track.phrases[i + 1][0] if i + 1 < len(track.phrases) else grid[-1]
        if "chorus" in label.lower():
            rb[(grid[downs] >= t - 0.2) & (grid[downs] < t1 - 0.2)] = 1

    # novelty: how different the next 4 bars are from the previous 4
    ch = bar(tonal)
    ch = ch / (np.linalg.norm(ch, axis=1, keepdims=True) + 1e-9)
    feat = np.hstack([b_stem / 12, ch * 1.2, b_voc[:, None] * 1.5, lyr[:, None] * 2])
    nov = np.zeros(n)
    for i in range(1, n):
        a, b = feat[max(0, i - 4) : i].mean(0), feat[i : i + 4].mean(0)
        nov[i] = np.linalg.norm(a - b) + 0.6 * np.linalg.norm(feat[i] - feat[i - 1])
    nov = nov / (np.percentile(nov, 95) + 1e-9)
    nov = nov + 0.8 * starts
    for t, _ in track.phrases:
        k = int(np.argmin(np.abs(grid[downs] - t)))
        nov[k] += 0.35
    bounds = [0]
    for i in np.argsort(-nov):
        if nov[i] < 0.62:
            break
        if min(abs(i - b) for b in bounds) >= 4 and n - i >= 3:
            bounds.append(int(i))
    bounds = sorted(bounds) + [n]

    voc_bars = np.flatnonzero(b_voc > 0.4)
    first_v = voc_bars[0] if len(voc_bars) else n
    last_v = voc_bars[-1] if len(voc_bars) else -1
    has_lyr = rep.max(initial=0) > 0.3
    raw: list[tuple[int, int, str, float, float, float]] = []
    for a, b in itertools.pairwise(bounds):
        e, v, ly = float(energy[a:b].mean()), float(b_voc[a:b].mean()), float(lyr[a:b].mean())
        chorusness = (
            0.55 * ly + 0.3 * e + 0.15 * rb[a:b].mean() if has_lyr else 0.6 * e + 0.4 * rb[a:b].mean()
        )
        if v > 0.35 and chorusness > (0.52 if has_lyr else 0.8):
            label = "chorus"
        elif b <= first_v + 1:
            label = "intro"
        elif a > last_v:
            label = "outro"
        elif v < 0.3:
            label = "drop" if e > 0.75 and drums_on[a:b].mean() > 0.7 else "break"
        else:
            label = "verse"
        if raw and raw[-1][2] == label:  # one long chorus, not four short ones
            p, n0, n1 = raw[-1], raw[-1][1] - raw[-1][0], b - a
            mean = [(p[i] * n0 + q * n1) / (n0 + n1) for i, q in ((3, e), (4, v), (5, chorusness))]
            raw[-1] = (p[0], b, label, mean[0], mean[1], mean[2])
        else:
            raw.append((a, b, label, e, v, chorusness))

    def pickup(a: int) -> float:
        beat = downs[a]
        cand = (
            [grid[beat] - t for t in times if 0.05 < grid[beat] - t < 2.2 * (grid[beat] - grid[beat - 1])]
            if beat > 2
            else []
        )
        return round(float(max(cand) / (grid[beat] - grid[beat - 1])), 2) if cand else 0.0

    sections = tuple(
        Section(int(downs[a]), int(downs[b]) if b < n else len(grid) - 1, lab, e, v, pickup(a))
        for a, b, lab, e, v, _ in raw
    )

    # the hook: best 8 bars that begin on a boundary (or a chorus line)
    w = 8
    best, best_score = 0, -1.0
    heads = {r[0] for r in raw if r[2] in ("chorus", "drop")}
    cands = set(bounds[:-1])
    for a in cands:
        if a + 4 > n:
            continue
        sl = slice(a, min(a + w, n))
        s = 0.45 * lyr[sl].mean() + 0.35 * energy[sl].mean() + 0.12 * rb[sl].mean()
        s += 0.12 * starts[a] + 0.08 * drums_on[sl].mean() + 0.1 * min(nov[a], 1.5)
        s += 0.22 if a in heads else 0.0
        rel = a / n
        s -= 0.2 if rel > 0.68 else 0.0  # leave some song to play after it
        s -= 0.05 * rel
        if s > best_score:
            best, best_score = a, s
    end = min(best + w, n - 1)
    sl = slice(best, end)
    label = "chorus" if b_voc[sl].mean() > 0.3 else "drop"
    hook = Section(
        int(downs[best]),
        int(downs[end]),
        label,
        float(energy[sl].mean()),
        float(b_voc[sl].mean()),
        pickup(best),
    )
    return sections, hook


# --- pictures ---------------------------------------------------------------


def waveform(x: np.ndarray, points: int = 1200) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    mono = x.mean(1)
    out = []
    for args in ((160, "low"), ((160, 2500), "band"), (2500, "high")):
        y = sosfilt(butter(3, args[0], args[1], fs=SR, output="sos"), mono)
        edges = np.linspace(0, len(y), points + 1).astype(int)
        cum = np.concatenate([[0], np.cumsum(y.astype(float) ** 2)])
        r = np.sqrt((cum[edges[1:]] - cum[edges[:-1]]) / np.maximum(np.diff(edges), 1))
        out.append(np.clip(r / (np.percentile(r, 98) + 1e-9), 0, 1) ** 0.8)
    return np.stack(out, 1).astype(np.float32)


# --- cache ------------------------------------------------------------------


def folder(track_id: str) -> Path:
    return CACHE_DIR / track_id


def is_ready(track_id: str) -> bool:
    """Do we know this song? Its stems may still have to be made, see `missing`."""
    return songs.duration(track_id) is not None


def load(track: Track) -> Analysis:
    info, arrays = songs.get(track.id)
    sections = tuple(Section(**s) for s in info.pop("sections"))
    return Analysis(track=track, sections=sections, hook=Section(**info.pop("hook")), **info, **arrays)


def samples(track_id: str) -> int:
    """Length of an analysed song."""
    return round((songs.duration(track_id) or 0) * SR)


def write_stem(track_id: str, name: str, x: np.ndarray, start: int = 0, whole: bool = False) -> Path:
    """Keep a stem, or the part of it that begins at sample `start`."""
    out = folder(track_id) / (f"{name}.flac" if whole else f"{name}@{start}-{start + len(x)}.flac")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.flac")
    sf.write(tmp, np.clip(x, -1, 1), SR, "PCM_16")
    return tmp.replace(out)


def find_stem(track_id: str, name: str, t0: float, t1: float | None) -> tuple[Path, int] | None:
    """The file that holds this part of a stem, and the sample of the song it begins with."""
    d = folder(track_id)
    whole = d / f"{name}.flac"
    if whole.exists():
        return whole, 0
    parts = [p for p in d.glob(f"{name}@*.flac") if not p.name.endswith(".tmp.flac")]
    if not parts:
        return None
    n = samples(track_id)
    a, b = max(round(t0 * SR), 0), n if t1 is None else min(round(t1 * SR), n)
    for p in parts:
        i, j = (int(v) for v in p.stem.rpartition("@")[2].split("-"))
        if i <= a and b <= j:
            return p, i
    return None


def load_stem(track_id: str, name: str, t0: float = 0.0, t1: float | None = None) -> np.ndarray:
    """Read part of one stem; ranges outside the song are filled with silence."""
    found = find_stem(track_id, name, t0, t1)
    if found is None:
        raise FileNotFoundError(f"the {name} of this song are not there")
    path, start = found
    with sf.SoundFile(path) as f:
        a = round(t0 * SR) - start
        b = f.frames if t1 is None else round(t1 * SR) - start
        out = np.zeros((max(b - a, 0), 2), np.float32)
        s, e = max(a, 0), min(b, f.frames)
        if e > s:
            f.seek(s)
            out[s - a : e - a] = f.read(e - s, dtype="float32", always_2d=True)
    return out


Span = tuple[float, float]  # seconds


def merge(spans: Iterable[Span], gap: float = 6.0) -> list[Span]:
    """Fewer, longer spans: neighbours less than `gap` seconds apart become one."""
    out: list[Span] = []
    for t0, t1 in sorted(spans):
        if out and t0 - out[-1][1] < gap:
            out[-1] = (out[-1][0], max(out[-1][1], t1))
        else:
            out.append((t0, t1))
    return out


def missing(track_id: str, spans: Iterable[Span], names: Sequence[str] = STEMS) -> list[Span]:
    """Which of these parts of a song have to be made first."""
    return [s for s in merge(spans) if any(find_stem(track_id, n, *s) is None for n in names)]


def ensure(track: Track, spans: Iterable[Span], progress: Callable[[str], None] = lambda _: None) -> None:
    """Have the stems of these parts of an analysed song."""
    spans = merge(spans)
    for s in spans:
        for name in STEMS:
            if found := find_stem(track.id, name, *s):
                found[0].touch()  # `prune` starts with what was not used for longest
    todo = missing(track.id, spans)
    if not todo:
        return
    progress("separating stems")
    x = decode(track.path)
    cuts = [(max(round((a - 1) * SR), 0), min(round((b + 1) * SR), len(x))) for a, b in todo]
    whole = sum(j - i for i, j in cuts) > 0.7 * len(x)
    for i, j in [(0, len(x))] if whole else cuts:
        stems = separate(x, i, j)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda k, i=i, st=stems: write_stem(track.id, STEMS[k], st[k], i, whole), range(4)))


def prune(keep: set[str], limit: float) -> None:
    """Drop the sound that was not used for longest once it takes too much room.

    What we know about a song (tiny, slow to find out) always stays; its sound can be made again from the file.
    """
    files = []
    for f in itertools.chain(CACHE_DIR.glob("*/*.flac"), CACHE_DIR.glob("*/*.npy")):
        with contextlib.suppress(FileNotFoundError):
            files.append((f.stat().st_mtime, f.stat().st_size, f))
    total = sum(size for _, size, _ in files)
    for _, size, f in sorted(files, key=lambda x: x[0]):
        if total <= limit:
            break
        if f.parent.name not in keep:
            f.unlink(missing_ok=True)
            total -= size


def analyze(track: Track, progress: Callable[[str], None] = lambda _: None, keep: bool = True) -> Analysis:
    """Get to know a song, once. `keep` also stores its separated sound for the mixes to come."""
    if is_ready(track.id):
        return load(track)
    import pyloudnorm

    progress("analyzing")
    x = decode(track.path)
    duration = len(x) / SR
    raw_beats, raw_downs = detect_beats(x)
    progress("separating stems")
    stems = separate(x)
    progress("analyzing")
    grid = refine_phase(regular_grid(raw_beats, duration), stems[0], x)
    grid = np.unique(np.clip(grid, 0, duration))
    if counted_double(grid, track.bpm):
        grid, raw_downs = half_time(grid, raw_downs, track.phrases)
    barpos, meter = bar_positions(grid, raw_downs)

    with ThreadPoolExecutor(8) as pool:
        parts = enumerate(STEMS) if keep else ()
        writes = [pool.submit(write_stem, track.id, s, stems[i], whole=True) for i, s in parts]
        f_ton = pool.submit(beat_chroma, stems[1] + stems[2], grid)
        f_voc = pool.submit(beat_chroma, stems[3], grid)
        f_wave = pool.submit(waveform, x)
        f_lufs = pool.submit(pyloudnorm.Meter(SR).integrated_loudness, x)
        tonal, vocal, wave, lufs = f_ton.result(), f_voc.result(), f_wave.result(), f_lufs.result()
        for w in writes:
            w.result()

    n = len(x) // ENV_HOP
    env = np.sqrt((stems[:, : n * ENV_HOP].reshape(4, n, ENV_HOP, 2) ** 2).mean((2, 3))).T
    mix_env = np.sqrt((x[: n * ENV_HOP].reshape(n, ENV_HOP, 2) ** 2).mean((1, 2)))
    loud = np.flatnonzero(mix_env > 0.004)
    first, last = (loud[0] * ENV_HOP / SR, (loud[-1] + 1) * ENV_HOP / SR) if len(loud) else (0.0, duration)
    edges = np.clip((np.append(grid, duration) * SR / ENV_HOP).astype(int), 0, n)
    stem_db = np.array(
        [
            20 * np.log10(np.sqrt((env[a : max(b, a + 1)] ** 2).mean(0)) + 1e-5) if a < n else [-100] * 4
            for a, b in itertools.pairwise(edges)
        ],
        np.float32,
    )
    v = stem_db[:, 3]
    rest = 10 * np.log10((10 ** (stem_db[:, :3] / 10)).sum(1) + 1e-9)
    vocal_on = (v > max(np.percentile(v, 90) - 17, -42)) & (v > rest - 17)
    vocal_on = np.convolve(vocal_on, [1, 1, 1], "same") >= 2  # ignore one-beat blips
    peak = np.percentile(env, 99, axis=0)
    env_n = np.clip(env / np.maximum(peak, 0.02), 0, 1).astype(np.float32)
    key = estimate_key(tonal, parse_camelot(track.key))
    sections, hook = find_structure(track, grid, barpos, meter, stem_db, vocal_on, tonal)
    info = {
        "duration": duration,
        "gain": float(np.clip(10 ** ((TARGET_LUFS - max(lufs, -40)) / 20), 0.1, 2.5)),
        "bpm": float(60 / np.median(np.diff(grid))),
        "meter": meter,
        "key": key,
        "first_sound": float(first),
        "last_sound": float(last),
        "sections": [s.__dict__ for s in sections],
        "hook": hook.__dict__,
    }
    arrays = {"beats": grid, "barpos": barpos, "tonal": tonal, "vocal": vocal, "stem_db": stem_db}
    songs.put(track.id, info, arrays | {"vocal_on": vocal_on, "env": env_n, "wave": wave})
    return load(track)
