"""Low-level sound tools: warping to a beat grid, filters, delays, limiter, small synths."""

from __future__ import annotations

import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.interpolate import CubicSpline
from scipy.signal import butter, fftconvolve, sosfilt, sosfilt_zi

from .config import SR

VARISPEED_LIMIT = 0.006  # below 10 cents plain resampling is inaudible and artefact free


def warp(
    x: np.ndarray,
    src: np.ndarray,
    out: np.ndarray,
    semis: float = 0.0,
    voice: bool = False,
) -> np.ndarray:
    """Move the moments `src` (seconds in x) to the moments `out` (seconds in the result).

    out[0] is the start of the result and out[-1] its end. x should have padding around
    src[0]..src[-1] so that the stretcher has context at the edges.
    """
    n_out = round((out[-1] - out[0]) * SR)
    ratio = np.diff(src) / np.maximum(np.diff(out), 1e-9)
    if semis == 0 and np.all(np.abs(ratio - 1) < 2e-5):
        a = round(src[0] * SR)
        return _pad(x[a : a + n_out], n_out)
    if semis == 0 and np.all(np.abs(ratio - 1) < VARISPEED_LIMIT):
        t = np.arange(n_out) / SR + out[0]
        pos = np.interp(t, out, src) * SR
        a, b = max(int(pos[0]) - 8, 0), int(pos[-1]) + 8
        seg = _pad(x[a:b], b - a)
        return CubicSpline(np.arange(len(seg)), seg)(pos - a).astype(np.float32)
    return _rubberband(x, src, out, semis, voice, n_out)


def _rubberband(
    x: np.ndarray, src: np.ndarray, out: np.ndarray, semis: float, voice: bool, n_out: int
) -> np.ndarray:
    lead = min(src[0], 0.6)
    tail = min(len(x) / SR - src[-1], 0.6)
    a, b = round((src[0] - lead) * SR), round((src[-1] + max(tail, 0)) * SR)
    seg = _pad(x[max(a, 0) : b], b - a)
    s = (np.asarray(src) - src[0] + lead) * SR
    o = (np.asarray(out) - out[0] + lead) * SR
    total = (o[-1] + max(tail, 0) * SR) / SR
    with tempfile.TemporaryDirectory(prefix="dj-") as tmp:
        fin, fout, fmap = Path(tmp, "i.wav"), Path(tmp, "o.wav"), Path(tmp, "m.txt")
        sf.write(fin, seg, SR, "FLOAT")
        # never "0 0": with that line rubberband 4.0 makes NaNs and quietly drops the pitch shift
        pairs = [(round(p), round(q)) for p, q in zip(s, o) if round(p) > 0 and round(q) > 0]
        fmap.write_text("".join(f"{p} {q}\n" for p, q in pairs))
        cmd = ["rubberband", "-q", "-3", "-D", f"{total:.6f}", "-M", str(fmap)]
        if semis:
            cmd += ["-p", f"{semis:g}"]
            if voice:
                cmd += ["-F"]
        done = subprocess.run(
            [*cmd, str(fin), str(fout)], check=True, capture_output=True, stdin=subprocess.DEVNULL, text=True
        )
        if "NaN" in done.stderr:
            raise RuntimeError("rubberband could not change this sound")
        y, _ = sf.read(fout, dtype="float32", always_2d=True)
    k = round(lead * SR)
    return _pad(y[k : k + n_out], n_out)


def _pad(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.zeros((n - len(x), x.shape[1]), np.float32)])


def fade_edges(x: np.ndarray, fade_in: float = 0.004, fade_out: float = 0.008) -> np.ndarray:
    x = x.copy()
    i, o = min(int(fade_in * SR), len(x) // 2), min(int(fade_out * SR), len(x) // 2)
    if i:
        x[:i] *= np.sin(np.linspace(0, np.pi / 2, i))[:, None] ** 2
    if o:
        x[-o:] *= np.cos(np.linspace(0, np.pi / 2, o))[:, None] ** 2
    return x


def sweep(x: np.ndarray, hz: np.ndarray, kind: str) -> np.ndarray:
    """Butterworth low/high-pass with a moving cutoff (one value per sample)."""
    block, y = 256, np.empty_like(x)
    zi: np.ndarray | None = None
    for a in range(0, len(x), block):
        f = float(np.clip(hz[a], 20, 19500))
        sos = _sos(kind, round(f, 1) if f < 200 else round(f))
        if zi is None:
            zi = sosfilt_zi(sos)[:, :, None] * x[0][None, None, :]
        y[a : a + block], zi = sosfilt(sos, x[a : a + block], axis=0, zi=zi)
    return y


@lru_cache(4096)
def _sos(kind: str, hz: float) -> np.ndarray:
    return butter(2, hz, kind, fs=SR, output="sos")


def echo(send: np.ndarray, delay: float, feedback: float, n: int, damp: float = 3200) -> np.ndarray:
    """Tempo-synced ping-pong delay, darker with every repeat. Returns n samples, wet only."""
    d = max(int(delay * SR), 1)
    out = np.zeros((n, 2), np.float32)
    tap = send.copy()
    hp, lp = _sos("highpass", 220), _sos("lowpass", round(damp))
    level, at = 0.75, d
    while at < n and level > 0.02:
        tap = sosfilt(lp, sosfilt(hp, tap, axis=0), axis=0)[:, ::-1]
        m = min(len(tap), n - at)
        out[at : at + m] += (level * tap[:m]).astype(np.float32)
        at += d
        level *= feedback
    return out


@lru_cache(4)
def _impulse(seconds: float) -> np.ndarray:
    rng = np.random.default_rng(7)
    t = np.arange(int(seconds * SR)) / SR
    ir = rng.standard_normal((len(t), 2)) * np.exp(-5.5 * t / seconds)[:, None]
    ir = sosfilt(_sos("lowpass", 5200), sosfilt(_sos("highpass", 260), ir, axis=0), axis=0)
    ir[: int(0.012 * SR)] *= 0.2
    return ir / np.sqrt((ir**2).sum(0))


def reverb(send: np.ndarray, n: int, seconds: float = 2.8) -> np.ndarray:
    wet = fftconvolve(send, _impulse(seconds), axes=0)
    return _pad(wet.astype(np.float32), n)


def riser(seconds: float, level: float = 0.12) -> np.ndarray:
    n = int(seconds * SR)
    rng = np.random.default_rng(3)
    p = np.linspace(0, 1, n)
    x = sweep(rng.standard_normal((n, 2)).astype(np.float32), 300 * (22**p), "highpass")
    x = sweep(x, np.clip(1500 * (12**p), 0, 16000), "lowpass")
    return (x * (p**2.2)[:, None] * level).astype(np.float32)


def impact(level: float = 0.35) -> np.ndarray:
    """Sub drop plus a soft splash, for landing on a downbeat."""
    n = int(1.8 * SR)
    t = np.arange(n) / SR
    phase = 2 * np.pi * np.cumsum(38 + 60 * np.exp(-t * 14)) / SR
    sub = np.sin(phase) * np.exp(-t * 3.2)
    noise = sosfilt(_sos("highpass", 2500), np.random.default_rng(5).standard_normal((n, 2)), axis=0)
    y = sub[:, None] * level + noise * np.exp(-t * 4)[:, None] * level * 0.12
    y[:64] *= np.linspace(0, 1, 64)[:, None]
    return y.astype(np.float32)


def brake(x: np.ndarray, seconds: float) -> np.ndarray:
    """Turntable stop: the platter slows to nothing over `seconds`."""
    n = min(int(seconds * SR), len(x))
    p = np.arange(n) / n
    pos = np.cumsum((1 - p) ** 1.3)
    pos = pos[pos < len(x) - 2]
    i = pos.astype(int)
    f = (pos - i)[:, None]
    y = x[i] * (1 - f) + x[i + 1] * f
    return (y * ((1 - p[: len(y)]) ** 0.35)[:, None]).astype(np.float32)


def pad_chord(midi: tuple[int, ...], seconds: float, level: float = 0.09) -> np.ndarray:
    """Warm detuned-saw chord."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(sum(midi))
    y = np.zeros((n, 2))
    for m in midi:
        f0 = 440 * 2 ** ((m - 69) / 12)
        for det, pan in ((-7, 0.25), (-2, 0.6), (3, 0.4), (8, 0.75)):
            f = f0 * 2 ** (det / 1200)
            ph = 2 * np.pi * (f * t + rng.random())
            v = sum(np.sin(h * ph) / h for h in range(1, 9) if h * f < 9000)
            y += np.outer(v, (1 - pan, pan))
    y = sosfilt(_sos("lowpass", 1900), y, axis=0)
    a, r = int(0.05 * SR), int(0.12 * SR)
    y[:a] *= np.linspace(0, 1, a)[:, None]
    y[-r:] *= np.linspace(1, 0, r)[:, None]
    return (y * level / np.sqrt(len(midi))).astype(np.float32)


def limit(x: np.ndarray, ceiling: float = 0.95) -> np.ndarray:
    """Look-ahead peak limiter; leaves everything below the ceiling untouched."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d

    peak = np.abs(x).max(1)
    if peak.max(initial=0) <= ceiling:
        return x
    need = np.minimum(1.0, ceiling / np.maximum(peak, 1e-9))
    w = int(0.006 * SR) | 1
    g = minimum_filter1d(need, 2 * w + 1)
    slow = minimum_filter1d(need, int(0.12 * SR) | 1)
    g = np.minimum(uniform_filter1d(g, w), uniform_filter1d(slow, int(0.12 * SR) | 1) * 0.5 + g * 0.5)
    g = np.minimum(uniform_filter1d(g, w), 1)
    return np.clip(x * g[:, None], -0.999, 0.999).astype(np.float32)
