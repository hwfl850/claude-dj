"""Key and tempo changes on real sound: right pitch, on the beat."""

from __future__ import annotations

import numpy as np
import pytest

from dj import audio
from dj.config import SR

pytestmark = pytest.mark.unit


def tone(hz: float, seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return np.repeat((0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32)[:, None], 2, axis=1)


def loudest(x: np.ndarray) -> float:
    mid = x[len(x) // 4 : 3 * len(x) // 4, 0]
    spectrum = np.abs(np.fft.rfft(mid * np.hanning(len(mid)), 8 * len(mid)))
    return float(spectrum.argmax() * SR / (8 * len(mid)))


@pytest.mark.parametrize("voice", [False, True])
@pytest.mark.parametrize("semis", [-3, 2])
def test_a_key_change_is_heard(semis: int, voice: bool) -> None:
    ends = np.array([0.0, 4.0])
    y = audio.warp(tone(440, 4), ends, ends, semis, voice)
    assert loudest(y) == pytest.approx(440 * 2 ** (semis / 12), rel=0.003)


def test_a_new_speed_keeps_the_pitch_and_a_key_change_works_with_it() -> None:
    x, src, out = tone(440, 6), np.array([0.0, 2.0, 6.0]), np.array([0.0, 2.2, 6.9])
    assert loudest(audio.warp(x, src, out)) == pytest.approx(440, rel=0.003)
    assert loudest(audio.warp(x, src, out, 2)) == pytest.approx(440 * 2 ** (2 / 12), rel=0.003)


@pytest.mark.parametrize("semis", [0, 2])
def test_hits_land_on_the_new_beats(semis: int) -> None:
    src = np.arange(17) * 0.5 + 0.7
    out = np.concatenate([[0], np.cumsum(np.linspace(0.5, 0.57, 16))])
    x = np.zeros((int(10 * SR), 2), np.float32)
    hit = tone(200, 0.08) * np.exp(-np.arange(int(0.08 * SR)) / (0.02 * SR))[:, None].astype(np.float32)
    for t in src:
        i = round(t * SR)
        x[i : i + len(hit)] += hit
    y = np.abs(audio.warp(x, src, out, semis)[:, 0])
    for t in out[1:-1]:
        around = y[round((t - 0.1) * SR) : round((t + 0.1) * SR)]
        began = np.argmax(around > 0.3 * around.max()) / SR - 0.1
        assert abs(began) < 0.015
