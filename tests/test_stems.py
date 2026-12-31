from __future__ import annotations

import numpy as np
import pytest

from dj import analysis
from dj.config import SR


def music(seconds: float) -> np.ndarray:
    """Chords, a bass and a beat."""
    rng = np.random.default_rng(1)
    t = np.arange(round(seconds * SR)) / SR
    x = sum(0.1 * np.sin(2 * np.pi * f * t) for f in (55, 220, 277.2, 329.6))
    x = x + 0.3 * rng.standard_normal(len(t)) * np.exp(-(t % 0.5) * 40)
    return np.stack([x, 0.8 * x], 1).astype(np.float32)


def agreement(a: np.ndarray, b: np.ndarray) -> float:
    return float(10 * np.log10((a**2).mean() / ((a - b) ** 2).mean()))


@pytest.fixture(scope="module")
def whole() -> tuple[np.ndarray, np.ndarray]:
    x = music(19)
    return x, analysis.separate(x)


@pytest.mark.integration
def test_the_fast_way_sounds_like_the_original(whole: tuple[np.ndarray, np.ndarray]) -> None:
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    x, ours = whole
    mean, std = x.mean(), x.std() + 1e-8
    model = get_model("htdemucs")
    part = torch.from_numpy((x.T - mean) / std)[None]
    y = apply_model(model, part, shifts=0, overlap=0.25)[0]  # a random shift is on unless told otherwise
    y = (y.numpy() * std + mean).transpose(0, 2, 1)
    names = list(model.sources)
    for k, s in enumerate(analysis.STEMS):
        if s != "other":  # that one is made to fill up the rest
            quiet = agreement(x, x + ours[k] - y[names.index(s)])
            assert quiet > 60, f"{s} differs from the original model: {quiet:.0f} dB below the music"


@pytest.mark.integration
def test_stems_sum_to_the_song_and_a_part_is_like_the_whole(whole: tuple[np.ndarray, np.ndarray]) -> None:
    x, stems = whole
    assert np.abs(stems.sum(0) - x).max() < 1e-5
    i, j = 9 * SR, 13 * SR + 7
    part = analysis.separate(x, i, j)
    assert part.shape == (4, j - i, 2)
    assert agreement(x[i:j], x[i:j] + part - stems[:, i:j]) > 60
