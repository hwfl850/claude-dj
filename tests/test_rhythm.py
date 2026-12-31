"""Beat grids: which pulse is the beat."""

from __future__ import annotations

import numpy as np
import pytest

from dj.analysis import bar_positions, counted_double, half_time

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("bpm", "tagged", "double"),
    [(207, 104, True), (171, 171, False), (144, 72, False), (207, None, False), (120, 120, False)],
)
def test_only_a_fast_double_count_is_halved(bpm: float, tagged: float | None, double: bool) -> None:
    assert counted_double(np.arange(0, 60, 60 / bpm), tagged) is double


@pytest.mark.parametrize("first_bar", [0, 1, 5])
def test_half_time_keeps_downbeats_and_phrases(first_bar: int) -> None:
    grid = np.arange(0, 120, 0.3)
    downs = grid[first_bar::4]
    phrases = tuple((float(t), "Verse") for t in grid[first_bar + 4 :: 32])  # start on every other bar
    beats, bars = half_time(grid, downs, phrases)
    assert np.allclose(np.diff(beats), 0.6)
    pos, meter = bar_positions(beats, bars)
    assert meter == 4
    starts = beats[pos == 0]
    assert all(np.abs(starts - t).min() < 0.01 for t, _ in phrases)
