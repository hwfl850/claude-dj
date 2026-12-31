from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dj import analysis
from dj.config import SR, STEMS

pytestmark = pytest.mark.unit


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(analysis, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(analysis, "samples", lambda _id: 20 * SR)
    (tmp_path / "x").mkdir()
    return tmp_path


def wave(seconds: float) -> np.ndarray:
    t = np.arange(round(seconds * SR)) / SR
    return np.repeat(0.3 * np.sin(2 * np.pi * 3 * t)[:, None], 2, 1).astype(np.float32)


def test_spans_that_nearly_touch_become_one() -> None:
    assert analysis.merge([(30, 40), (0, 10), (12, 15)], gap=6) == [(0, 15), (30, 40)]


def test_a_kept_part_is_found_and_is_the_right_moment(cache: Path) -> None:
    x = wave(20)
    analysis.write_stem("x", "drums", x[5 * SR : 12 * SR], 5 * SR)
    assert analysis.find_stem("x", "drums", 6, 11) is not None
    assert analysis.find_stem("x", "drums", 4, 11) is None
    assert np.allclose(analysis.load_stem("x", "drums", 6, 8), x[6 * SR : 8 * SR], atol=1e-3)
    with pytest.raises(FileNotFoundError):
        analysis.load_stem("x", "drums", 10, 14)


def test_only_what_is_not_there_is_missing(cache: Path) -> None:
    for s in STEMS:
        analysis.write_stem("x", s, wave(7), 5 * SR)
    assert analysis.missing("x", [(6, 11)]) == []
    assert analysis.missing("x", [(6, 7), (14, 18)]) == [(14, 18)]


def test_pruning_keeps_what_is_known_about_a_song(cache: Path) -> None:
    for name in ("x", "y"):
        (cache / name).mkdir(exist_ok=True)
        (cache / name / "info.json").write_text("{}")
        analysis.write_stem(name, "bass", wave(4), 0)
    analysis.prune({"y"}, 1)
    assert (cache / "x/info.json").exists() and not list((cache / "x").glob("*.flac"))
    assert list((cache / "y").glob("*.flac"))
