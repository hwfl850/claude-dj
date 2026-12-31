"""A made-up song: 120 bpm unless told otherwise, 160 beats, chorus at beat 64."""

from __future__ import annotations

import numpy as np

from dj.analysis import Analysis, Section
from dj.config import SR
from dj.models import Track


def sung_in(key: int) -> np.ndarray:
    """Singing that uses every note of a key (0-11 major, 12-23 minor) and no others."""
    notes = np.zeros(12, np.float32)
    notes[((key % 12 + (0 if key < 12 else 3)) + np.array([0, 2, 4, 5, 7, 9, 11])) % 12] = 1
    return notes


def song(name: str = "a", bpm: float = 120.0, beats: int = 160, key: int = 0) -> Analysis:
    grid = np.arange(beats) * 60 / bpm + 0.5
    duration = float(grid[-1] + 1)
    loud = np.full((beats, 4), -20.0, np.float32)
    sections = (
        Section(0, 32, "intro", 0.3, 0.0),
        Section(32, 64, "verse", 0.5, 0.8),
        Section(64, 96, "chorus", 0.9, 0.9),
        Section(96, 128, "verse", 0.5, 0.8),
        Section(128, beats, "chorus", 0.9, 0.9),
    )
    frames = int(duration / 0.02)
    return Analysis(
        track=Track(name, f"/none/{name}.m4a", f"Song {name}", f"Artist {name}", duration=duration),
        duration=duration,
        gain=1.0,
        bpm=bpm,
        meter=4,
        beats=grid,
        barpos=np.arange(beats) % 4,
        key=key,
        tonal=np.ones((beats, 12), np.float32),
        vocal=np.tile(sung_in(key), (beats, 1)),
        stem_db=loud,
        vocal_on=(np.arange(beats) >= 32) & (np.arange(beats) % 32 < 30),
        env=np.full((frames, 4), 0.5, np.float32),
        wave=np.full((1200, 3), 0.5, np.float32),
        sections=sections,
        hook=sections[2],
        first_sound=0.4,
        last_sound=duration - 0.1,
    )


def ramp_audio(an: Analysis) -> np.ndarray:
    """int16 audio whose value tells which sample it is (modulo 10007)."""
    n = int(an.duration * SR)
    return np.repeat((np.arange(n) % 10007 + 1).astype(np.int16)[:, None], 2, axis=1)
