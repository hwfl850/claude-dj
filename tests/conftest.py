from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dj import analysis, bleep, planner, render, songs, speakers
from dj.analysis import Analysis
from dj.config import SR
from dj.devices import OutputDevice
from dj.engine import Engine
from dj.library import Library
from dj.worker import WorkerError

from .fakes import ramp_audio, song

BLOCK = 2048


class FakePlayer:
    """Takes sound as fast as the test asks for it."""

    def __init__(self, source: Callable[[int], np.ndarray]) -> None:
        self.source = source
        self.running = False
        self.active: tuple[Any, ...] = ()
        self.latency = 0.0
        self.error: str | None = None

    def start(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False

    def set_master(self, volume: float) -> None:
        self.volume = volume

    def set_outputs(self, outputs: Any) -> None:
        self.active = tuple(outputs)

    def test_tick(self, uid: str) -> None:
        self.ticked = uid


class FakeWorker:
    def __init__(self, songs: dict[str, Analysis], ready: set[str], folder: Path) -> None:
        self.songs, self.ready, self.folder = songs, ready, folder
        self.broken: set[str] = set()
        self.checked: set[str] = set()  # for bad words
        self.uncheckable: set[str] = set()
        self.calls: list[tuple[str, int, str]] = []
        self.slow: dict[str, float] = {}  # song -> seconds to get to know it
        self.delay = 0.0
        self.n = 0

    async def call(self, op: str, priority: int, progress: Any, **job: Any) -> dict[str, Any]:
        self.calls.append((op, priority, job["b"].id))
        clean = job.get("clean", False)
        await asyncio.sleep(self.delay)
        b = self.songs[job["b"].id]
        if op == "analyze":
            await asyncio.sleep(self.slow.get(b.track.id, 0))
        if b.track.id in self.broken:
            raise WorkerError("broken file")
        if clean:
            if b.track.id in self.uncheckable:
                raise WorkerError("could not check it for bad words")
            self.checked.add(b.track.id)
        if op == "analyze":
            self.ready.add(b.track.id)
            return {}
        if op == "stems":
            return {}
        self.n += 1
        body = self.folder / f"body-{b.track.id}-{clean}.npy"
        np.save(body, -ramp_audio(b) if clean else ramp_audio(b))
        if op == "body":
            return {"body": str(body)}
        move = planner.Move(**job["move"])
        s = planner.build(move, self.songs[job["a"].id], job["a_semis"], b, job["custom"])
        assert s is not None
        mix = self.folder / f"mix-{self.n}.npy"
        np.save(mix, np.full((round(s.times[-1] * SR), 2), -1 if clean else 0, np.int16))
        return {"mix": str(mix), "body": str(body), "loudness": [-15.0]}

    async def close(self) -> None:
        pass


class Rig:
    """An engine with ten made-up songs and hands on the clock."""

    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch, n: int = 10) -> None:
        self.songs = {a.track.id: a for a in (song(f"s{i}", 118 + i, 320, i % 4) for i in range(n))}
        self.ready: set[str] = set()
        monkeypatch.setattr(analysis, "is_ready", self.ready.__contains__)
        facts = {i: songs.Facts(a.bpm, a.key) for i, a in self.songs.items()}
        monkeypatch.setattr(songs, "known", lambda: {i: facts[i] for i in self.ready})
        monkeypatch.setattr(analysis, "load", lambda t: self.songs[t.id])
        monkeypatch.setattr(render, "effort", lambda score: (0.0, 0.0))
        speaker = OutputDevice("spk", "Speakers", "built-in", 2, 48000.0, 1, True)
        monkeypatch.setattr(speakers, "list_outputs", lambda: [speaker])
        self.worker = FakeWorker(self.songs, self.ready, tmp)
        monkeypatch.setattr(bleep, "known", self.worker.checked.__contains__)
        lib = Library([a.track for a in self.songs.values()])
        self.e = Engine(lib, FakePlayer, self.worker, self.worker, tmp / "settings.json", random.Random(3))
        self.e._pace = 0.1
        self.director: asyncio.Task[None] | None = None

    async def open(self) -> None:
        self.director = asyncio.create_task(self.e.run())
        await asyncio.sleep(0.02)

    async def until(self, test: Callable[[], Any], seconds: float = 6) -> None:
        for _ in range(int(seconds / 0.01)):
            if test():
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"never happened; log: {[x['text'] for x in self.e.log]}")

    async def play(self) -> None:
        await self.e.control("play")
        await self.until(lambda: self.e.started)

    def listen(self, seconds: float) -> np.ndarray:
        n = int(seconds * SR)
        return np.concatenate([self.e._source(min(BLOCK, n - i)) for i in range(0, n, BLOCK)])

    @property
    def title(self) -> str:
        return self.e.state()["now"]["card"]["title"]


@pytest.fixture
async def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Rig]:
    r = Rig(tmp_path, monkeypatch)
    await r.open()
    yield r
    if r.director:
        r.director.cancel()
    await r.e.close()
