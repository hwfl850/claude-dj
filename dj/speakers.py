"""The page's speaker panel: which outputs play, how loud, how late."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Protocol

from . import settings
from .devices import DeviceError, OutputChoice, OutputDevice, _device_latency, list_outputs


class Output(Protocol):
    """The parts of devices.Player that are used, so tests can go without speakers."""

    error: str | None

    @property
    def running(self) -> bool: ...
    @property
    def active(self) -> tuple[OutputChoice, ...]: ...
    @property
    def latency(self) -> float: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def set_master(self, volume: float) -> None: ...
    def set_outputs(self, outputs: Any) -> None: ...
    def test_tick(self, uid: str) -> None: ...


def line_up(devices: list[tuple[str, float]]) -> dict[str, float]:
    """Delay in ms for each (uid, latency s), so all are heard together with the slowest."""
    most = max((s for _, s in devices), default=0.0)
    return {uid: float(min(round((most - s) * 1000 / 5) * 5, 1000)) for uid, s in devices}


class Speakers:
    def __init__(self, player: Output, file: Path) -> None:
        self.player = player
        self.file = file
        saved = settings.read(file).get("outputs", {})
        self.master = float(saved.get("master", 1.0))
        self._tuned: dict[str, OutputChoice] = {  # every device ever adjusted
            u: OutputChoice(u, float(v[0]), float(v[1])) for u, v in saved.get("tuned", {}).items()
        }
        self._picked: tuple[str, ...] = tuple(saved.get("picked", ()))  # empty = follow the Mac
        self._devices: list[OutputDevice] = []
        self._lock = asyncio.Lock()

    async def open(self) -> None:
        self.player.set_master(self.master)
        await self.refresh()
        here = [u for u in self._picked if any(d.uid == u for d in self._devices)]
        if here:
            await asyncio.to_thread(self.player.set_outputs, [self._choice(u) for u in here])

    def _choice(self, uid: str) -> OutputChoice:
        return self._tuned.get(uid, OutputChoice(uid))

    async def refresh(self) -> bool:
        """Look for plugged and unplugged devices. True when something changed."""
        new = await asyncio.to_thread(list_outputs)
        changed = new != self._devices
        self._devices = new
        return changed

    async def choose(self, rows: list[dict[str, Any]] | None, master: float | None) -> None:
        async with self._lock:
            if master is not None:
                self.master = min(max(float(master), 0.0), 1.0)
                self.player.set_master(self.master)
            if rows is not None:
                known = {d.uid: d for d in self._devices}
                picked = [
                    OutputChoice(str(r["uid"]), float(r.get("volume", 1)), float(r.get("delay_ms", 0)))
                    for r in rows
                ]
                if not picked:
                    raise ValueError("Pick at least one output")
                if any(c.uid not in known for c in picked):
                    raise ValueError("That speaker is no longer connected")
                before = {c.uid for c in self.player.active}
                if (
                    len(picked) > 1
                    and {c.uid for c in picked} != before
                    and not any(c.delay_ms for c in picked)
                ):
                    lag = [(c.uid, _device_latency(known[c.uid].device_id)) for c in picked]
                    delay = line_up(lag)
                    picked = [OutputChoice(c.uid, c.volume, delay[c.uid]) for c in picked]
                await asyncio.to_thread(self.player.set_outputs, picked)
                self._tuned |= {c.uid: c for c in picked}
                self._picked = tuple(c.uid for c in picked)
            settings.save(
                self.file,
                outputs={
                    "master": self.master,
                    "picked": list(self._picked),
                    "tuned": {u: [c.volume, c.delay_ms] for u, c in self._tuned.items()},
                },
            )

    async def test(self, uid: str) -> None:
        if all(d.uid != uid for d in self._devices):
            raise ValueError("That speaker is no longer connected")
        try:
            await asyncio.to_thread(self.player.test_tick, uid)
        except DeviceError as e:
            raise ValueError(str(e)) from e

    def state(self) -> dict[str, Any]:
        active = {c.uid: c for c in self.player.active}
        if not active:
            active = {d.uid: self._choice(d.uid) for d in self._devices if d.is_default}
        rows = []
        for d in self._devices:
            c = active.get(d.uid) or self._choice(d.uid)
            rows.append(
                {
                    "uid": d.uid,
                    "name": d.name,
                    "transport": d.transport,
                    "channels": d.channels,
                    "sample_rate": d.sample_rate,
                    "selected": d.uid in active,
                    "volume": c.volume,
                    "delay_ms": c.delay_ms,
                }
            )
        names = [r["name"] for r in rows if r["selected"]]
        return {
            "master": self.master,
            "active_name": " + ".join(names),
            "devices": rows,
            "error": self.player.error,
        }
