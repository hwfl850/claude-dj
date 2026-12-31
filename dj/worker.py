"""Heavy work in its own process, so sound never stutters while a song is being prepared.

Child: reads one JSON job per line, answers with progress and result lines.
Parent: `Worker.call(...)`, highest priority first, one job at a time.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import os
import shutil
import signal
import sys
import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import DATA_DIR, MIX_DIR, SKILL_DIR, SR
from .models import Track

log = logging.getLogger("dj.worker")
TMP_DIR = DATA_DIR / "tmp"
URGENT, BACKGROUND = 1, 6  # work at BACKGROUND or later is put aside when something URGENT comes in


class WorkerError(RuntimeError):
    """A job failed. The message is the reason."""


def _track(d: dict[str, Any]) -> Track:
    d = dict(d)
    d["lyrics"] = tuple((float(t), s) for t, s in d.get("lyrics", ()))
    d["phrases"] = tuple((float(t), s) for t, s in d.get("phrases", ()))
    return Track(**d)


def _run(job: dict[str, Any], say: Callable[[str], None]) -> dict[str, Any]:
    import numpy as np

    from . import analysis, bleep, planner, render
    from .transitions import Deck

    b = analysis.analyze(_track(job["b"]), say)
    clean = bool(job.get("clean"))
    if clean:
        bleep.prepare(b.track, b.duration, say)
    if job["op"] == "analyze":
        return {}
    if "move" not in job:  # the song alone
        deck, start, home = Deck(b, job["semis"]), job["start"], job["home"]
        if job["op"] == "stems":
            analysis.ensure(b.track, render.body_needs(deck, clean, start, home), say)
            return {}
        say("rendering")
        return {"body": str(render.body(deck, clean, start, home))}
    a = analysis.analyze(_track(job["a"]), say)
    score = planner.build(planner.Move(**job["move"]), a, job["a_semis"], b, job.get("custom"))
    if score is None:
        raise WorkerError("this transition does not fit these two songs")
    if job["op"] == "stems":
        for an, parts in zip((a, b), render.needs(score, clean).values(), strict=True):
            analysis.ensure(an.track, parts, say)
        return {}
    say("rendering")
    y = render.render(score, clean)
    MIX_DIR.mkdir(parents=True, exist_ok=True)
    out = MIX_DIR / f"mix-{os.getpid()}-{job['id']}.npy"
    np.save(out, (np.clip(y, -1, 1) * 32767).astype(np.int16))
    hop = 2 * SR
    level = [
        round(10 * float(np.log10(np.mean(y[i : i + hop] ** 2) + 1e-7)), 1)
        for i in range(0, max(len(y) - SR, 1), hop)
    ]
    return {"mix": str(out), "body": str(render.next_body(score, clean)), "loudness": level}


def main() -> None:
    os.nice(5)
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)  # libraries that print must not break the protocol
    for line in sys.stdin:
        job = json.loads(line)

        def tell(_id: int = job["id"], **kw: Any) -> None:
            out.write(json.dumps({"id": _id, **kw}) + "\n")

        try:
            tell(result=_run(job, lambda s, t=tell: t(progress=s)))
        except Exception as e:  # noqa: BLE001 - reported to the parent, which decides
            traceback.print_exc()
            tell(error=str(e) or type(e).__name__)


@dataclass
class _Job:
    priority: int
    body: dict[str, Any]
    done: asyncio.Future[dict[str, Any]]
    progress: Callable[[str], None] | None

    def same(self, other: _Job) -> bool:
        """Would both do the same slow work first?"""
        return self.body["op"] == other.body["op"] and self.body["b"]["id"] == other.body["b"]["id"]


class Worker:
    def __init__(self, name: str) -> None:
        self.name = name
        self._proc: asyncio.subprocess.Process | None = None
        self._ids = itertools.count(1)
        self._waiting: asyncio.PriorityQueue[tuple[int, int, _Job]] = asyncio.PriorityQueue()
        self._now: _Job | None = None
        self._task: asyncio.Task[None] | None = None

    async def call(
        self, op: str, priority: int = 5, progress: Callable[[str], None] | None = None, **job: Any
    ) -> dict[str, Any]:
        if self._task is None:
            self._task = asyncio.create_task(self._loop())
        i = next(self._ids)
        done: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        for k in ("a", "b"):
            if isinstance(job.get(k), Track):
                job[k] = asdict(job[k])
        new = _Job(priority, {"id": i, "op": op, **job}, done, progress)
        self._waiting.put_nowait((priority, i, new))
        now = self._now
        idle = now and (now.done.cancelled() or now.priority >= BACKGROUND)
        if now and idle and priority <= URGENT and not now.same(new):
            self._stop()  # `_loop` puts the job back in line if someone still wants it
        return await done

    def _stop(self) -> None:
        """End the process and the programs it runs."""
        if self._proc and self._proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self._proc.pid, signal.SIGKILL)

    async def _start(self) -> asyncio.subprocess.Process:
        tmp = TMP_DIR / self.name
        shutil.rmtree(tmp, ignore_errors=True)  # left by a process that was stopped
        tmp.mkdir(parents=True)
        self._proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "dj.worker",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, cwd=SKILL_DIR, limit=2**22,
            env={**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1", "TMPDIR": str(tmp)}, start_new_session=True,
        )  # fmt: skip
        return self._proc

    async def _loop(self) -> None:
        while True:
            priority, i, job = await self._waiting.get()
            if job.done.cancelled():
                continue
            self._now = job
            try:
                result = await self._work(job)
                if result is None:
                    self._waiting.put_nowait((priority, i, job))
                elif not job.done.done():
                    job.done.set_result(result)
            except Exception as e:
                if not job.done.done():
                    log.exception("worker %s", self.name)
                    job.done.set_exception(e if isinstance(e, WorkerError) else WorkerError(str(e)))
            finally:
                self._now = None

    async def _work(self, job: _Job) -> dict[str, Any] | None:
        """The result, or None if the work was put aside for something urgent."""
        p = self._proc if self._proc and self._proc.returncode is None else await self._start()
        assert p.stdin and p.stdout
        p.stdin.write((json.dumps(job.body) + "\n").encode())
        await p.stdin.drain()
        while line := await p.stdout.readline():
            msg = json.loads(line)
            if msg["id"] != job.body["id"]:
                continue
            if "progress" in msg:
                if job.progress and not job.done.cancelled():
                    job.progress(msg["progress"])
            elif "error" in msg:
                raise WorkerError(msg["error"])
            else:
                return msg["result"]
        if await p.wait() == -signal.SIGKILL and job.priority >= BACKGROUND:
            return None
        raise WorkerError("the audio worker stopped unexpectedly")

    async def close(self) -> None:
        if self._task:
            self._task.cancel()
        self._stop()
        if self._proc:
            await self._proc.wait()


def clear_mixes(keep: set[str] = frozenset()) -> None:  # type: ignore[assignment]
    for f in MIX_DIR.glob("*.npy") if MIX_DIR.exists() else ():
        if str(f) not in keep:
            Path(f).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
