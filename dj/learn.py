"""Get to know the whole library ahead of time, quietly, one song after another.

Runs in its own process. It gives way while the DJ prepares a mix, rests on battery, and can be stopped and started
again at any time: every song is stored as soon as it is done.
"""

from __future__ import annotations

import fcntl
import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any, TextIO

from . import analysis, songs
from .config import DATA_DIR, SKILL_DIR
from .library import Library, playable
from .models import Track

log = logging.getLogger("dj.learn")
LOCK = DATA_DIR / "learn.pid"
LOG = DATA_DIR / "learn.log"
REST = 5.0  # seconds between looks when it has to wait


def unknown(tracks: Sequence[Track]) -> list[Track]:
    known = songs.known()
    return [t for t in tracks if playable(t) and t.id not in known]


def on_battery() -> bool:
    out = subprocess.run(["/usr/bin/pmset", "-g", "batt"], capture_output=True, text=True, check=False).stdout
    return "'Battery Power'" in out


def dj_needs_the_computer(state: dict[str, Any] | None) -> bool:
    """The DJ is getting a song or a mix ready."""
    if state is None:
        return False
    waiting = state["playing"] and (state["next"] or {}).get("status") != "ready"
    return bool(waiting or state["warming"])


def dj_state() -> dict[str, Any] | None:
    from . import cli

    try:
        return cli.call("/api/state", timeout=5)
    except (cli.Problem, TimeoutError):
        return None


def reason_to_wait() -> str | None:
    if on_battery():
        return "on battery"
    return "the DJ is preparing a mix" if dj_needs_the_computer(dj_state()) else None


def run(
    tracks: Sequence[Track],
    hold: Callable[[], str | None] = reason_to_wait,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[int, int]:
    """Learn every song that is not known yet. Returns how many worked and how many did not."""
    todo, good, bad, spent = unknown(tracks), 0, 0, 0.0
    log.info("%d songs to learn", len(todo))
    for i, track in enumerate(todo, 1):
        said = None
        while why := hold():
            if why != said:
                log.info("waiting: %s", said := why)
            sleep(REST)
        if analysis.is_ready(track.id):  # the DJ was faster
            continue
        began = time.monotonic()
        try:
            analysis.analyze(track, keep=False)
        except Exception as e:  # noqa: BLE001 - one broken file must not end it
            bad += 1
            log.warning("%d/%d skipped %s: %s", i, len(todo), track.title, e)
            continue
        good += 1
        spent += (took := time.monotonic() - began)
        left = (len(todo) - i) * spent / good / 60
        log.info("%d/%d %s, %.0f s, about %.0f min left", i, len(todo), track.title, took, left)
    log.info("done: %d learned, %d skipped", good, bad)
    return good, bad


def _lock() -> TextIO | None:
    """Held for as long as the learner lives; None if another one holds it."""
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    f = LOCK.open("a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


def active() -> int | None:
    """Process id of the learner that is at work."""
    if f := _lock():
        f.close()
        return None
    return int(LOCK.read_text() or 0) or None


def start() -> bool:
    """Start learning in the background. False if it already is."""
    if active():
        return False
    with LOG.open("a") as out:
        p = subprocess.Popen(
            [sys.executable, "-m", "dj.learn"], cwd=SKILL_DIR, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
            start_new_session=True, env={**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1"},
        )  # fmt: skip
    while p.poll() is None and active() != p.pid:
        time.sleep(0.1)
    return True


def stop() -> bool:
    pid = active()
    if pid:
        os.kill(pid, signal.SIGTERM)
    return bool(pid)


def main() -> None:
    lock = _lock()
    if lock is None:
        sys.exit("already learning")
    lock.truncate(0)
    lock.write(str(os.getpid()))
    lock.flush()
    os.nice(15)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s", datefmt="%m-%d %H:%M:%S")
    log.setLevel(logging.INFO)
    # Plugged in, the Mac stays awake until this is done. The screen may still turn off.
    subprocess.Popen(["/usr/bin/caffeinate", "-s", "-w", str(os.getpid())])
    run(Library.load().all())


if __name__ == "__main__":
    main()
