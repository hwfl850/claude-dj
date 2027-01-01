"""The DJ: chooses songs, plans and renders mixes ahead of time, and answers requests.

Everything here runs on one asyncio loop. Sound comes from the timeline (its own thread)
and heavy work happens in two worker processes, so nothing here can make the music stop.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import random
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from . import analysis, bleep, downloads, planner, render, settings, show, songs
from .analysis import Analysis
from .config import SR
from .library import Library, is_christmas, playable, song_name
from .models import Track
from .planner import Move
from .render import GAPS
from .speakers import Output, Speakers
from .timeline import Segment, Timeline
from .transitions import Deck, Score
from .worker import BACKGROUND, Worker, WorkerError

log = logging.getLogger("dj.engine")
AGENT_GONE = 300.0  # seconds without a sign of life
WAITING = ("searching", "downloading", "analyzing")


DEEP = 7.0  # dB: a mix that falls this far sounds like a stop
# seconds of work on this Mac when it saves power: to get to know a new song, to split and to shift one second of
# music, and to put a mix together. `Engine._pace` corrects them while it runs.
LEARN, SPLIT, SHIFT, MIX = 45.0, 0.06, 0.18, 8.0
RATED = 24  # songs we know that are tried out for each mix


class Refused(ValueError):
    """Something asked for cannot be done. The message says why."""


class TooLate(RuntimeError):
    """The song moved on before the mix was ready."""


@dataclass(frozen=True)
class Item:
    qid: int
    track: Track
    who: str  # you | dj
    note: str = ""
    request: int | None = None


@dataclass(frozen=True)
class Ask:
    """What to plan. Empty = the DJ's own choice."""

    kind: str = "auto"  # auto | skip | mix_now | agent
    track: Track | None = None
    only: dict[str, Any] | None = None
    script: dict[str, Any] | None = None
    why: str = ""
    hurry: bool = False  # the song is nearly over: only something that is quick to make


@dataclass(frozen=True, eq=False)
class Plan:
    base: Segment
    seg: Segment
    move: Move
    ask: Ask
    item: Item | None
    loudness: list[float]

    @property
    def track(self) -> Track:
        assert self.seg.score is not None
        return self.seg.score.b.an.track


@dataclass(frozen=True, eq=False)
class Made:
    """A finished mix that is not lined up yet."""

    base: Segment
    score: Score
    mix: np.ndarray
    body: np.ndarray
    extra: dict[str, Any]
    clean: bool
    home: int | None
    move: Move
    ask: Ask
    item: Item | None
    loudness: list[float]


@dataclass(eq=False)
class Draft:
    """The mix after the next one, made while there is plenty of time."""

    key: tuple[Any, ...]  # what it was made for: worthless as soon as this changes
    task: asyncio.Task[Made | None] | None = None
    pending: dict[str, Any] | None = None
    shown: bool = False  # its turn has come, so the page follows it


class Engine:
    def __init__(
        self,
        lib: Library,
        make_player: Callable[[Callable[[int], np.ndarray]], Output],
        prep: Worker,
        mix: Worker,
        file: Path = settings.FILE,
        rng: random.Random | None = None,
    ) -> None:
        self.lib, self.prep, self.mix, self.file = lib, prep, mix, file
        self.rng = rng or random.Random()
        self.settings = settings.load(file)
        self.timeline = Timeline()
        self.ring = show.Ring()
        self.player = make_player(self._source)
        self.speakers = Speakers(self.player, file)
        self.queue: list[Item] = []
        self.requests: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self.log: deque[dict[str, Any]] = deque(maxlen=40)
        self.events: deque[dict[str, Any]] = deque(maxlen=100)
        self.played: list[str] = settings.heard(file)
        self.recent: list[str] = []
        self.bad: set[str] = set()
        self.warming: str | None = None
        self.started = False
        self.plan: Plan | None = None
        self.pending: dict[str, Any] | None = None  # {track, status, item} being prepared
        self.on_change: Callable[[], None] = lambda: None
        self._ids = itertools.count(1)
        self._seq = itertools.count(1)
        self._planning: asyncio.Task[Plan | None] | None = None
        self._draft: Draft | None = None
        self._pace = 1.0  # how long work takes, compared with LEARN, SPLIT, SHIFT and MIX
        self._tasks: set[asyncio.Task[Any]] = set()
        self._event = asyncio.Event()
        self._heard: Segment | None = None
        self._started_at = 0.0
        self._agent_seen = 0.0
        self._agent_waits = 0
        self._cache: dict[str, Analysis] = {}
        self._entered: dict[int, tuple[str, str]] = {}  # song start sample -> how it came in
        self._retry_at = 0.0
        self._covering: asyncio.Task[None] | None = None
        self._unchecked: set[str] = set()  # songs that could not be checked for bad words

    # --- small things

    def _source(self, n: int) -> np.ndarray:
        out = self.timeline.read(n)
        self.ring.push(out)
        return out

    def changed(self) -> None:
        self.on_change()

    def say(self, text: str) -> None:
        self.log.appendleft({"at": time.time(), "text": text})
        self.changed()

    def emit(self, kind: str, **data: Any) -> None:
        """Tell a waiting agent."""
        self.events.append({"seq": next(self._seq), "kind": kind, **data})
        self._event.set()
        self._event = asyncio.Event()

    def spawn(self, job: Any) -> asyncio.Task[Any]:
        t = asyncio.create_task(job)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)
        return t

    @property
    def heard(self) -> int:
        """Set sample that is leaving the speakers right now."""
        return max(self.timeline.pos - int(self.player.latency * SR), 0)

    @property
    def agent_attached(self) -> bool:
        return self.settings.mode == "agent" and (
            self._agent_waits > 0 or time.monotonic() - self._agent_seen < AGENT_GONE
        )

    def agent_here(self) -> None:
        was = self.agent_attached
        self._agent_seen = time.monotonic()
        if was != self.agent_attached:
            self.changed()

    async def _analysis(
        self, track: Track, status: Callable[[str], None] | None = None, priority: int = 5
    ) -> Analysis:
        if track.id in self._cache:
            return self._cache[track.id]
        if not analysis.is_ready(track.id):
            began = time.monotonic()
            try:
                await self.prep.call("analyze", priority, status, b=track)
            except WorkerError as e:
                self.bad.add(track.id)
                raise WorkerError(f"I couldn't read {track.title}: {e}") from e
            self._timed(began, LEARN)
        an = await asyncio.to_thread(analysis.load, track)
        self._cache[track.id] = an
        while len(self._cache) > 200:  # about 0.3 MB each
            self._cache.pop(next(iter(self._cache)))
        return an

    async def _words(
        self, track: Track, status: Callable[[str], None] | None = None, priority: int = 5
    ) -> None:
        """Find the bad words of an analysed song, if they are to be bleeped."""
        if not self.settings.bleep or bleep.known(track.id):
            return
        try:
            await self.prep.call("analyze", priority, status, b=track, clean=True)
        except WorkerError:
            self.bad.add(track.id)
            self._unchecked.add(track.id)
            raise

    def _timed(self, began: float, expected: float) -> None:
        """Learn how fast this Mac is at the moment: a full battery and a cool machine make a big difference."""
        ratio = float(np.clip((time.monotonic() - began) / expected, 0.1, 4))
        self._pace += 0.4 * (ratio - self._pace)

    async def _sound(
        self, op: str, priority: int, status: Callable[[str], None] | None, split: bool, **job: Any
    ) -> dict[str, Any]:
        """Have a mix or a song made. Only the `prep` process splits songs, so the model is loaded once."""
        if split:
            await self.prep.call("stems", priority, status, **job)
        return await self.mix.call(op, priority, status, **job)

    async def _song_sound(
        self, deck: Deck, start: float, home: int | None, clean: bool, priority: int
    ) -> np.ndarray:
        """The whole song for the timeline, in the key of the deck from `start` seconds until beat `home`."""
        job = {
            "b": deck.an.track,
            "semis": deck.semis,
            "start": max(start, 0.0),
            "home": home,
            "clean": clean,
        }
        r = await self._sound("body", priority, None, bool(deck.semis) or clean, **job)
        return await asyncio.to_thread(np.load, r["body"])

    def _ready(self, track: Track) -> bool:
        return analysis.is_ready(track.id) and (not self.settings.bleep or bleep.known(track.id))

    # --- life

    async def run(self) -> None:
        """The director. Runs until cancelled."""
        await self.speakers.open()
        looked = pruned = time.monotonic()
        while True:
            try:
                self._observe()
                self._cover()
                await self._direct()
                now = time.monotonic()
                if now - looked > 3:
                    looked = now
                    if await self.speakers.refresh():
                        self.changed()
                if now - pruned > 60:
                    pruned = now
                    await asyncio.to_thread(analysis.prune, self._in_use(), settings.cache_bytes(self.file))
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("director")
            await asyncio.sleep(0.2)

    async def close(self) -> None:
        self.timeline.playing = False
        for t in [*self._tasks, self._planning]:  # a draft is one of the tasks
            if t:
                t.cancel()
        await asyncio.to_thread(self.player.stop)
        await asyncio.gather(self.prep.close(), self.mix.close())

    def _in_use(self) -> set[str]:
        ids = {i.track.id for i in self.queue} | set(self.played[-3:])
        for p in (self.pending, self._draft and self._draft.pending):
            if p:
                ids.add(p["track"].id)
        for s in self.timeline.chain:
            ids.add(s.deck.an.track.id if s.deck else s.score.b.an.track.id)  # type: ignore[union-attr]
        return ids

    def _observe(self) -> None:
        """Notice what the listener has just started to hear."""
        seg = self.timeline.at(self.heard)
        if seg is None or seg is self._heard:
            return
        old, self._heard = self._heard, seg
        if old and seg.start == old.start:  # same thing, only its end was moved
            return
        if seg.score is not None:
            self.recent = [*self.recent, seg.score.style][-4:]
            self.say(f"{seg.score.label}: {seg.score.why}" if seg.score.why else seg.score.label)
        elif seg.deck is not None:
            self._song_began(seg)
        self.changed()

    def _song_began(self, seg: Segment) -> None:
        assert seg.deck is not None
        track = seg.deck.an.track
        if self.played and self._started_at:
            before = self.lib.get(self.played[-1])
            if before:
                style, label = self._how
                self.history.insert(
                    0, {"card": before.card(), "style": style, "label": label, "at": self._started_at}
                )
                del self.history[60:]
        self._how = self._entered.pop(seg.start, ("start", "Opened the set" if not self.history else ""))
        self._started_at = time.time()
        self.played.append(track.id)
        settings.save(self.file, heard=track.id)
        for r in self.requests:
            if r["status"] == "playing":
                r |= {"status": "done", "message": "Played"}
            elif r["status"] == "queued" and r["_track"] == track.id:
                r |= {"status": "playing", "message": "Playing now"}
        self.emit("song", title=track.title, artist=track.artist)

    _how: tuple[str, str] = ("start", "Opened the set")

    # --- directing

    async def _direct(self) -> None:
        tl = self.timeline
        if not self.started or self.warming:
            return
        if tl.dry and tl.playing:
            await self._rescue()
            return
        if self._planning and self._planning.done():
            if not self._planning.cancelled() and (e := self._planning.exception()):
                if not isinstance(e, Refused):
                    log.error("planning broke", exc_info=e)
                self._retry_at = time.monotonic() + 3
            self._planning = None
        base = tl.tail
        if self.plan and (base is None or self.plan.base.start != base.start):
            self.plan = None  # it has begun
        if base is None or not tl.playing:
            return
        if self._planning:
            self._watch_the_clock(base)
            return
        if self.plan:
            self._draft_ahead()
            return
        if time.monotonic() < self._retry_at:
            return
        if self._deferring(base):
            return
        self._start_plan(Ask())

    def _watch_the_clock(self, base: Segment) -> None:
        """If a song takes so long to get to know that the music would run out, take one that we know."""
        p = self.pending
        if p and not p["known"] and self._left(base) < 25 + 1.5 * self._pace * (30 * SPLIT + MIX):
            if p["item"]:
                self.say(f"{p['track'].title} needs a little longer, so it comes after the next one.")
            self._start_plan(Ask(hurry=True))

    def _key(self, base: Segment) -> tuple[Any, ...]:
        return base.start, id(base.deck), self.settings, self.queue[0].qid if self.queue else None

    def _draft_ahead(self) -> None:
        """While one mix is lined up, make the one after it. Then a song that comes in late is no problem."""
        base = self.timeline.chain[-1]
        if base.deck is None or self.agent_attached:
            self._drop_draft()
            return
        if self._draft and self._draft.key == self._key(base):
            return
        self._drop_draft()
        self._draft = Draft(self._key(base))
        self._draft.task = self.spawn(self._make_draft(self._draft, base))

    def _drop_draft(self) -> None:
        if self._draft and self._draft.task:
            self._draft.task.cancel()
        self._draft = None

    async def _make_draft(self, draft: Draft, base: Segment) -> Made | None:
        try:
            return await self._compose(Ask(), base, 1.0, draft)
        except (TooLate, WorkerError, Refused, ValueError, KeyError) as e:
            log.info("no draft: %s", e or type(e).__name__)
            item = (draft.pending or {}).get("item")
            if item and item.track.id in self.bad:
                self._drop(item, str(e))
        return None

    async def _adopt(self) -> Plan | None:
        """Line up the draft, now that its first song has come in."""
        draft, base = self._draft, self.timeline.tail
        if draft is None or draft.task is None or base is None or draft.key != self._key(base):
            self._drop_draft()
            return None
        draft.shown, self.pending = True, draft.pending
        self.changed()
        made = await draft.task
        self._draft = None
        return self._line_up(made) if made else None

    def _cover(self) -> None:
        """Keep everything that is lined up in step with the bleep button, soonest first."""
        if self._covering and not self._covering.done():
            return
        want, pos = self.settings.bleep, self.timeline.pos
        for s in self.timeline.chain:
            track = s.deck.an.track if s.deck else s.score.b.an.track  # type: ignore[union-attr]
            if s.end > pos and s.clean != want and not (want and track.id in self._unchecked):
                self._covering = self.spawn(self._recover(s, want))
                return

    async def _recover(self, s: Segment, clean: bool) -> None:
        try:
            if s.deck:
                audio = await self._song_sound(s.deck, s.offset / SR - 1, s.home, clean, -1)
            else:
                r = await self._sound("render", -1, None, True, **s.extra["job"], clean=clean)
                audio = await asyncio.to_thread(np.load, r["mix"])
                Path(r["mix"]).unlink(missing_ok=True)
        except WorkerError as e:
            log.warning("bleep: %s", e)
            if clean:
                for deck in (s.deck,) if s.deck else (s.score.a, s.score.b):  # type: ignore[union-attr]
                    if not bleep.known(deck.an.track.id):
                        self._unchecked.add(deck.an.track.id)
                self.say(str(e))
            await asyncio.sleep(5)
            return
        self.timeline.swap(s, audio, clean)
        self.changed()

    def bleeping(self) -> str:
        """off | listening | on | failed, for the song being heard."""
        if not self.settings.bleep:
            return "off"
        s = self.timeline.at(self.heard)
        if s is None or s.clean:
            return "on"
        ids = {d.an.track.id for d in ((s.deck,) if s.deck else (s.score.a, s.score.b))}  # type: ignore[union-attr]
        return "failed" if ids & self._unchecked else "listening"

    def _left(self, base: Segment) -> float:
        return (base.end - self.timeline.pos) / SR

    def _deferring(self, base: Segment) -> bool:
        """Leave a present agent room to choose, but never so long that the song runs out."""
        if not self.agent_attached:
            return False
        played = (self.timeline.pos - base.start) / SR
        grace = {"short": 20.0, "medium": 45.0, "full": 90.0}[self.settings.length]
        return played < grace and self._left(base) > 75

    def _start_plan(self, ask: Ask) -> asyncio.Task[Plan | None]:
        if self._planning and not self._planning.done():
            self._planning.cancel()
        if ask != Ask():
            self._drop_draft()  # made for another future, and its work is in the way
        self._planning = asyncio.create_task(self._make_plan(ask))
        return self._planning

    async def _make_plan(self, ask: Ask) -> Plan | None:
        me = asyncio.current_task()
        try:
            if ask == Ask() and self._draft and (plan := await self._adopt()):
                return plan
            for margin in (1.0, 2.0, 3.5):
                try:
                    return await self._prepare(ask, margin)
                except TooLate:
                    continue
            if ask.kind != "auto":
                raise Refused("There is not enough of this song left for that")
            self._retry_at = time.monotonic() + 3
        except (WorkerError, Refused, ValueError, KeyError) as e:
            why = f"missing {e}" if isinstance(e, KeyError) else str(e)
            log.warning("plan failed: %s", why)
            self._retry_at = time.monotonic() + 1
            if ask.kind == "agent":
                raise Refused(why) from e
            self.say(
                why if isinstance(e, (WorkerError, Refused)) else "That mix didn't work out. Trying another."
            )
            bad = (self.pending or {}).get("item")
            if bad and bad.track.id in self.bad:
                self._drop(bad, why)
        finally:
            if self._planning is me:
                self.pending = None
                self.changed()
        return None

    def _drop(self, item: Item, why: str) -> None:
        self.queue = [q for q in self.queue if q.qid != item.qid]
        for r in self.requests:
            if r["id"] == item.request:
                r |= {"status": "failed", "message": why}

    def _earliest(self, base: Segment, seconds: float) -> int:
        """First beat of the base song that is at least `seconds` away and will be heard."""
        assert base.deck is not None
        src = base.src(max(self.timeline.pos + seconds * SR, base.start + 2 * SR))
        return int(np.ceil(base.deck.an.beat_at(src)))

    def _work(self, score: Score) -> float:
        """Seconds it will take to make this mix."""
        split, shift = render.effort(score)
        return self._pace * (split * SPLIT + (3 if split else 0) + shift * SHIFT + MIX)

    def _slack(self, base: Segment, score: Score) -> float:
        """Seconds between the moment this mix can be ready and the moment it has to begin."""
        start = base.start - base.offset + score.a.an.time(score.a_start) * SR
        return (start - self.timeline.pos) / SR - self._work(score)

    async def _prepare(self, ask: Ask, margin: float) -> Plan | None:
        base = self.timeline.tail
        if base is None or base.deck is None:
            raise Refused("Nothing is playing yet")
        return self._line_up(await self._compose(ask, base, margin))

    async def _compose(self, ask: Ask, base: Segment, margin: float, draft: Draft | None = None) -> Made:
        """Choose the next song and a way into it, and make the sound."""
        assert base.deck is not None
        item: Item | None = None
        track = ask.track
        if track is None and ask.kind != "auto" and self.plan:
            track, item = self.plan.track, self.plan.item
        elif track is None and self.queue:
            item = self.queue[0]
            if ask.hurry:
                item = next((q for q in self.queue if self._ready(q.track)), None)
            track = item.track if item else None
        elif track is not None:
            item = next((q for q in self.queue if q.track.id == track.id), None)
            if item is None and self.plan and self.plan.track.id == track.id:
                item = self.plan.item
        quick = ask.kind == "skip"
        priority = BACKGROUND if draft else 0

        def show_status(t: Track, text: str, known: bool) -> None:
            p = {"track": t, "status": text, "item": item, "known": known}
            if draft:
                draft.pending = p
            if draft is None or draft.shown:
                self.pending = p
                self.changed()

        if track is None:
            track = await self._choose(
                base, quick, ask.hurry, priority, lambda t, k: show_status(t, "auditioning", k)
            )
        chosen, known = track, ask.hurry or self._ready(track)

        def status(text: str) -> None:
            show_status(chosen, text, known)

        status("thinking")
        if quick and not analysis.is_ready(track.id):
            self.say(f"Skipping as soon as {track.title} is ready.")
        b = await self._analysis(track, status, priority)
        await self._words(track, status, priority)
        known = True
        status("thinking")
        lead = (3.0 if quick else 7.0) * margin
        earliest = self._earliest(base, lead)
        only = dict(ask.only or {})
        a = base.deck
        if base.home is not None:
            asked = only.get("exit")
            before = quick or ask.kind == "mix_now" or (asked is not None and asked <= base.home)
            if earliest > base.home or not before:
                a, earliest = base.leaving, max(earliest, base.home + 1)
        if ask.kind not in ("skip", "mix_now") and "exit" not in only and earliest > planner.music_end(a.an):
            only["exit"] = a.an.snap_down(len(a.an.beats) - 2)
        clean = self.settings.bleep
        tried: list[tuple[float, Move, dict[str, Any], dict[str, Any]]] = []
        while True:
            found = await asyncio.to_thread(
                self._pick_move, ask, base, a, b, earliest, lead, only, [t[1] for t in tried]
            )
            if found is None:
                if tried:
                    break
                raise TooLate
            move, score = found
            status("rendering")
            job = {
                "a": a.an.track, "a_semis": a.semis, "b": track, "move": move.__dict__, "custom": ask.script,
            }  # fmt: skip
            expected, split = self._work(score) / self._pace, clean or render.effort(score)[0] > 0
            began = time.monotonic()
            r = await self._sound("render", priority, None, split, **job, clean=clean)
            if draft is None:  # a draft may have been put aside for a while
                self._timed(began, expected)
            tried.append((hole(r["loudness"]), move, r, job))
            # nobody checks the automatic DJ's mixes by ear, so it listens itself and tries another way in
            again = (
                ask.kind == "auto" and len(tried) < 3 and self._slack(base, score) > 15 + self._work(score)
            )
            if tried[-1][0] <= DEEP or not again:
                break
        in_time = [t for t in tried if mix_start(t[1], a, b, ask) >= self._earliest(base, 3)] or tried[-1:]
        _, move, r, job = min(in_time, key=lambda t: t[0])
        for t in tried:
            if t[1] is not move:
                Path(t[2]["mix"]).unlink(missing_ok=True)
        built = planner.build(move, a.an, a.semis, b, ask.script)
        assert built is not None
        mix, body = await asyncio.gather(
            asyncio.to_thread(np.load, r["mix"]), asyncio.to_thread(np.load, r["body"])
        )
        Path(r["mix"]).unlink(missing_ok=True)
        score = replace(built, a=a, why=ask.why or built.why)  # keep the deck that is playing
        extra = await asyncio.to_thread(show.transition_extra, score)
        extra |= {"entry": round(b.time(move.entry), 2), "job": job}
        home = planner.homecoming_of(score)
        return Made(base, score, mix, body, extra, clean, home, move, ask, item, r["loudness"])

    def _line_up(self, m: Made) -> Plan:
        seg = self.timeline.splice(m.base, m.score, m.mix, m.body, m.extra, clean=m.clean, home=m.home)
        if seg is None:
            raise TooLate
        return self._install(Plan(m.base, seg, m.move, m.ask, m.item, m.loudness))

    def _install(self, plan: Plan) -> Plan:
        old = self.plan
        if old and old.item and old.track.id != plan.track.id:
            self.queue.insert(0, old.item)  # a request that was pushed back keeps its place
        if plan.item:
            self.queue = [q for q in self.queue if q.qid != plan.item.qid]
        self.plan = plan
        s = plan.seg.score
        assert s is not None
        self._entered[plan.seg.end] = (s.style, s.label)
        self.say(f"Next up, {plan.track.title} by {plan.track.artist}. {s.label}.")
        self.emit("planned", title=plan.track.title, by=plan.ask.kind)
        self._look_ahead()
        return plan

    def _look_ahead(self) -> None:
        """Get the song after next ready while there is time."""
        for q in self.queue[:2]:
            if not self._ready(q.track):
                self.spawn(self._warm(q.track))

    async def _warm(self, track: Track) -> None:
        with contextlib.suppress(WorkerError):
            await self._analysis(track, priority=8)
            await self._words(track, priority=8)

    @staticmethod
    def _phrase_after(an: Analysis, beat: int) -> int:
        """The next 4-bar line, counted from the start of the section."""
        s = next((s for s in an.sections if s.start <= beat < s.end), an.sections[-1])
        bars = 4 * an.meter
        return an.snap_down(s.start + int(np.ceil((beat - s.start) / bars)) * bars)

    def _pick_move(
        self,
        ask: Ask,
        base: Segment,
        deck: Deck,
        b: Analysis,
        earliest: int,
        lead: float,
        only: dict[str, Any],
        avoid: Sequence[Move] = (),
    ) -> tuple[Move, Score] | None:
        """The best way into b that can be ready in time."""
        now = ask.kind in ("skip", "mix_now")
        best: tuple[float, Move, Score] | None = None
        for later in (0, 8, 16, 28, 45) if now else (0,):  # leave as soon as the work allows
            if now:
                go = max(self._earliest(base, lead + later), earliest)
                quick = ask.kind == "skip"
                only = {
                    **only,
                    "exit": deck.an.snap_down(go + 9) if quick else self._phrase_after(deck.an, go + 2),
                }
            for m, s in self._moves(ask, base, deck, b, earliest, only, avoid):
                slack = self._slack(base, s) if ask.kind != "agent" else lead
                if slack >= min(lead, 7):
                    return m, s
                if best is None or slack > best[0]:
                    best = slack, m, s
        if best and not avoid:
            return best[1:]  # nothing is sure to be ready in time, but it is worth a try
        if ask.kind == "agent":
            if only.get("exit") is not None and only["exit"] < earliest:
                raise Refused(
                    f"That exit has gone by or is too soon. The earliest now is {deck.an.time(earliest):.1f} s."
                )
            raise Refused("That does not fit these two songs. Try another style, exit or entry.")
        return None

    def _moves(
        self,
        ask: Ask,
        base: Segment,
        deck: Deck,
        b: Analysis,
        earliest: int,
        only: dict[str, Any],
        avoid: Sequence[Move],
    ) -> Iterator[tuple[Move, Score]]:
        """Ways into b that work, best first."""
        a, semis, quick = deck.an, deck.semis, ask.kind == "skip"
        start = round(a.beat_at(base.offset / SR))
        last = a.beat_at(a.last_sound)
        for tries in (quick,) if only.get("style") or quick else (False, True):
            if ask.script and "style" not in only:
                only = {**only, "style": "back_to_back"}  # only its exit and entry matter
                tries = False
            pool = planner.options(
                a, semis, earliest, start, b, self.settings.style, self.settings.length, self._styles(base),
                tries, only, self.rng,
            )  # fmt: skip
            for m in pool:
                if any((m.style, m.exit, m.entry) == (o.style, o.exit, o.entry) for o in avoid):
                    continue
                if avoid and m.style in GAPS:
                    continue
                s = planner.build(m, a, semis, b, ask.script)
                if s and s.a_start >= earliest and s.a_start < last:
                    if ask.script and planner.clashes(s, m.harmony):
                        raise Refused(
                            f"The voice would clash with the other song's music (harmony {m.harmony:.2f}). "
                            "Try other semis, or put it over drums only."
                        )
                    yield m, s
            if ask.kind == "agent":
                break

    def _styles(self, base: Segment) -> list[str]:
        """Styles of the last few mixes before `base`, those that are lined up included."""
        now = self._heard.start if self._heard else -1
        coming = [s.score.style for s in self.timeline.chain if s.score and now < s.start < base.start]
        return [*self.recent, *coming]

    # --- choosing songs

    def pool(self) -> list[Track]:
        return [t for t in self.lib.all() if playable(t) and t.id not in self.bad and not is_christmas(t)]

    def _unheard(self, tracks: Sequence[Track], base: Segment | None = None) -> list[Track]:
        """Without songs that were played or are on their way (up to `base`), whatever version we have of them."""
        ids = self.played[-150:]
        ids += [
            s.deck.an.track.id for s in self.timeline.chain if s.deck and (not base or s.start <= base.start)
        ]
        ids += [q.track.id for q in self.queue]
        names = [song_name(t) for t in map(self.lib.get, ids) if t]
        heard, lately = set(names), {title for title, _ in names[-12:]}  # lately: no covers either
        return [t for t in tracks if song_name(t) not in heard and song_name(t)[0] not in lately]

    def shortlist(self, base: Segment, n: int = 6, repeats: bool = False) -> list[Track]:
        assert base.deck is not None
        an = base.deck.an
        artists = [t.artist for t in (self.lib.get(i) for i in self.played[-6:]) if t]
        pool = self.pool() if repeats else self._unheard(self.pool(), base)
        return planner.shortlist(
            pool, an.track, an.bpm, base.leaving.key, [an.track.id], artists,
            self.settings.energy, n, songs.known(), self.rng,
        )  # fmt: skip

    async def _choose(
        self,
        base: Segment,
        quick: bool,
        hurry: bool,
        priority: int,
        show_status: Callable[[Track, bool], None],
    ) -> Track:
        """Listen to a few good candidates and take the one that mixes best from here."""
        assert base.deck is not None
        a = base.leaving
        names = await asyncio.to_thread(self.shortlist, base, 5)
        if not names:
            self.played = self.played[-1:]  # everything has been played: start over
            names = await asyncio.to_thread(self.shortlist, base, 5)
        names = names or await asyncio.to_thread(self.shortlist, base, 5, True)  # very few songs
        if not names:
            raise Refused("There are no songs to choose from")
        learn = 45 + 1.5 * self._pace * LEARN  # seconds that must be left to get to know a song
        everyone = await asyncio.to_thread(self.shortlist, base, 120)
        known = songs.known()
        familiar = [t for t in everyone if t.id in known]
        familiar = [t for t in familiar if self._ready(t)] or familiar
        if quick or hurry or self._left(base) < learn:
            names = familiar[: RATED // 3] or names[:1]
        else:  # what is known costs next to nothing to try, so try a lot of it
            names += [t for t in familiar[:RATED] if t not in names]
        best: tuple[float, Track] | None = None
        start = round(a.an.beat_at(base.offset / SR))
        fresh = 0
        for i, t in enumerate(names):
            if t.id not in known:  # takes a while, so only try a couple
                if best and (fresh >= 2 or self._left(base) < learn):
                    continue
                fresh += 1
            show_status(t, t.id in known or hurry)
            try:
                b = await self._analysis(t, priority=max(priority, 1))
            except WorkerError as e:
                self.say(str(e))
                continue
            moves = await asyncio.to_thread(
                planner.options, a.an, a.semis, max(self._earliest(base, 8), (base.home or 0) + 1), start, b,
                self.settings.style, self.settings.length, self._styles(base), quick, None, self.rng,
            )  # fmt: skip
            mood = 1 - 0.3 * i / (i + 12)  # earlier ones suit it better
            s = mood * moves[0].score if moves else 0.0
            if moves and abs(moves[0].semis) > 3:
                s *= 0.7  # there are plenty of songs that need less
            if best is None or s > best[0]:
                best = (s, t)
        if best is None:
            raise Refused("None of those songs would open. Trying others.")
        return best[1]

    # --- starting and rescuing

    async def _cue(self, deck: Deck, at: int, how: tuple[str, str]) -> None:
        clean = self.settings.bleep
        audio = await self._song_sound(deck, deck.an.time(at) - 1, None, clean, 0)
        seg = self.timeline.cue(deck, audio, at, clean)
        self._entered[seg.start] = how

    def _take(self, track: Track) -> None:
        for q in self.queue:
            if q.track.id == track.id:
                self.queue.remove(q)
                return

    async def _begin(self, track: Track | None = None, entry: float | None = None, semis: int = 0) -> None:
        """Open the set at the hook, or `entry` seconds into the song to pick a set up again."""

        def status(text: str) -> None:
            name = track.title if track else "the first song"
            self.warming = {
                "analyzing": f"Listening to {name}",
                "separating stems": f"Pulling the vocals and drums out of {name}",
                "listening for bad words": f"Checking {name} for bad words",
            }.get(text, f"Getting {name} ready")
            self.changed()

        try:
            for _ in range(5):
                if track is None:
                    track = self.queue[0].track if self.queue else self._opener()
                status("")
                try:
                    an = await self._analysis(track, status, priority=0)
                    await self._words(track, status, priority=0)
                    break
                except WorkerError as e:
                    self.say(str(e))
                    self._take(track)
                    track = None
            else:
                raise Refused("None of the songs I tried would open")
            assert track is not None
            self._take(track)
            at = planner.opening(an)[0] if entry is None else an.snap_down(an.beat_at(entry))
            await self._cue(Deck(an, semis), at, ("start", "Opened the set"))
            await asyncio.to_thread(self.player.start)
            self.timeline.playing = True
            self.started = True
            self.say(f"Opening with {track.title} by {track.artist}.")
        except (WorkerError, Refused, OSError, RuntimeError) as e:
            log.exception("could not start")
            self.say(f"Couldn't start: {e}")
            self.emit("problem", text=str(e))
        finally:
            self.warming = None
            self.changed()

    def _opener(self) -> Track:
        pool = self.pool()
        if not pool:
            raise Refused("There are no songs in the library yet")
        pool = self._unheard(pool) or pool
        known = songs.known()
        ready = [t for t in pool if t.id in known and t.lyrics]
        return self.rng.choice(ready if len(ready) > 5 else [t for t in pool if t.lyrics] or pool)

    async def _rescue(self) -> None:
        """The song ran out before a mix was ready. Get anything good on, now."""
        if self._planning:
            self._planning.cancel()
            self._planning = None
        self._drop_draft()
        known = songs.known()
        ready = [q.track for q in self.queue if q.track.id in known]
        ready = ready or self._unheard([t for t in self.pool() if t.id in known])
        last = {song_name(t)[0] for t in map(self.lib.get, self.played[-20:]) if t}
        ready = ready or [t for t in self.pool() if t.id in known and song_name(t)[0] not in last]
        ready = [t for t in ready if self._ready(t)] or ready  # no time to listen for bad words
        track = ready[0] if self.queue and ready else self.rng.choice(ready or self.pool())
        an = await self._analysis(track, priority=0)
        self._take(track)
        self.plan = None
        await self._cue(Deck(an), planner.landing(an), ("back_to_back", "Straight in"))
        self.say(f"Straight into {track.title}.")

    # --- what people ask for

    async def control(self, action: str) -> None:
        tl = self.timeline
        if action == "play":
            if self.warming:
                return
            if not self.started:
                self.warming = "Getting ready"
                self.changed()
                self.spawn(self._begin())
                return
            if not self.player.running:
                await asyncio.to_thread(self.player.start)
            tl.playing = True
        elif action == "pause":
            tl.playing = False
        elif action in ("skip", "mix_now"):
            if not self.started or tl.tail is None:
                raise Refused("Nothing is playing yet")
            seg = tl.at(tl.pos)
            if action == "mix_now" and seg and seg.score:
                raise Refused("A mix is already happening")
            if self.plan and self.plan.seg.start - tl.pos < (6 if action == "skip" else 12) * SR:
                return  # it is about to happen anyway
            tl.playing = True
            self.say("Getting out of this one." if action == "skip" else "Bringing the next mix forward.")
            self.emit(action)
            self._start_plan(Ask(action))
        else:
            raise Refused("action must be play, pause, skip or mix_now")
        self.changed()

    def set_settings(self, new: dict[str, Any]) -> None:
        old = self.settings
        self.settings = old.changed(new)
        settings.save(self.file, dj=self.settings)
        if old.mode != self.settings.mode:
            self.emit("mode", mode=self.settings.mode)
        elif replace(self.settings, bleep=old.bleep) != old:
            self.emit("settings", **new)
            if (
                self.plan
                and self.plan.ask.kind == "auto"
                and self.plan.seg.start - self.timeline.pos > 30 * SR
            ):
                self._start_plan(Ask(track=self.plan.track if self.plan.item else None))
        if old.bleep != self.settings.bleep:
            self.bad -= self._unchecked
            self._unchecked.clear()
            self.say("Bleeping bad words." if self.settings.bleep else "Bleeping is off.")
            if self.settings.bleep and self.plan:
                self._look_ahead()
        self.changed()

    def edit_queue(self, op: str, qid: int) -> None:
        i = next((i for i, q in enumerate(self.queue) if q.qid == qid), None)
        if i is None:
            raise Refused("That song has already left the queue")
        q = list(self.queue)
        item = q.pop(i)
        if op == "remove":
            self._settle(item, "done", "Taken out of the queue")
        elif op in ("up", "down", "next"):
            q.insert({"up": max(i - 1, 0), "down": i + 1, "next": 0}[op], item)
        else:
            raise Refused("op must be remove, up, down or next")
        self.queue = q
        busy = self.pending and self.pending["item"]
        if self._planning and busy and busy.qid == qid and op in ("remove", "down"):
            self._planning.cancel()
        elif op == "next":
            self._reconsider(item)
        self.changed()

    def _settle(self, item: Item, status: str, message: str) -> None:
        for r in self.requests:
            if r["id"] == item.request:
                r |= {"status": status, "message": message}

    def _reconsider(self, item: Item, force: bool = True) -> None:
        """Let a request take the next slot if there is still time to rehearse it."""
        if not self.started or self.timeline.tail is None:
            return
        plan = self.plan
        if plan is None:
            if self._planning and self.pending and self.pending["item"] and not force:
                return
            if not self._planning and self._deferring(self.timeline.tail):
                return
            self._start_plan(Ask(track=item.track))
        elif (
            force or (plan.item is None and plan.ask.kind != "agent")  # the agent chose that mix on purpose
        ) and plan.seg.start - self.timeline.pos > 15 * SR:
            self._start_plan(Ask(track=item.track))

    def enqueue(
        self, track: Track, who: str, note: str = "", first: bool = False, request: int | None = None
    ) -> Item:
        item = Item(next(self._ids), track, who, note, request)
        if first:
            self.queue.insert(0, item)
        else:
            mine = [i for i, q in enumerate(self.queue) if q.who == "you"]
            at = (mine[-1] + 1 if mine else 0) if who == "you" else len(self.queue)
            self.queue.insert(at, item)
        if self.queue[0] is item:
            self._reconsider(item, force=first)
        if self.plan:
            self._look_ahead()
        self.changed()
        return item

    async def request(self, body: dict[str, Any]) -> dict[str, Any]:
        query = str(body.get("query") or "").strip()[:200]
        kind = body.get("kind", "auto")
        if kind not in ("auto", "song", "artist", "genre"):
            raise Refused("kind must be auto, song, artist or genre")
        if not (query or body.get("track_id") or body.get("url")):
            raise Refused("Say what you want to hear")
        url = body.get("url")
        if url is not None:
            url = downloads.clean_url(str(url))
        r = {
            "id": next(self._ids), "query": query, "kind": kind, "status": "searching",
            "message": "Looking for it", "card": None, "_track": None,
        }  # fmt: skip
        self.requests.insert(0, r)
        del self.requests[30:]
        self.changed()
        self.spawn(self._serve(r, body.get("track_id"), url, bool(body.get("next"))))
        return public(r)

    async def _serve(self, r: dict[str, Any], tid: str | None, url: str | None, first: bool) -> None:
        def note(status: str, message: str) -> None:
            r.update(status=status, message=message)
            self.changed()

        try:
            tracks = await self._find(r, tid, url, note)
            for i, t in enumerate(reversed(tracks) if first else tracks):
                r["card"] = r["card"] or t.card()
                r["_track"] = r["_track"] or t.id
                self.enqueue(
                    t, "you", f"You asked for {r['query']}" if len(tracks) > 1 else "", first, r["id"]
                )
                if i == 0 and not self.started and not self.warming:
                    note("queued", "Ready when you press play")
            if self.started:
                more = f" and {len(tracks) - 1} more" if len(tracks) > 1 else ""
                note("queued", f"In the queue{more}")
            self.emit(
                "request", query=r["query"], songs=[f"{t.title} by {t.artist}" for t in tracks], next=first
            )
        except (downloads.DownloadError, Refused, ValueError) as e:
            note("failed", str(e))
        except Exception:
            log.exception("request")
            note("failed", "Something went wrong with that one")

    async def _find(
        self, r: dict[str, Any], tid: str | None, url: str | None, note: Callable[[str, str], None]
    ) -> list[Track]:
        if tid:
            t = self.lib.get(tid)
            if t is None:
                raise Refused("That song is not in the library any more")
            return [t]
        if url:
            return [await self._download(url, note)]
        q, kind = r["query"], r["kind"]
        found: list[Track]
        if kind == "auto":
            kind, found = await asyncio.to_thread(self.lib.classify, q)
        elif kind == "artist":
            found = await asyncio.to_thread(self.lib.by_artist, q)
        elif kind == "genre":
            found = await asyncio.to_thread(self.lib.by_genre, q)
        else:
            found = await asyncio.to_thread(self.lib.search, q)
        r["kind"] = kind
        if kind == "song":
            if found:
                return found[:1]
        else:
            busy = {i.track.id for i in self.queue} | self.bad
            fresh = [t for t in found if playable(t) and t.id not in busy]
            unheard = self._unheard(fresh) or fresh
            if unheard:
                return self._fit(unheard, 2)
        if not self.settings.auto_download:
            raise Refused("Not in your library, and downloading is switched off in Settings")
        ready = await asyncio.to_thread(downloads.status)
        if not ready["ready"]:
            raise Refused(ready["message"])
        if kind == "artist":
            hits = await downloads.artist_top(q, 5)
            hits = self.rng.sample(hits[:4], 1) if hits else []
        else:
            hits = await downloads.search_catalog(q, 3)
        if not hits:
            raise Refused("Couldn't find that anywhere")
        note("downloading", f"Downloading {hits[0]['title']}")
        return [await self._download(hits[0]["url"], note)]

    def _fit(self, tracks: list[Track], n: int) -> list[Track]:
        """The n that suit the moment best, with some variety."""
        tracks = list({song_name(t): t for t in reversed(tracks)}.values())  # one version of each
        base = self.timeline.tail
        if base is None or base.deck is None:
            return self.rng.sample(tracks, min(n, len(tracks)))
        an, key = base.deck.an, base.deck.key
        ranked = sorted(
            tracks,
            key=lambda t: -planner.affinity(an.track, an.bpm, key, t, self.settings.energy)
            - self.rng.uniform(0, 0.6),
        )
        return ranked[:n]

    async def _download(self, url: str, note: Callable[[str, str], None]) -> Track:
        note("downloading", "Downloading")
        path = await downloads.download(url, lambda m: note("downloading", m))
        return await asyncio.to_thread(self.lib.add, path)

    # --- for the agent

    async def agent_plan(self, body: dict[str, Any]) -> dict[str, Any]:
        track = self.resolve(body.get("song"))
        only = {k: body.get(k) for k in ("style", "semis") if body.get(k) is not None}
        if only.get("style") and only["style"] not in planner.BUILDERS:
            raise Refused(f"style must be one of {', '.join(planner.BUILDERS)}")
        if not self.started:
            if self.warming:
                raise Refused("Still getting the first song ready")
            self.warming = f"Getting {track.title} ready"
            self.changed()
            entry = body.get("entry")
            await self._begin(track, None if entry is None else float(entry), int(body.get("semis") or 0))
            if not self.started:
                raise Refused(self.log[0]["text"])
            return {"started": track.title}
        base = self.timeline.tail
        assert base is not None and base.deck is not None
        b = await self._analysis(track, priority=0)
        if body.get("exit") is not None:
            only["exit"] = base.deck.an.snap_down(base.deck.an.beat_at(float(body["exit"])))
        if body.get("entry") is not None:
            only["entry"] = b.snap_down(b.beat_at(float(body["entry"])))
        ask = Ask("agent", track, only, body.get("score"), str(body.get("why") or ""))
        try:
            plan = await asyncio.shield(self._start_plan(ask))
        except asyncio.CancelledError:
            raise Refused("Something newer replaced this plan, such as a skip on the page") from None
        assert plan is not None and plan.seg.score is not None
        s = plan.seg.score
        return {
            "song": track.title, "style": s.style, "label": s.label,
            "exit": round(base.deck.an.time(plan.move.exit), 1), "entry": round(b.time(plan.move.entry), 1),
            "exit_beat": plan.move.exit, "entry_beat": plan.move.entry, "semis": plan.move.semis,
            "beats": s.beats, "seconds": round(float(s.times[-1]), 1),
            "starts_in": round((plan.seg.start - self.timeline.pos) / SR, 1),
            "harmony": round(plan.move.harmony, 2), "loudness_per_2s": plan.loudness,
        }  # fmt: skip

    def resolve(self, song: Any) -> Track:
        if not song:
            raise Refused("Say which song")
        t = self.lib.get(str(song))
        if t is None:
            found = self.lib.search(str(song), 1)
            if not found:
                raise Refused(f"No song like {song!r} in the library. Use request to download it.")
            t = found[0]
        return t

    async def agent_options(self, song: str) -> dict[str, Any]:
        track = self.resolve(song)
        base = self.timeline.tail
        b = await self._analysis(track, priority=0)
        out: dict[str, Any] = {
            "song": show.card(b),
            "outline": outline(b),
            "hook": round(b.time(b.hook.start), 1),
            "riffs": [round(b.time(d), 1) for d in planner.riffs(b)],
        }
        if base and base.deck:
            a = base.leaving
            start = round(a.an.beat_at(base.offset / SR))
            moves = await asyncio.to_thread(
                planner.options, a.an, a.semis, max(self._earliest(base, 10), (base.home or 0) + 1), start, b,
                self.settings.style, self.settings.length, self.recent, False, None, self.rng,
            )  # fmt: skip
            seen: set[str] = set()
            picks = [m for m in moves if not (m.style in seen or seen.add(m.style))]  # type: ignore[func-returns-value]
            out |= {"from": a.an.track.title, "moves": [m.json(a.an, b) for m in picks]}
        return out

    def brief(self, n: int = 10) -> dict[str, Any]:
        tl, base = self.timeline, self.timeline.tail
        out: dict[str, Any] = {
            "playing": tl.playing, "started": self.started, "warming": self.warming,
            "settings": self.settings.__dict__, "seq": self.events[-1]["seq"] if self.events else 0,
            "queue": [
                {"id": q.track.id, "title": q.track.title, "artist": q.track.artist, "from": q.who,
                 "ready": analysis.is_ready(q.track.id)} for q in self.queue
            ],
            "requests": [public(r) for r in self.requests if r["status"] in WAITING or r["status"] == "queued"][:6],
        }  # fmt: skip
        if base is None or base.deck is None:
            out["ideas"] = [self._idea(t) for t in self._openers(n)]
            return out
        an = base.deck.an
        at = base.src(max(tl.pos, base.start))
        earliest = an.time(self._earliest(base, 8))
        out |= {
            "now": show.card(an) | {"at": round(at, 1), "left": round(self._left(base), 1), "shift": base.deck.semis,
                                    "home": None if base.home is None else round(an.time(base.home), 1),
                                    "upcoming": base.start > tl.pos},
            "outline": outline(an), "earliest_exit": round(earliest, 1),
            "music_ends": round(an.time(planner.music_end(an)), 1), "recent_styles": self.recent,
        }  # fmt: skip
        if self.plan and self.plan.seg.score:
            out["planned"] = {
                "title": self.plan.track.title, "by": self.plan.ask.kind, "label": self.plan.seg.score.label,
                "starts_in": round((self.plan.seg.start - tl.pos) / SR, 1),
            }  # fmt: skip
        out["ideas"] = [self._idea(t) for t in self.shortlist(base, n)]
        return out

    def _openers(self, n: int) -> list[Track]:
        """Songs to open with: the ones that can start at once, and a few others."""
        pool = self.pool()
        pool = self._unheard(pool) or pool
        known = songs.known()
        ready = [t for t in pool if t.id in known]
        rest = [t for t in pool if t.id not in known]
        some = self.rng.sample(ready, min(len(ready), (n + 1) // 2))
        return some + self.rng.sample(rest, min(len(rest), n - len(some)))

    @staticmethod
    def _idea(t: Track) -> dict[str, Any]:
        return t.card() | {"ready": analysis.is_ready(t.id), "year": t.year}

    async def agent_wait(self, since: int, timeout: float) -> dict[str, Any]:
        """Hold until something happens that an agent should react to."""
        self.agent_here()
        self._agent_waits += 1
        self.changed()
        try:
            end = time.monotonic() + timeout
            while True:
                news = [e for e in self.events if e["seq"] > since and e["kind"] != "planned"]
                left = end - time.monotonic()
                if news or left <= 0:
                    return {"events": news, "seq": self.events[-1]["seq"] if self.events else since}
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._event.wait(), left)
        finally:
            self._agent_waits -= 1
            self.agent_here()

    # --- the page

    def state(self) -> dict[str, Any]:
        tl, heard = self.timeline, self.heard
        seg = tl.at(heard) or (tl.chain[-1] if tl.chain else None)
        now = nxt = mix = None
        if seg is not None:
            deck = seg.deck or seg.score.a  # type: ignore[union-attr]
            now = show.song_info(deck)
            after = seg if seg.score else next((s for s in tl.chain if s.start >= seg.end and s.score), None)
            active = seg.score is not None
            override = self.pending if not active and self.pending else None
            if override:
                nxt = self._pending_info(override)
            elif after is not None and after.score is not None:
                b = after.score.b
                nxt = show.song_info(b) | {
                    "status": "ready", "entry_label": after.score.entry_label, "entry": after.extra["entry"],
                }  # fmt: skip
                mix = show.transition_info(after, heard)
        busy = self.pending["item"].qid if self.pending and self.pending["item"] else None
        return {
            "t": "state",
            "playing": tl.playing,
            "started": self.started,
            "warming": self.warming,
            "set_pos": round(heard / SR, 2),
            "now": now,
            "next": nxt,
            "transition": mix,
            "queue": [
                {"qid": q.qid, "card": q.track.card(), "from": q.who, "note": q.note}
                for q in self.queue
                if q.qid != busy
            ],
            "history": self.history,
            "requests": [public(r) for r in self.requests],
            "log": list(self.log),
            "settings": dict(self.settings.__dict__),
            "bleeping": self.bleeping(),
            "agent": {"attached": self.agent_attached},
            "downloads": downloads.status(),
            "outputs": self.speakers.state(),
        }

    def _pending_info(self, p: dict[str, Any]) -> dict[str, Any]:
        an = self._cache.get(p["track"].id)
        base = show.song_info(Deck(an)) if an else {
            "card": p["track"].card(), "sections": [], "hook": None, "shift": 0, "play_bpm": p["track"].bpm,
        }  # fmt: skip
        return base | {"status": p["status"], "entry_label": None}

    def frame(self) -> dict[str, Any] | None:
        return show.frame(self.timeline, self.ring, self.player.latency, self.settings.bleep)


def hole(loudness: Sequence[float]) -> float:
    """dB by which a mix falls below the quieter of its two ends."""
    return min(loudness[0], loudness[-1]) - min(loudness) if loudness else 0.0


def mix_start(move: Move, a: Deck, b: Analysis, ask: Ask) -> int:
    """The beat of a where this mix begins."""
    score = planner.build(move, a.an, a.semis, b, ask.script)
    assert score is not None
    return round(score.a_start)


def public(r: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def outline(an: Analysis) -> list[dict[str, Any]]:
    """The song's shape for an agent: times, beats, energy, singing."""
    return [
        {
            "at": round(an.time(s.start), 1),
            "beat": s.start,
            "beats": s.end - s.start,
            "label": s.label,
            "energy": round(float(s.energy), 2),
            "vocals": round(float(s.vocals), 2),
        }
        for s in an.sections
    ]
