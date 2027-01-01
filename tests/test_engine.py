from __future__ import annotations

import asyncio
import json
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dj.config import SR
from dj.engine import Ask, Engine, Refused
from dj.render import join
from dj.speakers import line_up
from dj.timeline import Segment

from .conftest import FakePlayer, Rig

pytestmark = pytest.mark.unit


async def test_plays_song_after_song_without_running_dry(rig: Rig) -> None:
    e = rig.e
    await rig.play()
    titles = [rig.title]
    for n in range(4):
        await rig.until(lambda: e.plan and e.plan.seg.start > e.timeline.pos)
        assert e.state()["next"]["status"] == "ready"
        end = e.plan.seg.end
        while e.timeline.pos < end + SR:
            rig.listen(1)
            json.dumps([e.state(), e.frame()])
            await asyncio.sleep(0)
        assert not e.timeline.dry
        await rig.until(lambda n=n: len(e.history) > n)
        titles.append(rig.title)
    assert len(set(titles)) == 5
    assert len(e.history) == 4
    assert e.history[-1]["label"] == "Opened the set"


async def test_next_song_is_planned_while_a_mix_is_sounding(rig: Rig) -> None:
    await rig.play()
    await rig.until(lambda: rig.e.plan)
    first = rig.e.plan
    rig.listen((first.seg.start - rig.e.timeline.pos) / SR + 0.5)
    await rig.until(lambda: rig.e.plan and rig.e.plan is not first)
    assert rig.e.timeline.pos < first.seg.end
    assert rig.e.state()["transition"]["active"]
    assert rig.e.plan.base.start == first.seg.end


async def test_skip_leaves_soon_and_mix_now_a_little_later(rig: Rig) -> None:
    e = rig.e
    await rig.play()
    await rig.until(lambda: e.plan)
    rig.listen(5)
    far = e.plan.seg.start
    await e.control("mix_now")
    await rig.until(lambda: e.plan and e.plan.ask.kind == "mix_now")
    assert e.plan.seg.start < far
    await e.control("skip")
    await rig.until(lambda: not e._planning)
    assert (e.plan.seg.start - e.timeline.pos) / SR < 12


async def test_request_takes_the_next_slot(rig: Rig) -> None:
    e = rig.e
    await rig.play()
    await rig.until(lambda: e.plan)
    want = next(t for t in e.lib.all() if t.title not in (rig.title, e.plan.track.title))
    await e.request({"query": want.title})
    await rig.until(lambda: e.plan and e.plan.track.id == want.id)
    assert not e.queue
    rig.listen((e.plan.seg.end - e.timeline.pos) / SR + 0.5)
    await rig.until(lambda: e.requests[0]["status"] == "playing")


async def test_request_before_the_start_opens_the_set(rig: Rig) -> None:
    await rig.e.request({"query": "Song s7"})
    await rig.until(lambda: rig.e.queue)
    await rig.play()
    assert rig.title == "Song s7"


async def test_broken_song_is_left_out(rig: Rig) -> None:
    e = rig.e
    await rig.play()
    await rig.until(lambda: e.plan)
    bad = next(
        t for t in e.lib.all() if t.title not in (rig.title, e.plan.track.title) and t.id not in rig.ready
    )
    rig.worker.broken.add(bad.id)
    await e.request({"query": bad.title})
    await rig.until(lambda: e.requests[0]["status"] == "failed")
    await rig.until(lambda: e.plan and e.plan.track.id != bad.id)
    assert "couldn't read" in e.requests[0]["message"]


async def test_music_comes_back_after_running_dry(rig: Rig) -> None:
    e = rig.e
    await rig.play()
    rig.worker.delay = 0.6
    rig.listen(200)
    assert e.timeline.dry
    await rig.until(lambda: not e.timeline.dry)
    assert abs(rig.listen(1)).max() > 0


async def test_agent_plan_is_followed_and_auto_waits_for_it(rig: Rig) -> None:
    e = rig.e
    e.set_settings({"mode": "agent"})
    e.agent_here()
    out = await e.agent_plan({"song": "Song s2"})
    assert out == {"started": "Song s2"}
    await asyncio.sleep(0.5)
    assert e.plan is None and not e._planning
    out = await e.agent_plan({"song": "Song s5", "style": "back_to_back", "exit": 60, "why": "Because"})
    assert out["song"] == "Song s5" and out["style"] == "back_to_back"
    assert abs(out["exit"] - 60) < 2.5
    assert e.state()["transition"]["why"] == "Because"
    assert e.brief()["planned"]["by"] == "agent"


async def test_a_set_can_be_picked_up_where_it_stopped(rig: Rig) -> None:
    e = rig.e
    await e.agent_plan({"song": "Song s2", "entry": 40, "semis": -1})
    base = e.timeline.tail
    assert base is not None and base.deck is not None
    assert abs(base.offset / SR - 40) < 2.5
    assert base.deck.semis == -1


async def test_queueing_a_song_leaves_the_agents_mix_alone(rig: Rig) -> None:
    e = rig.e
    e.set_settings({"mode": "agent"})
    e.agent_here()
    await e.agent_plan({"song": "Song s2"})
    await e.agent_plan({"song": "Song s4"})
    mix = e.plan
    e.enqueue(e.resolve("Song s6"), "dj")
    await asyncio.sleep(0.1)
    assert e.plan is mix
    assert e._planning is None or e._planning.done()  # the director clears finished work on its next tick
    assert [q.track.title for q in e.queue] == ["Song s6"]


async def test_agent_can_hand_in_its_own_score(rig: Rig) -> None:
    await rig.e.agent_plan({"song": "Song s2"})
    score = {
        "beats": 16, "label": "Mine",
        "clips": [
            {"deck": "a", "src": "exit", "at": 0, "n": 16, "lanes": {"drums": 1}},
            {"deck": "b", "src": "entry-16", "at": 0, "n": 16, "lanes": {"vocals": [[0, 0], [16, 1]]}},
        ],
    }  # fmt: skip
    out = await rig.e.agent_plan({"song": "Song s4", "exit": 50, "entry": 33, "score": score})
    assert out["label"] == "Mine" and out["style"] == "custom"
    score["clips"][0]["lanes"] = {"other": 1}
    with pytest.raises(Refused, match="clash"):
        await rig.e.agent_plan({"song": "Song s4", "exit": 50, "entry": 33, "semis": 1, "score": score})
    with pytest.raises(Refused, match="beats"):
        await rig.e.agent_plan({"song": "Song s4", "score": {"beats": 900, "clips": []}})


async def test_agent_mistakes_are_explained(rig: Rig) -> None:
    e = rig.e
    await e.agent_plan({"song": "Song s2"})
    rig.listen(40)
    for body, text in (
        ({"song": "Song s4", "exit": 10}, "gone by"),
        ({"song": "Song s4", "style": "polka"}, "style must be"),
        ({"song": "zzqx"}, "No song like"),
        ({}, "Say which"),
    ):
        with pytest.raises(Refused, match=text):
            await e.agent_plan(body)
    await rig.until(lambda: e.plan)  # auto carries on


async def test_agent_is_told_about_songs_and_requests(rig: Rig) -> None:
    e = rig.e
    waiting = asyncio.create_task(e.agent_wait(0, 5))
    await asyncio.sleep(0)
    await rig.play()
    got = await waiting
    assert got["events"][0]["kind"] == "song"
    await e.request({"query": "Song s3"})
    got = await e.agent_wait(got["seq"], 5)
    assert got["events"][0]["songs"] == ["Song s3 by Artist s3"]
    assert (await e.agent_wait(got["seq"], 0.05))["events"] == []


async def test_queue_edits(rig: Rig) -> None:
    e = rig.e
    ids = [e.enqueue(t, "you").qid for t in e.lib.all()[:3]]
    e.edit_queue("up", ids[2])
    e.edit_queue("remove", ids[0])
    e.edit_queue("next", ids[1])
    assert [q.qid for q in e.queue] == [ids[1], ids[2]]
    with pytest.raises(Refused):
        e.edit_queue("remove", ids[0])


async def test_settings_are_checked_and_kept(rig: Rig) -> None:
    rig.e.set_settings({"energy": "peak", "auto_download": False})
    with pytest.raises(ValueError):
        rig.e.set_settings({"energy": "loud"})
    saved = json.loads(rig.e.file.read_text())["dj"]
    assert saved["energy"] == "peak" and saved["auto_download"] is False


async def test_speakers_choice_is_saved(rig: Rig) -> None:
    s = rig.e.speakers
    await s.choose([{"uid": "spk", "volume": 0.5, "delay_ms": 20}], 0.8)
    row = s.state()["devices"][0]
    assert (row["selected"], row["volume"], row["delay_ms"]) == (True, 0.5, 20)
    with pytest.raises(ValueError, match="no longer"):
        await s.choose([{"uid": "gone"}], None)
    assert json.loads(rig.e.file.read_text())["outputs"]["master"] == 0.8


def test_line_up_waits_for_the_slowest() -> None:
    assert line_up([("wire", 0.01), ("air", 0.21)]) == {"wire": 200.0, "air": 0.0}


async def test_bleep_button_changes_what_is_playing_and_planned(rig: Rig) -> None:
    await rig.play()
    e = rig.e
    await rig.until(lambda: e.plan)
    before, pos = e.timeline.chain, e.timeline.pos
    assert rig.listen(0.2)[-1, 0] > 0 and e.state()["bleeping"] == "off"
    e.set_settings({"bleep": True})
    assert e.state()["bleeping"] == "listening"
    await rig.until(lambda: all(s.clean for s in e.timeline.chain))
    assert e.state()["bleeping"] == "on"
    assert rig.listen(0.2)[-1, 0] < 0
    assert [(s.start, s.end) for s in e.timeline.chain] == [(s.start, s.end) for s in before]
    assert e.timeline.pos > pos
    rig.listen(before[-1].start / SR)  # the mix that was planned before still happens
    await rig.until(lambda: e.plan and e.plan.seg.start > before[-1].start)
    assert all(s.clean for s in e.timeline.chain if s.end > e.timeline.pos)
    e.set_settings({"bleep": False})
    await rig.until(lambda: not any(s.clean for s in e.timeline.chain if s.end > e.timeline.pos))
    assert rig.listen(0.2)[-1, 0] > 0


async def test_song_that_cannot_be_checked_is_not_chosen_while_bleeping(rig: Rig) -> None:
    rig.worker.uncheckable = {"s3"}
    e = rig.e
    e.set_settings({"bleep": True})
    await rig.play()
    await e.request({"track_id": "s3"})
    await rig.until(lambda: e.requests[0]["status"] == "failed")
    await rig.until(lambda: e.plan and e.plan.track.id != "s3")
    e.set_settings({"bleep": False})
    assert "s3" not in e.bad


async def test_playing_song_that_cannot_be_checked_says_so(rig: Rig) -> None:
    await rig.play()
    e = rig.e
    rig.worker.uncheckable = {e.played[-1] if e.played else e.timeline.chain[0].deck.an.track.id}
    e.set_settings({"bleep": True})
    await rig.until(lambda: e.state()["bleeping"] == "failed")
    assert e.timeline.playing


async def borrow(rig: Rig, semis: int) -> Segment:
    """Mix into a song in another key and play until it is on its own."""
    e = rig.e
    e.set_settings({"mode": "agent"})
    e.agent_here()
    await e.agent_plan({"song": "Song s2"})
    await e.agent_plan({"song": "Song s3", "entry": 12, "semis": semis})
    end = e.plan.seg.end
    rig.listen((end - e.timeline.pos) / SR + 0.5)
    base = e.timeline.tail
    assert base is not None and base.start == end and base.deck is not None
    assert base.deck.semis == semis
    return base


async def test_a_song_in_a_borrowed_key_returns_to_its_own(rig: Rig) -> None:
    e = rig.e
    base = await borrow(rig, 2)
    assert base.home in {s.start for s in base.deck.an.sections}
    assert base.leaving.semis == 0
    home = base.deck.an.time(base.home)
    await e.agent_plan({"song": "Song s5", "style": "back_to_back", "exit": home + 5})
    assert e.plan.seg.score.a.semis == 0
    await e.agent_plan({"song": "Song s5", "style": "back_to_back", "exit": home - 8})
    assert e.plan.seg.score.a.semis == 2
    await e.control("skip")
    await rig.until(lambda: not e._planning and e.plan.ask.kind == "skip")
    assert e.plan.seg.score.a.semis == 2


async def test_the_way_home_survives_the_bleep_button(rig: Rig) -> None:
    base = await borrow(rig, 2)
    rig.e.set_settings({"bleep": True})
    await rig.until(lambda: rig.e.timeline.tail.clean)
    assert rig.e.timeline.tail.home == base.home


async def test_a_small_key_change_stays(rig: Rig) -> None:
    assert (await borrow(rig, 1)).home is None


def test_joining_two_takes_keeps_the_timing() -> None:
    a, b = np.full((SR, 2), 1000, np.int16), np.full((SR, 2), -1000, np.int16)
    y = join(a, b, SR // 2)
    assert y.dtype == np.int16 and len(y) == SR
    assert (y[: SR // 2 - 600] == 1000).all() and (y[SR // 2 :] == -1000).all()


async def test_auto_dj_tries_again_when_a_mix_falls_silent(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    e = rig.e
    await e.agent_plan({"song": "Song s2"})
    real, made = e.mix.call, []

    async def call(kind: str, *args: Any, **kw: Any) -> dict[str, Any]:
        r = await real(kind, *args, **kw)
        if kind == "render":
            made.append((kw["move"]["style"], kw["move"]["exit"], kw["move"]["entry"]))
            r["loudness"] = [-14.0, -40.0, -14.0] if len(made) == 1 else [-14.0, -15.0, -14.0]
        return r

    monkeypatch.setattr(e.mix, "call", call)
    e._start_plan(Ask(track=e.resolve("Song s4")))
    await rig.until(lambda: e.plan is not None and not e._planning)
    assert len(made) >= 2 and len(set(made)) == len(made)
    assert e.plan.loudness == [-14.0, -15.0, -14.0]


async def test_songs_already_heard_are_remembered_after_a_restart(rig: Rig) -> None:
    await rig.play()
    await rig.until(lambda: rig.e.played)
    first = rig.e.played[-1]
    again = Engine(rig.e.lib, FakePlayer, rig.worker, rig.worker, rig.e.file, random.Random(1))
    assert again.played == rig.e.played
    assert all(again._opener().id != first for _ in range(20))


async def test_the_mix_after_next_is_made_ahead_of_time(rig: Rig) -> None:
    e = rig.e
    await rig.play()
    await rig.until(lambda: e.plan and e._draft and e._draft.task.done())
    made = e._draft.task.result()
    assert made is not None and made.base is e.timeline.chain[-1]
    assert made.score.b.an.track.id not in {e.played[-1], e.plan.track.id}
    renders = [c for c in rig.worker.calls if c[0] == "render"]
    assert renders[-1][1] >= 6  # it gives way to anything urgent
    rig.listen((e.plan.seg.start - e.timeline.pos) / SR + 0.1)
    await rig.until(lambda: e.plan and e.plan.base is made.base)
    assert e.plan.move == made.move
    assert sum(c[0] == "render" and c[2] == e.plan.track.id for c in rig.worker.calls) == 1


async def test_a_request_replaces_what_was_made_ahead(rig: Rig) -> None:
    e = rig.e
    e.set_settings({"mode": "auto"})
    await rig.play()
    await rig.until(lambda: e.plan and e._draft and e._draft.task.done())
    taken = {e.played[-1], e.plan.track.id, e._draft.task.result().score.b.an.track.id}
    want = next(t for t in e.lib.all() if t.id not in taken)
    await e.request({"query": want.title})
    await rig.until(lambda: e.plan and e.plan.track.id == want.id and e._draft and e._draft.task.done())
    assert e._draft.key == e._key(e.timeline.chain[-1])


async def test_a_slow_request_does_not_stop_the_music(rig: Rig) -> None:
    e = rig.e
    await rig.play()
    await rig.until(lambda: e.plan and e._draft and e._draft.task.done())
    want = next(t for t in e.lib.all() if t.id not in rig.ready)
    rig.worker.slow[want.id] = 1.0
    e.plan = None
    base = e.timeline.tail
    await e.request({"track_id": want.id})
    rig.listen((base.end - e.timeline.pos) / SR - 20)
    await rig.until(lambda: e.plan and e.plan.seg.start > e.timeline.pos, 0.9)
    assert e.plan.track.id != want.id and [q.track.id for q in e.queue] == [want.id]
    await rig.until(lambda: e._draft and e._draft.task.done() and want.id in rig.ready)
    assert e._draft.task.result().score.b.an.track.id == want.id


async def test_a_mix_that_cannot_be_ready_in_time_is_not_chosen(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    e = rig.e
    await e.agent_plan({"song": "Song s2"})
    base = e.timeline.tail
    monkeypatch.setattr("dj.render.effort", lambda score: (0.0, 1e6 if score.b.semis else 0.0))
    b = rig.songs["s7"]
    _, score = e._pick_move(Ask(), base, base.deck, b, e._earliest(base, 7), 7.0, {})
    assert score.b.semis == 0 and e._slack(base, score) >= 7


async def test_a_song_that_is_coming_in_is_not_chosen_again(rig: Rig) -> None:
    e = rig.e
    await rig.play()
    await rig.until(lambda: e.plan)
    coming = e.plan
    rig.listen((coming.seg.start - e.timeline.pos) / SR + 0.5)
    await rig.until(lambda: e.plan and e.plan is not coming)
    assert e.timeline.pos < coming.seg.end and coming.track.id not in e.played
    base = e.timeline.chain[-1]
    got = {t.id for t in e.shortlist(base, 100)}
    assert got and not got & {*e.played, coming.track.id, e.plan.track.id}


async def test_another_version_of_a_played_song_is_a_repeat(rig: Rig) -> None:
    e = rig.e
    await rig.play()
    await rig.until(lambda: e.played)
    first = e.lib.get(e.played[-1])
    single = replace(first, id="single", title=f"{first.title} (Radio Edit)", album="Single")
    other = replace(first, id="other", title="Something else")
    cover = replace(first, id="cover", artist="Somebody Else")
    assert e._unheard([first, single, cover, other]) == [other]
    assert [t.title for t in e._fit([other, replace(other, id="again")], 2)] == ["Something else"]


async def test_two_versions_never_follow_each_other(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    e = rig.e
    await rig.play()
    base = e.timeline.tail
    now = base.deck.an.track
    pool = [
        replace(now, id="single", title=f"{now.title} (Live)"),
        replace(now, id="cover", artist="B"),
        *e.lib.all(),
    ]
    monkeypatch.setattr(e, "pool", lambda: pool)
    for repeats in (False, True):
        got = e.shortlist(base, 100, repeats)
        assert got and now.title not in {t.title.removesuffix(" (Live)") for t in got}


async def test_very_few_songs_still_go_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rig = Rig(tmp_path, monkeypatch, n=2)
    await rig.open()
    await rig.play()
    for _ in range(3):
        await rig.until(lambda: rig.e.plan and rig.e.plan.seg.start > rig.e.timeline.pos)
        rig.listen((rig.e.plan.seg.end - rig.e.timeline.pos) / SR + 1)
    rig.director.cancel()
    await rig.e.close()
