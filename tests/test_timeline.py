from __future__ import annotations

import numpy as np
import pytest

from dj import planner
from dj.config import SR
from dj.timeline import Timeline
from dj.transitions import Deck, Score

from .fakes import ramp_audio, song

pytestmark = pytest.mark.unit


def make_score(exit_: int = 96) -> Score:
    a, b = song("a"), song("b", 124)
    move = next(m for m in planner.options(a, 0, 40, 0, b) if m.style == "drum_bridge")
    move = planner.Move(**{**move.__dict__, "exit": exit_})
    score = planner.build(move, a, 0, b)
    assert score is not None
    return score


def playing(score: Score) -> tuple[Timeline, object]:
    t = Timeline()
    base = t.cue(score.a, ramp_audio(score.a.an), 0)
    t.playing = True
    t.read(4410)  # past the fade-in
    return t, base


def test_plain_song_is_sample_exact_whatever_the_block_size() -> None:
    score = make_score()
    t, base = playing(score)
    audio = ramp_audio(score.a.an)
    at = base.offset + t.pos
    got = np.concatenate([t.read(n) for n in (1, 1024, 777, 4096)])
    want = audio[at : at + len(got)] / 32767
    assert np.allclose(got, want, atol=1e-6)


def test_splice_joins_a_mix_and_b_without_losing_a_sample() -> None:
    score = make_score()
    t, base = playing(score)
    mix = np.full((round(score.times[-1] * SR), 2), 5, np.int16)
    body = ramp_audio(score.b.an)
    seg = t.splice(base, score, mix, body, {})
    assert seg is not None
    a, m, b = t.chain
    assert a.end == m.start and m.end == b.start and len(mix) == m.end - m.start
    assert abs((a.offset + a.end - a.start) / SR - score.a.an.time(score.a_start)) < 1 / SR
    assert abs(b.offset / SR - score.b.an.time(score.b_end)) < 1 / SR
    t.pos = m.start - 10
    out = np.round(t.read(20)[:, 0] * 32767)
    assert (out[10:] == 5).all() and (out[:10] != 5).any()
    t.pos = b.start - 3
    assert np.round(t.read(6)[3, 0] * 32767) == body[b.offset, 0]


def test_beats_run_on_through_a_mix() -> None:
    score = make_score()
    t, base = playing(score)
    seg = t.splice(
        base, score, np.zeros((round(score.times[-1] * SR), 2), np.int16), ramp_audio(score.b.an), {}
    )
    assert seg is not None
    a, m, b = t.chain
    assert a.beat(a.end) == pytest.approx(m.beat(m.start), abs=0.01)
    assert m.beat(m.end) == pytest.approx(b.beat(b.start), abs=0.01)
    assert m.beat(m.start) % 4 == pytest.approx(0, abs=0.01)


def test_splice_refuses_when_too_late() -> None:
    score = make_score()
    t, base = playing(score)
    t.pos = base.start - base.offset + round(score.a.an.time(score.a_start) * SR)
    assert t.splice(base, score, np.zeros((9, 2), np.int16), ramp_audio(score.b.an), {}) is None
    assert len(t.chain) == 1


def test_replan_replaces_and_unsplice_restores_the_whole_song() -> None:
    t, base = playing(make_score(96))
    for exit_ in (96, 128):
        s = make_score(exit_)
        s = Score(**{**s.__dict__, "a": base.deck})
        assert t.splice(
            t.chain[0], s, np.zeros((round(s.times[-1] * SR), 2), np.int16), ramp_audio(s.b.an), {}
        )
        assert len(t.chain) == 3
    t.unsplice(t.chain[0])
    assert len(t.chain) == 1 and t.chain[0].end == base.end


def test_pause_fades_and_holds_the_position() -> None:
    t, _ = playing(make_score())
    t.playing = False
    last = t.read(4096)
    assert last[0, 0] != 0 and last[-1, 0] == 0
    pos = t.pos
    assert not t.read(1024).any() and t.pos == pos


def test_running_dry_is_silent_and_can_be_rescued() -> None:
    t, base = playing(make_score())
    t.pos = base.end - 100
    out = t.read(1024)
    assert t.dry and not out[100:].any()
    pos = t.pos
    t.read(1024)
    assert t.pos == pos
    b = song("b")
    seg = t.cue(Deck(b), ramp_audio(b), 64)
    assert not t.dry and seg.start == pos and seg.beat0 % 4 == 0


def test_song_that_is_over_gives_silence_not_a_crash() -> None:
    t = Timeline()
    t.playing = True
    assert not t.read(1024).any() and t.dry
