from __future__ import annotations

import dataclasses
import random

import numpy as np
import pytest

from dj import planner
from dj.analysis import Analysis
from dj.transitions import BUILDERS, QUICK, TAIL, Deck, Pair, custom, grid, harmony, sung_fit

from .fakes import song, sung_in

pytestmark = pytest.mark.unit


def pair(bpm: float = 124) -> Pair:
    step, stretch = planner.tempo_match(120, bpm)
    return Pair(Deck(song("a")), Deck(song("b", bpm)), 96, 64, "chorus", step, stretch, 0.8)


SCRIPT = {
    "beats": 16,
    "clips": [
        {"deck": "a", "src": 96, "at": 0, "n": 16, "lanes": {"rest": [[0, 1], [16, 0]], "vocals": 0}},
        {
            "deck": "b",
            "src": 48,
            "at": 0,
            "n": 16,
            "lanes": {"vocals": [[0, 0], [8, 1]]},
            "hp": [[0, 400], [16, 20]],
        },
    ],
    "fx": [{"kind": "riser", "at": 8, "n": 8}, {"kind": "chord", "at": 0, "n": 4, "notes": [60, 64, 67]}],
    "stages": [[0, "in"]],
}


@pytest.mark.parametrize("bpm", [90, 118, 124, 170])
@pytest.mark.parametrize("name", list(BUILDERS))
def test_every_builder_makes_a_consistent_score(name: str, bpm: float) -> None:
    s = BUILDERS[name](pair(bpm))
    if s is None:
        return
    assert (s.times[1:] > s.times[:-1]).all()
    assert s.times[1] - s.times[0] == pytest.approx(0.5, rel=0.02)  # leaves at a's tempo
    assert s.b_end >= 64
    for c in s.clips:
        assert c.at >= 0 and c.at + c.n <= s.beats + 1e-6
    last = [
        c for c in s.clips if c.at + c.n >= s.beats - 1e-6 and any(v for e in c.lanes.values() for _, v in e)
    ]
    # what b plays at the end is exactly where the plain song takes over
    ends = [c.src + (s.beats - c.at) * s.step for c in last if c.deck == "b"]
    assert any(e == pytest.approx(s.b_end) for e in ends)


def test_a_drummer_who_drifts_does_not_make_the_mix_lurch() -> None:
    p = pair(133)
    an = p.a.an
    k = np.arange(len(an.beats))
    # slows by 6% around the exit, then picks up again
    beat = 0.5 * (1 + 0.06 * np.exp(-(((k - 104) / 8) ** 2)))
    drift = dataclasses.replace(an, beats=np.concatenate([[0], np.cumsum(beat[:-1])]))
    p = dataclasses.replace(p, a=dataclasses.replace(p.a, an=drift))
    t = grid(p, p.exit, p.entry + 8, 40, 2, 9)
    d = np.diff(t)
    assert d[0] == pytest.approx(drift.time(p.exit + 1) - drift.time(p.exit))
    assert (np.diff(d[2:31]) <= 1e-9).all()  # only ever speeds up towards the faster song


def test_custom_score_lands_where_it_says() -> None:
    s = custom(pair(), SCRIPT)
    assert s.beats == 16 + TAIL and s.a_start == 96 and s.b_end == 64 + TAIL
    assert s.style == "custom" and len(s.clips) == 3


@pytest.mark.parametrize(
    "change",
    [
        {"beats": 0},
        {"beats": 500},
        {"clips": [{"deck": "c", "src": 0, "at": 0, "n": 4, "lanes": {}}]},
        {"clips": [{"deck": "a", "src": 0, "at": 14, "n": 40, "lanes": {"rest": 1}}]},
        {"clips": [{"deck": "a", "src": 0, "at": 0, "n": 4, "lanes": {"guitar": 1}}]},
        {"clips": [{"deck": "a", "src": 0, "at": 0, "n": 4, "lanes": {"rest": [[4, 1], [0, 0]]}}]},
        {"clips": [{"deck": "a", "src": 0, "at": 0, "n": 4, "lanes": {"rest": 1}, "hp": 0}]},
        {"fx": [{"kind": "laser", "at": 0}]},
    ],
)
def test_custom_score_says_what_is_wrong(change: dict) -> None:
    with pytest.raises((ValueError, KeyError)):
        custom(pair(), {**SCRIPT, **change})


def test_options_are_ranked_and_can_be_pinned() -> None:
    a, b = song("a"), song("b", 124)
    ms = planner.options(a, 0, 40, 0, b, rng=random.Random(1))
    assert len(ms) > 5 and [m.score for m in ms] == sorted((m.score for m in ms), reverse=True)
    quick = planner.options(a, 0, 40, 0, b, quick=True)
    assert quick and {m.style for m in quick} <= set(QUICK)
    pinned = planner.options(a, 0, 40, 0, song("b", 124, key=10), only={"exit": 97, "entry": 33, "semis": 2})
    assert {(m.exit, m.entry, m.semis) for m in pinned if m.style in planner.HARMONIC} == {(96, 32, 2)}


def test_tempo_match_uses_half_and_double_time() -> None:
    assert planner.tempo_match(70, 140) == (2.0, 1.0)
    assert planner.tempo_match(174, 87)[0] == 0.5


@pytest.mark.parametrize("far", [1, 3, 5, -4])
def test_a_far_key_change_is_suggested_when_it_fits(far: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(planner, "harmony", lambda da, db, *_: 0.95 if db.semis == far else 0.3)
    moves = planner.options(song("a"), 0, 40, 0, song("b", 124))
    assert {m.semis for m in moves if m.style in planner.HARMONIC} == {far}


def test_a_small_key_change_wins_when_a_far_one_is_barely_better(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(planner, "harmony", lambda da, db, *_: {1: 0.85, 5: 0.95}.get(db.semis, 0.3))
    moves = planner.options(song("a"), 0, 40, 0, song("b", 124))
    assert {m.semis for m in moves if m.style in planner.HARMONIC} == {1}


BEATS = np.arange(80, 96)


@pytest.mark.parametrize("key", [7, 5, 16, 21])  # neighbours of C major on the wheel, some only on paper
def test_keys_that_only_nearly_match_score_below_an_exact_match(key: int) -> None:
    c = Deck(song("a", key=0))
    assert harmony(c, Deck(song("b", key=0)), BEATS, BEATS) > harmony(
        c, Deck(song("b", key=key)), BEATS, BEATS
    )


@pytest.mark.parametrize("key", [7, 5, 2, 16, 21])
def test_a_near_key_is_shifted_to_a_real_match_before_anything_overlaps(key: int) -> None:
    moves = planner.options(song("a", key=0), 0, 40, 0, song("b", 124, key=key))
    shifted = {(key % 12 + m.semis) % 12 + (key // 12) * 12 for m in moves if m.style in planner.HARMONIC}
    assert shifted and shifted <= {0, 21}  # C major or A minor


def test_nothing_overlaps_when_the_tag_and_our_own_key_disagree() -> None:
    b = song("b", 124, key=0)
    b = dataclasses.replace(b, track=dataclasses.replace(b.track, key="9B"))  # G major, a fifth from C
    moves = planner.options(song("a", key=0), 0, 40, 0, b)
    assert moves and not [m for m in moves if m.style in planner.HARMONIC]


def test_diagonal_neighbours_are_never_sung_over_each_other() -> None:
    # Migraine (G# minor) under IDGAF (E major): one step round and minor against major. It sounded wrong.
    assert harmony(Deck(song("a", key=20)), Deck(song("b", key=4)), BEATS, BEATS) < 0.62


def test_the_notes_really_sung_decide_not_the_key_label() -> None:
    wrong = dataclasses.replace(song("b", 120, key=0), vocal=np.tile(sung_in(6), (len(song("b").beats), 1)))
    good, bad = (
        BUILDERS["hook_tease"](Pair(Deck(song("a", key=0)), Deck(b), 96, 64, "chorus", 1.0, 1.0, 1.0))
        for b in (song("b", 120, key=0), wrong)
    )
    assert good is not None and bad is not None
    assert sung_fit(good) > 0.95
    assert sung_fit(bad) < planner.SUNG_FIT


def test_a_voice_needs_both_the_keys_and_the_notes_to_agree() -> None:
    s = custom(pair(), SCRIPT)
    assert not planner.clashes(s, 0.8)
    assert planner.clashes(s, 0.55)
    drums = {**SCRIPT, "clips": [{**SCRIPT["clips"][0], "lanes": {"drums": 1}}, SCRIPT["clips"][1]]}
    assert not planner.clashes(custom(pair(), drums), 0.1)


def with_riff(vocals: float = 0.0) -> Analysis:
    """A song whose melody returns every 16 beats, with nobody singing from beat 32 to 64."""
    b = song("b", 120)
    n = len(b.beats)
    tonal = np.eye(12, dtype=np.float32)[
        np.array([0, 4, 7, 9, 7, 4, 2, 0, 5, 9, 0, 7, 4, 2, 11, 0])[np.arange(n) % 16]
    ]
    sung = np.ones(n)
    sung[32:64] = vocals
    parts = tuple(dataclasses.replace(q, vocals=vocals) if q.start == 32 else q for q in b.sections)
    return dataclasses.replace(b, tonal=tonal, vocal_on=sung, sections=parts)


def test_an_instrumental_line_that_returns_is_found_and_offered() -> None:
    b = with_riff()
    assert planner.riffs(b)[0] == 32
    assert (32, "riff", 1.0) in planner.entries(b)
    assert planner.entries(b)[-1][1] != "riff"  # sets do not open on it by surprise
    moves = planner.options(song("a", key=6), 0, 40, 0, b)
    assert any(m.style == "riff_drop" and m.entry == 32 for m in moves)


def test_a_sung_part_is_not_a_riff() -> None:
    assert planner.riffs(with_riff(vocals=1.0)) == []


def test_riff_drop_lands_on_the_riff_and_only_overlaps_drums() -> None:
    s = BUILDERS["riff_drop"](Pair(Deck(song("a")), Deck(with_riff()), 96, 32, "riff", 1.0, 1.0, 0.1))
    assert s is not None and s.b_end == 32 + TAIL
    for c in s.clips:
        if c.deck == "a" and c.n > 2:
            assert not any(v for k in ("bass", "other", "vocals") for _, v in c.lanes[k])


def test_a_long_blend_does_not_need_a_quiet_way_in_or_out() -> None:
    a, b = song("a", 120, 160), song("b", 118, 160, 7)
    for exit_, entry in ((96, 64), (150, 64), (96, 4)):
        p = Pair(Deck(a), Deck(b), exit_, entry, "chorus", *planner.tempo_match(120, 118), 0.8)
        s = BUILDERS["long_blend"](p)
        assert s is not None
        both = [c for c in s.clips if c.deck == "a" and c.n > 4]
        assert both and any(c.deck == "b" and c.at < both[0].at + both[0].n for c in s.clips)


def test_the_automatic_dj_overlaps_instead_of_stopping() -> None:
    stops = {"roll_slam", "echo_out", "spinback", "back_to_back"}
    for bpm in (108, 116, 120, 128, 136):
        for seed in range(6):
            best = planner.options(song("a"), 0, 60, 0, song("b", bpm, 200, 7), rng=random.Random(seed))[0]
            assert best.style not in stops


def test_a_hole_in_a_mix_is_foretold() -> None:
    a, b = song("a"), song("b")
    pair = Pair(Deck(a), Deck(b), 96, 64, "chorus", 1.0, 1.0, 1.0)
    full = BUILDERS["riff_carry"](pair)
    assert full is not None and planner.dip(full) < 4
    mute = dataclasses.replace(full, clips=tuple(c for c in full.clips if c.at >= 32 or c.deck == "a"))
    assert planner.dip(mute) > planner.dip(full) + 3


def test_bar_lines_must_fall_together() -> None:
    a, b = song("a"), song("b")
    fits = BUILDERS["riff_carry"](Pair(Deck(a), Deck(b), 96, 64, "chorus", 1.0, 1.0, 1.0))
    late = dataclasses.replace(b, barpos=np.roll(b.barpos, 1))
    slips = BUILDERS["riff_carry"](Pair(Deck(a), Deck(late), 96, 64, "chorus", 1.0, 1.0, 1.0))
    assert fits and slips and planner.bars_agree(fits) and not planner.bars_agree(slips)
