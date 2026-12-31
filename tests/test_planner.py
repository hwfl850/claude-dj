from __future__ import annotations

from dataclasses import replace

import pytest

from dj import planner

from .fakes import song

pytestmark = pytest.mark.unit


def test_a_late_hook_gives_way_to_an_equal_chorus_before_it() -> None:
    b = song(beats=480)  # four minutes, with choruses after 32 s and after 200 s
    first, last = b.sections[2], replace(b.sections[4], start=400)
    late = replace(b, sections=(*b.sections[:3], replace(b.sections[3], end=400), last), hook=last)
    assert planner.stay(late, last.start) < 0.6
    assert last.start not in {e[0] for e in planner.entries(late)}
    assert planner.landing(late) == first.start


def test_a_late_hook_is_better_than_nothing() -> None:
    b = song(beats=128)
    late = replace(b, sections=b.sections[:4], hook=b.sections[2])
    assert b.sections[2].start in {e[0] for e in planner.entries(late)}
